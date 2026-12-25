"""The network's forward pass in plain NumPy, which is what the car runs. No PyTorch, no GPU, no ROS.

The weights are named as in PyTorch (tools/neural_racer/neural_racer_train/driver/net.py), and a test holds the
two to 1e-5. It has no memory of its own: the last 3 s are an input, so a stop wipes nothing but the past.
"""
from dataclasses import dataclass

import numpy as np

from neural_racer.driver import inputs

SCAN_CONVS = (('scan.c0', 2, 3), ('scan.c1', 2, 2), ('scan.c2', 2, 2), ('scan.c3', 2, 1))   # name, stride, padding
HISTORY_CONVS = (('history.c0', 2, 2), ('history.c1', 2, 2))
DENSE = ('scan.fc', 'history.fc', 'line.fc0', 'line.fc1', 'now.fc0', 'now.fc1', 'cars.fc0', 'cars.fc1', 'depth.fc',
         'colour.fc', 'fuse.fc0', 'fuse.fc1', 'head.act', 'head.cars')


class NetworkError(ValueError):
    """These weights are not a spec 3 driver."""


def _silu(x):
    return x / (1.0 + np.exp(-np.maximum(x, -40.0)))


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


class _Conv:
    """Conv1d for one fixed input length: one gather and one matrix product."""

    def __init__(self, w, b, stride: int, padding: int, length: int):
        cout, cin, k = w.shape
        self.length = (length + 2 * padding - k) // stride + 1
        self.w, self.b = np.ascontiguousarray(w.reshape(cout, -1).T), b
        self.padded = np.zeros((cin, length + 2 * padding), dtype=np.float32)
        self.inner = self.padded[:, padding:padding + length]
        start = stride * np.arange(self.length)[:, None, None]
        self.take = (np.arange(cin)[None, :, None] * (length + 2 * padding) + start + np.arange(k)).reshape(self.length, -1)

    def __call__(self, x):
        self.inner[:] = x
        return (self.padded.reshape(-1).take(self.take) @ self.w + self.b).T


@dataclass(frozen=True)
class Output:
    steering: float                             # rad, inside the steering limit it was given
    speed: float                                # m/s, inside [0, speed cap]
    cars: np.ndarray                            # (CAR_SLOTS, 3): how sure, x, y in m; a check on what it sees


class Network:
    def __init__(self, weights: dict):
        self.w = {k: np.asarray(v, dtype=np.float32) for k, v in weights.items()}
        need = [f'{n}.{p}' for n in DENSE + tuple(c[0] for c in SCAN_CONVS + HISTORY_CONVS) for p in ('weight', 'bias')]
        need += ['fuse.ln.weight', 'fuse.ln.bias']
        missing = [k for k in need if k not in self.w]
        if missing:
            raise NetworkError(f'weights missing {missing}')
        bad = [k for k, v in self.w.items() if not np.all(np.isfinite(v))]
        if bad:
            raise NetworkError(f'weights not finite in {bad}')
        if self.w['now.fc0.weight'].shape[1] != inputs.N_NOW:
            raise NetworkError(f"weights expect {self.w['now.fc0.weight'].shape[1]} scalars, this code gives {inputs.N_NOW}")
        self.convs = {}
        for convs, length in ((SCAN_CONVS, inputs.N_BINS), (HISTORY_CONVS, inputs.HIST_LEN)):
            for n, stride, padding in convs:
                self.convs[n] = _Conv(self.w[f'{n}.weight'], self.w[f'{n}.bias'], stride, padding, length)
                length = self.convs[n].length

    def parameters(self) -> int:
        return int(sum(v.size for v in self.w.values()))

    def _fc(self, name, x):
        return self.w[f'{name}.weight'] @ x + self.w[f'{name}.bias']

    def step(self, o: dict) -> Output:
        now = o['now']
        x = o['scan']
        for n, _, _ in SCAN_CONVS:
            x = _silu(self.convs[n](x))
        z_scan = _silu(self._fc('scan.fc', x.reshape(-1)))
        h = o['history']
        for n, _, _ in HISTORY_CONVS:
            h = _silu(self.convs[n](h))
        z_hist = _silu(self._fc('history.fc', h.reshape(-1)))
        z_line = _silu(self._fc('line.fc1', _silu(self._fc('line.fc0', o['line'].reshape(-1)))))
        z_now = _silu(self._fc('now.fc1', _silu(self._fc('now.fc0', now))))
        slots = o['cars']
        z = _silu(slots @ self.w['cars.fc0.weight'].T + self.w['cars.fc0.bias'])
        z = _silu(z @ self.w['cars.fc1.weight'].T + self.w['cars.fc1.bias']) * slots[:, :1]
        z_cars = z.max(axis=0)
        z_depth = _silu(self._fc('depth.fc', o['depth'])) * now[inputs.FLAG_INDEX['depth']]
        z_colour = _silu(self._fc('colour.fc', o['colour'])) * now[inputs.FLAG_INDEX['colour']]

        # The normalisation leaves the cameras out: their columns start at zero, so until one is trained it changes nothing.
        z = np.concatenate([z_scan, z_hist, z_line, z_now, z_cars])
        z = (z - z.mean()) / np.sqrt(z.var() + 1e-5) * self.w['fuse.ln.weight'] + self.w['fuse.ln.bias']
        u = _silu(self._fc('fuse.fc0', np.concatenate([z, z_depth, z_colour])))
        u = _silu(self._fc('fuse.fc1', u))
        a = self._fc('head.act', u)
        limit = now[inputs.NOW_INDEX['steer_limit']] * inputs.NOW['steer_limit'][1]
        cap = now[inputs.NOW_INDEX['v_cap']] * inputs.NOW['v_cap'][1]
        cars = self._fc('head.cars', u).reshape(inputs.CAR_SLOTS, 3)
        return Output(steering=float(limit * np.tanh(a[0])), speed=float(min(inputs.SPEED_SPAN * _sigmoid(a[1]), cap)),
                      cars=np.concatenate([_sigmoid(cars[:, :1]), cars[:, 1:] * 5.0], axis=1))
