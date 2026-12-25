"""The driver network and its training-only critic. The names are the ones the car's NumPy copy reads."""
import math

import torch
from torch import nn

from neural_racer.driver import inputs

# Inputs that have a place but nothing to learn from yet. Their first-layer weights start at zero and, with the
# input at zero all through training, stay there: plugging the sensor in changes nothing until it is trained.
UNTRAINED_GROUPS = ('motor', 'motor_heat', 'battery', 'race', 'colour')
UNTRAINED_HISTORY = ('motor_current',)


class DriverNet(nn.Module):
    def __init__(self, untrained=UNTRAINED_GROUPS, untrained_history=UNTRAINED_HISTORY):
        super().__init__()
        self.scan = nn.ModuleDict({'c0': nn.Conv1d(len(inputs.SCAN), 24, 7, 2, 3), 'c1': nn.Conv1d(24, 32, 5, 2, 2),
                                   'c2': nn.Conv1d(32, 48, 5, 2, 2), 'c3': nn.Conv1d(48, 48, 3, 2, 1),
                                   'fc': nn.Linear(48 * 12, 128)})
        self.history = nn.ModuleDict({'c0': nn.Conv1d(len(inputs.HISTORY), 24, 5, 2, 2), 'c1': nn.Conv1d(24, 32, 5, 2, 2),
                                      'fc': nn.Linear(32 * 15, 64)})
        self.line = nn.ModuleDict({'fc0': nn.Linear(len(inputs.LINE) * inputs.LINE_POINTS, 128), 'fc1': nn.Linear(128, 64)})
        self.now = nn.ModuleDict({'fc0': nn.Linear(inputs.N_NOW, 96), 'fc1': nn.Linear(96, 64)})
        self.cars = nn.ModuleDict({'fc0': nn.Linear(len(inputs.CARS), 32), 'fc1': nn.Linear(32, 32)})
        self.depth = nn.ModuleDict({'fc': nn.Linear(inputs.DEPTH_DIM, 48)})
        self.colour = nn.ModuleDict({'fc': nn.Linear(inputs.COLOUR_DIM, 32)})
        seen = 128 + 64 + 64 + 64 + 32
        self.fuse = nn.ModuleDict({'ln': nn.LayerNorm(seen), 'fc0': nn.Linear(seen + 48 + 32, 256), 'fc1': nn.Linear(256, 128)})
        self.head = nn.ModuleDict({'act': nn.Linear(128, 2), 'cars': nn.Linear(128, 3 * inputs.CAR_SLOTS)})
        self.log_std = nn.Parameter(torch.tensor([-2.0, -1.5]))      # training only; never exported
        with torch.no_grad():
            self.head['act'].weight *= 0.01
            self.head['act'].bias.copy_(torch.tensor([0.0, -1.5]))
            self.fuse['fc0'].weight[:, seen:] = 0.0
            for name, (group, _, _) in inputs.NOW.items():
                if group in untrained:
                    self.now['fc0'].weight[:, inputs.NOW_INDEX[name]] = 0.0
            for group in untrained:
                self.now['fc0'].weight[:, inputs.FLAG_INDEX[group]] = 0.0
            for k, name in enumerate(inputs.HISTORY):
                if name in untrained_history:
                    self.history['c0'].weight[:, k] = 0.0

    def forward(self, o: dict):
        """o: blocks with a leading batch dimension -> (raw action (N, 2), other-car guess (N, CAR_SLOTS, 3))."""
        act = nn.functional.silu
        now = o['now']
        x = o['scan']
        for k in ('c0', 'c1', 'c2', 'c3'):
            x = act(self.scan[k](x))
        h = act(self.history['c1'](act(self.history['c0'](o['history']))))
        slots = o['cars']
        c = act(self.cars['fc1'](act(self.cars['fc0'](slots)))) * slots[..., :1]
        z = torch.cat([act(self.scan['fc'](x.flatten(1))), act(self.history['fc'](h.flatten(1))),
                       act(self.line['fc1'](act(self.line['fc0'](o['line'].flatten(1))))),
                       act(self.now['fc1'](act(self.now['fc0'](now)))), c.amax(1)], dim=1)
        cams = [act(self.depth['fc'](o['depth'])) * now[:, inputs.FLAG_INDEX['depth']:][:, :1],
                act(self.colour['fc'](o['colour'])) * now[:, inputs.FLAG_INDEX['colour']:][:, :1]]
        u = act(self.fuse['fc1'](act(self.fuse['fc0'](torch.cat([self.fuse['ln'](z), *cams], dim=1)))))
        return self.head['act'](u), self.head['cars'](u).view(-1, inputs.CAR_SLOTS, 3)


class Critic(nn.Module):
    """Sees the simulator's true state. Training only."""

    def __init__(self, dim: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, 256), nn.SiLU(), nn.Linear(256, 256), nn.SiLU(), nn.Linear(256, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def squash(raw, steer_limit, v_cap):
    """Raw action -> (steering rad, speed m/s), as the car applies it."""
    return torch.stack([steer_limit * torch.tanh(raw[..., 0]), torch.minimum(inputs.SPEED_SPAN * torch.sigmoid(raw[..., 1]), v_cap)], dim=-1)


def log_prob(raw, mean, log_std):
    return (-(raw - mean) ** 2 / (2 * torch.exp(2 * log_std)) - log_std - 0.5 * math.log(2 * math.pi)).sum(-1)
