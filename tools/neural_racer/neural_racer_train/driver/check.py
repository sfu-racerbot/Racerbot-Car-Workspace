"""How a checkpoint drives, quickly: thousands of runs in the training simulator, no exploration noise, fixed conditions.

    python -m neural_racer_train.driver.check RUN/last.pt --courses unseen.npz [--case solo --case "no map" ...]

Good for comparing two checkpoints, or one with and without an input. What counts for driving a car is gate.py.
"""
import argparse
import sys
from pathlib import Path

import torch

from neural_racer_train.driver import courses, net, train, world

ALL = {f'have_{g}': 1 for g in world.MISSING}
SOLO = {**ALL, 'alone': 1, 'have_cars': 0, 'have_practice': 0, 'have_corner_points': 0}
CASES = {
    'solo': SOLO,
    'practised': {**SOLO, 'have_practice': 1, 'have_corner_points': 1},
    'practised speeds only': {**SOLO, 'have_practice': 1},
    'no grip number': {**SOLO, 'have_grip': 0},
    'grip number 15% high': {**SOLO, 'grip_error': 0.15},
    'grip number 15% low': {**SOLO, 'grip_error': -0.15},
    'no line': {**SOLO, 'have_line': 0},
    'no map scan': {**SOLO, 'have_map_scan': 0},
    'no map at all': {**SOLO, 'have_line': 0, 'have_map_scan': 0},
    'no IMU': {**SOLO, 'have_vesc_imu': 0, 'have_bno_imu': 0, 'have_tilt': 0},
    'no wheel speed': {**SOLO, 'have_wheel': 0, 'have_fused': 0},
    'no steering feedback': {**SOLO, 'have_steer_measured': 0, 'have_servo': 0},
    'slick floor': {**SOLO, 'mu': 0.30},
    'grippy floor': {**SOLO, 'mu': 0.70},
    'traffic': {**ALL, 'alone': 0, 'have_practice': 0, 'have_corner_points': 0},
    'traffic, no tracker': {**ALL, 'alone': 0, 'have_cars': 0, 'have_practice': 0, 'have_corner_points': 0},
}


def load(path) -> net.DriverNet:
    model = net.DriverNet()
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=False)['actor'])
    return model.eval()


def run(model, library, fixed: dict, envs: int = 256, seconds: float = 25.0, v_cap: float = 5.0, cars=('rb1', 'rb2'), seed: int = 99) -> dict:
    """The same starts for every model; model None drives with the training's line follower."""
    w = world.World(envs, 3, library, world.WorldConfig(cars=cars, seconds=seconds, laps=99.0, fixed={'v_cap': v_cap, 'hard': 0.0, **fixed}),
                    seed=seed)
    alive = torch.ones(envs, dtype=torch.bool)
    metres, ticks, passes, touched = torch.zeros(envs), torch.zeros(envs), torch.zeros(envs), torch.zeros(envs, dtype=torch.bool)
    ones = torch.ones(envs, 3)
    with torch.no_grad():
        for _ in range(int(seconds / world.CONTROL_DT) - 1):
            command = w.others_drive()
            if model is None:
                command[:, 0] = w.follow_line(train.HELPER_PACE * ones, 0 * ones)[:, 0]
            else:
                o = {k: v[:, 0] for k, v in w.observe().items()}
                command[:, 0] = net.squash(model(o)[0], w.steer_limit, w.v_cap)
            out = w.step(command)
            metres += out['progress'] * alive
            ticks += alive
            passes += out['passed'] * alive
            touched |= out['terminal'] & alive
            alive &= ~out['terminal']
    return {'clean': round(float((~touched).float().mean()), 3), 'speed': round(float(metres.sum() / (ticks.sum() * world.CONTROL_DT)), 3),
            'm_per_touch': round(float(metres.sum() / max(int(touched.sum()), 1)), 1), 'passes': int(passes.sum())}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('checkpoint', type=Path, nargs='?', help='none: the line follower')
    ap.add_argument('--courses', type=Path, required=True)
    ap.add_argument('--case', action='append', choices=list(CASES))
    ap.add_argument('--envs', type=int, default=256)
    ap.add_argument('--threads', type=int, default=2)
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)
    model, library = None if a.checkpoint is None else load(a.checkpoint), courses.load(a.courses)
    for name in a.case or CASES:
        r = run(model, library, CASES[name], a.envs)
        print(f"{name:24s} clean {100 * r['clean']:5.1f}%  {r['speed']:.2f} m/s  {r['m_per_touch']:7.1f} m per touch  passes {r['passes']}", flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
