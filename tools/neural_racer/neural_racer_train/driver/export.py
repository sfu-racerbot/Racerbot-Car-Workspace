"""A trained checkpoint as the folder the car loads: weights, a card and a set of answers to check itself against.

    python -m neural_racer_train.driver.export RUN/final.pt --out models/
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from neural_racer.driver import inputs, store
from neural_racer.driver.network import Network
from neural_racer_train.driver import courses, net, world


def weights(state: dict) -> dict:
    return {k: v.detach().cpu().numpy().astype(np.float32) for k, v in state.items() if k != 'log_std'}


def golden(state: dict, count: int = 64) -> dict:
    """Inputs from real simulated driving and PyTorch's own commands for them, for the car to check itself against."""
    made = courses.build([('folded', s) for s in range(6, 18)])
    library = [courses.entry(m) for m in sorted(made, key=lambda m: -len(m[1].spec.ramps))[:2]]                  # ramps as well
    w = world.World(count // 4, 3, library, world.WorldConfig(cars=('rb1', 'rb2')), seed=17)
    model = net.DriverNet()
    model.load_state_dict(state)
    kept = []
    for tick in range(80):
        o = w.observe()
        if tick % 20 == 19:
            kept.append({k: v[:, 0].clone() for k, v in o.items()})
        command = w.others_drive()
        command[:, 0] = w.follow_line(torch.full((w.E, w.C), 0.8), torch.zeros(w.E, w.C))[:, 0]
        w.reset(w.step(command)['end'])
    blocks = {k: torch.cat([o[k] for o in kept]) for k in kept[0]}
    limit = blocks['now'][:, inputs.NOW_INDEX['steer_limit']] * inputs.NOW['steer_limit'][1]
    cap = blocks['now'][:, inputs.NOW_INDEX['v_cap']] * inputs.NOW['v_cap'][1]
    with torch.no_grad():
        command = net.squash(model(blocks)[0], limit, cap)
    return {'command': command.numpy(), **{k: v.numpy().astype(np.float32) for k, v in blocks.items()}}


def export(checkpoint: Path, out: Path) -> Path:
    saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
    w = weights(saved['actor'])
    Network(w)                                                          # refuses anything the car would refuse
    name = store.model_id(w)
    card = {'spec': inputs.SPEC_VERSION, 'id': name, 'steps': int(saved['step']), 'cars': list(saved['world']['cars']),
            'trained': list(world.TRAINED), 'v_cap_max': saved['world']['v_cap'][1], 'train': saved['cfg']}
    folder = Path(out) / name
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / 'driver.npz', card=np.array(json.dumps(card, default=str)), **w)
    np.savez_compressed(folder / 'golden.npz', **golden(saved['actor']))
    error = store.golden_error(Network(w), folder / 'golden.npz')
    if error > store.GOLDEN_ATOL:
        raise store.StoreError(f'the car would drive differently from PyTorch, by up to {error:.1e}')
    (folder / 'card.json').write_text(json.dumps(card, indent=1, default=str) + '\n')
    return folder


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('checkpoint', type=Path)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args(argv)
    print(export(a.checkpoint, a.out))
    return 0


if __name__ == '__main__':
    sys.exit(main())
