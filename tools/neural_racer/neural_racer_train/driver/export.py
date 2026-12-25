"""A trained checkpoint as the file the car loads: driver.npz with the weights and a card. No PyTorch on the car.

    python -m neural_racer_train.driver.export RUN/final.pt --out models/
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

from neural_racer.driver import inputs
from neural_racer.driver.network import Network


def weights(state: dict) -> dict:
    return {k: v.detach().cpu().numpy().astype(np.float32) for k, v in state.items() if k != 'log_std'}


def model_id(w: dict) -> str:
    h = hashlib.sha256()
    for k in sorted(w):
        h.update(k.encode())
        h.update(w[k].tobytes())
    return h.hexdigest()[:16]


def export(checkpoint: Path, out: Path) -> Path:
    saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
    w = weights(saved['actor'])
    Network(w)                                                          # refuses anything the car would refuse
    name = model_id(w)
    card = {'spec': inputs.SPEC_VERSION, 'id': name, 'steps': int(saved['step']), 'cars': list(saved['world']['cars']),
            'v_cap_max': saved['world']['v_cap'][1], 'train': saved['cfg']}
    folder = Path(out) / name
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / 'driver.npz', card=np.array(json.dumps(card, default=str)), **w)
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
