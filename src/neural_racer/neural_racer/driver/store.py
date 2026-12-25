"""Which networks may drive, and the command that says so.

    ros2 run neural_racer approve_driver ~/.ros/neural_racer/incoming/<id>

A model is a folder named by its id: driver.npz (weights and card), golden.npz (PyTorch's own answers), race_report.json
(neural_racer_train.driver.gate) and one jetson_<car>.json per car (driver_benchmark, run on that car). To drive, all of these
must pass on this car. `--shadow-only` skips the two reports; the node then only publishes on its own topic.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np

from neural_racer.driver import inputs
from neural_racer.driver.network import Network, NetworkError

DEFAULT_DIR = Path('~/.ros/neural_racer/drivers')
GOLDEN_ATOL = 1e-4                              # rad and m/s: far below what the servo and motor can resolve
APPROVED = 'approved.json'


class StoreError(ValueError):
    """This model must not be loaded. The message says why."""


def model_id(weights: dict) -> str:
    h = hashlib.sha256()
    for k in sorted(weights):
        h.update(k.encode())
        h.update(np.asarray(weights[k], dtype=np.float32).tobytes())
    return h.hexdigest()[:16]


def read(folder: Path) -> tuple[dict, dict]:
    """(weights, card), with the id checked against the weights."""
    try:
        with np.load(Path(folder) / 'driver.npz') as z:
            card = json.loads(str(z['card']))
            weights = {k: z[k] for k in z.files if k != 'card'}
    except (OSError, KeyError, ValueError) as exc:
        raise StoreError(f'{folder} has no usable driver.npz: {exc}') from exc
    if card.get('spec') != inputs.SPEC_VERSION:
        raise StoreError(f"the model uses input spec {card.get('spec')}, this code spec {inputs.SPEC_VERSION}")
    if not model_id(weights) == card.get('id') == Path(folder).name:
        raise StoreError(f'the weights in {folder} are not the ones its name says')
    return weights, card


def golden_error(net: Network, path: Path) -> float:
    """Largest difference from PyTorch's recorded commands, on recorded inputs."""
    with np.load(path) as z:
        blocks = {k: z[k] for k in inputs.SHAPES}
        want = z['command']
    if len(want) < 16:
        raise StoreError('golden.npz holds too few examples')
    worst = 0.0
    for i, w in enumerate(want):
        out = net.step({k: v[i] for k, v in blocks.items()})
        worst = max(worst, abs(out.steering - w[0]), abs(out.speed - w[1]))
    return worst


def _report(folder: Path, name: str, model: str) -> str | None:
    """Why this report does not let the model drive, or None."""
    try:
        r = json.loads((folder / name).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return f'{name} is missing'
    if r.get('model') != model:
        return f"{name} is about another model ({r.get('model')})"
    if r.get('pass') is not True:
        return f"{name} did not pass: {'; '.join(map(str, r.get('problems', []))) or 'no reason given'}"
    return None


def approve(folder: Path, car: str, by: str, shadow_only: bool = False, drivers: Path = DEFAULT_DIR) -> Path:
    folder, drivers = Path(folder).expanduser(), Path(drivers).expanduser()
    if not by.strip():
        raise StoreError('an approval needs a name')
    weights, card = read(folder)
    try:
        error = golden_error(Network(weights), folder / 'golden.npz')
    except (OSError, KeyError, NetworkError) as exc:
        raise StoreError(f'golden.npz cannot be checked: {exc}') from exc
    if not error <= GOLDEN_ATOL:
        raise StoreError(f'this car gets other commands than PyTorch did, by up to {error:.1e}')
    if not shadow_only:
        wrong = [w for w in (_report(folder, 'race_report.json', card['id']), _report(folder, f'jetson_{car}.json', card['id'])) if w]
        if wrong:
            raise StoreError('; '.join(wrong))
    target = drivers / card['id']
    if target.resolve() != folder.resolve():
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(folder, target)
    (target / APPROVED).write_text(json.dumps({
        'model': card['id'], 'car': car, 'by': by.strip(), 'at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'drive': not shadow_only}, indent=1) + '\n', encoding='utf-8')
    return target


def load(model: str, car: str, driving: bool, drivers: Path = DEFAULT_DIR) -> tuple[Network, dict]:
    """The approved network and its card. '' picks the only approved one."""
    drivers = Path(drivers).expanduser()
    if not model:
        found = sorted(p.parent.name for p in drivers.glob(f'*/{APPROVED}'))
        if len(found) != 1:
            raise StoreError(f'{len(found)} approved drivers in {drivers}' + (f': {", ".join(found)}; say which' if found else ''))
        model = found[0]
    folder = drivers / model
    try:
        a = json.loads((folder / APPROVED).read_text(encoding='utf-8'))
    except (OSError, ValueError) as exc:
        raise StoreError(f'driver {model!r} is not approved') from exc
    if a.get('model') != model or a.get('car') != car:
        raise StoreError(f"driver {model!r} was approved for {a.get('car')}, not {car}")
    if driving and a.get('drive') is not True:
        raise StoreError(f'driver {model!r} is approved for shadow mode only')
    weights, card = read(folder)
    return Network(weights), card


def main(argv=None, *, ask=input) -> int:
    from racerbot_car import paths
    ap = argparse.ArgumentParser(prog='approve_driver', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('folder', type=Path)
    ap.add_argument('--shadow-only', action='store_true')
    a = ap.parse_args(argv)
    try:
        car = paths.current_car_id()
        who = ask(f'Approve {a.folder.name} to {"ride along on" if a.shadow_only else "DRIVE"} {car}? Type your name, or nothing to stop: ')
        if not who.strip():
            print('Nothing approved.')
            return 1
        print(f'Approved: {approve(a.folder, car, who, a.shadow_only)}')
        return 0
    except (StoreError, RuntimeError) as exc:
        print(f'NOT approved: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
