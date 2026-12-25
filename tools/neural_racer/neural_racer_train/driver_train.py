"""The cluster stage that trains the Neural Racer that drives by itself (slurm/fir_train.sbatch's contract).

    python -m neural_racer_train.driver_train --setup tools/neural_racer/driver_training.yaml --check          # trains nothing
    python -m neural_racer_train.driver_train --setup ... --make-courses COURSES.npz --cpu-workers 12
    python -m neural_racer_train.driver_train --setup ... --benchmark --run-dir DIR --courses COURSES.npz
    python -m neural_racer_train.driver_train --setup ... --run-dir DIR --archive DIR --role seed0 --courses COURSES.npz --resume

Training refuses a setup nobody signed. The check, the courses and the benchmark need no signature: they train nothing that
is kept.
"""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import re
import sys
import time

import torch

from neural_racer_train.driver import courses, net, setup_file, train


def benchmark(s, library, run_dir: Path, device: str, counts, seconds: float = 40.0) -> dict:
    """Steps a second for each number of environments, a whole update at a time, and the memory each needs."""
    rows = []
    for envs in counts:
        cfg = replace(s['cfg'], envs=envs, steps=1e12, follow_share=1e-15)          # as in the race stage
        try:
            trainer = train.Trainer(cfg, s['world'], library, device)
            trainer.step = 1
            trainer.update(trainer.rollout())                                       # warm up
            first, start = trainer.step, time.time()
            while time.time() - start < seconds:
                trainer.update(trainer.rollout())
            rate = (trainer.step - first) / (time.time() - start)
            memory = torch.cuda.max_memory_allocated() / 2 ** 30 if device == 'cuda' else 0.0
            rows.append({'envs': envs, 'steps_per_s': round(rate), 'memory_gb': round(memory, 1)})
        except torch.cuda.OutOfMemoryError:
            rows.append({'envs': envs, 'steps_per_s': 0, 'memory_gb': None})
        print(rows[-1], flush=True)
        trainer = None
        if device == 'cuda':
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
    top = max(r['steps_per_s'] for r in rows)
    best = min((r for r in rows if r['steps_per_s'] >= 0.9 * top), key=lambda r: r['envs'])  # the smallest that is nearly as quick
    out = {'rows': rows, 'chosen': {'num_envs': best['envs']}, 'hours_per_seed': round(s['cfg'].steps / best['steps_per_s'] / 3600, 1)}
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / 'benchmark.json').write_text(json.dumps(out, indent=1) + '\n')
    print(f"best: {best['envs']} environments, {best['steps_per_s']} steps a second, about {out['hours_per_seed']} hours for one seed")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--setup', type=Path, required=True)
    ap.add_argument('--check', action='store_true')
    ap.add_argument('--make-courses', type=Path)
    ap.add_argument('--benchmark', action='store_true')
    ap.add_argument('--counts', default='1024,2048,4096,6144,8192,12288')
    ap.add_argument('--seconds', type=float, default=40.0)
    ap.add_argument('--run-dir', type=Path)
    ap.add_argument('--archive', type=Path)
    ap.add_argument('--role', default='seed0')
    ap.add_argument('--courses', type=Path)
    ap.add_argument('--cpu-workers', type=int, default=4)
    ap.add_argument('--num-envs', type=int, help='instead of the setup file\'s, from the benchmark')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--resume', action='store_true')
    a = ap.parse_args(argv)
    try:
        s = setup_file.load(a.setup)
    except (setup_file.SetupError, KeyError, TypeError) as exc:
        print(f'{a.setup}: {exc}', file=sys.stderr)
        return 2
    if a.num_envs:
        s['cfg'] = replace(s['cfg'], envs=a.num_envs)
    if a.check:
        c = s['cfg']
        size = sum(p.numel() for p in net.DriverNet().parameters())
        print(f"cars {', '.join(s['world'].cars)}; {len(s['jobs'])} courses; seeds {s['seeds']}; {c.steps:.2g} steps each, {c.envs} "
              f"environments of {c.cars} cars; {size} parameters; line follower gone after {0.8 * c.follow_share * c.steps:.2g} steps")
        print(f"signed off by: {s['signed_off_by'] or 'NOBODY, so training will refuse'}")
        return 0
    if a.make_courses:
        made = courses.build(s['jobs'], a.cpu_workers)
        courses.save(a.make_courses, made)
        print(f'{len(made)} of {len(s["jobs"])} courses in {a.make_courses}')
        return 0 if len(made) >= 0.5 * len(s['jobs']) else 1
    if a.run_dir is None or a.courses is None:
        ap.error('--run-dir and --courses are needed')
    if a.benchmark:
        benchmark(s, courses.load(a.courses), a.run_dir, a.device, [int(n) for n in a.counts.split(',')], a.seconds)
        return 0
    if not s['signed_off_by']:
        print(f'{a.setup}: signed_off_by is empty. A person has to sign this training off before it runs.', file=sys.stderr)
        return 3
    role = re.fullmatch(r'seed(\d+)', a.role)
    if role is None or int(role[1]) not in s['seeds']:
        print(f'role {a.role!r} is not one of the setup file\'s seeds {s["seeds"]}', file=sys.stderr)
        return 2
    archive = None if a.archive is None else a.archive / a.role
    return train.train(replace(s['cfg'], seed=int(role[1])), s['world'], courses.load(a.courses), a.run_dir, device=a.device,
                       resume=a.resume, archive=archive, archive_every=s['archive_every'], log=lambda m: print(m, flush=True))


if __name__ == '__main__':
    sys.exit(main())
