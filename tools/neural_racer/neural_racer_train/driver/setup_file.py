"""driver_training.yaml: read, checked, and refused while nobody has signed it."""
from dataclasses import fields
from pathlib import Path

import yaml

from neural_racer_train import learn
from neural_racer_train.driver import courses, train, world

KEYS = {'cars', 'seeds', 'courses', 'world', 'train', 'ramps', 'signed_off_by'}
SEATS = {'nobody': world.NOBODY, 'parked': world.PARKED, 'steady': world.STEADY, 'weave': world.WEAVE, 'stopper': world.STOPPER,
         'past': world.PAST}
FASTEST = 9.0                                   # m/s, more than the motor controller allows


class SetupError(ValueError):
    pass


def _only(d, allowed, where):
    if not isinstance(d, dict):
        raise SetupError(f'{where} must be a mapping')
    wrong = set(d) - set(allowed)
    if wrong:
        raise SetupError(f'unknown keys in {where}: {sorted(wrong)}')
    return d


def load(path) -> dict:
    """{'cfg': TrainConfig, 'world': WorldConfig, 'jobs': course jobs, 'seeds', 'archive_every', 'signed_off_by'}"""
    d = _only(yaml.safe_load(Path(path).read_text(encoding='utf-8')) or {}, KEYS, str(path))
    missing = KEYS - set(d)
    if missing:
        raise SetupError(f'missing {sorted(missing)}')
    if d['ramps'] is not False:
        raise SetupError('ramps: true needs slopes in the training simulator, which it does not have yet')
    if not d['cars'] or set(d['cars']) - set(world.STEER_LIMIT):
        raise SetupError(f'cars must be from {sorted(world.STEER_LIMIT)}')
    seeds = d['seeds']
    if not seeds or len(set(seeds)) != len(seeds) or not all(isinstance(s, int) for s in seeds):
        raise SetupError('seeds must be different whole numbers')
    c = _only(d['courses'], ('folded', 'loops', 'club'), 'courses')
    if not 0 < c['folded'] + c['loops'] < learn.HELDOUT_SEED_BASE:
        raise SetupError('courses must stay below the held-out seeds')
    held = set(courses.CLUB) & learn.heldout_real()
    if held:
        raise SetupError(f'held-out courses would be trained on: {sorted(held)}')
    w = dict(_only(d['world'], ('beams', 'seconds', 'laps', 'v_cap', 'time_trial', 'seats'), 'world'))
    seats = {SEATS[k]: float(v) for k, v in _only(w.pop('seats'), SEATS, 'world.seats').items()}
    if min(seats.values()) < 0 or abs(sum(seats.values()) - 1.0) > 1e-6:
        raise SetupError('world.seats must add up to 1')
    low, high = (float(v) for v in w.pop('v_cap'))
    if not 0.5 <= low < high <= FASTEST:
        raise SetupError(f'world.v_cap must rise within 0.5 and {FASTEST}')
    if not 0.0 <= w['time_trial'] <= 1.0 or w['beams'] % 180:
        raise SetupError('time_trial must be a share, and beams a multiple of 180')
    t = dict(_only(d['train'], {f.name for f in fields(train.TrainConfig)} - {'seed'} | {'archive_every'}, 'train'))
    every = float(t.pop('archive_every', 1e8))
    kinds = {f.name: type(f.default) for f in fields(train.TrainConfig)}
    cfg = train.TrainConfig(**{k: kinds[k](v) for k, v in t.items()})
    if not 0.0 < cfg.follow_share < 0.5:
        raise SetupError('follow_share must be above 0 and below 0.5: the network has to drive alone for most of training')
    if seats.get(world.PAST, 0) > 0 and not cfg.past_selves:
        raise SetupError('seats for past selves, but train.past_selves is 0')
    wcfg = world.WorldConfig(cars=tuple(d['cars']), v_cap=(low, high), seats=seats, sensing=cfg.cars if cfg.past_selves else 1, **w)
    jobs = ([('club', n) for n in courses.CLUB] if c['club'] else []) + [('folded', k) for k in range(c['folded'])] \
        + [('loop', k) for k in range(c['loops'])]
    who = str(d['signed_off_by'] or '').strip()
    return {'cfg': cfg, 'world': wcfg, 'jobs': jobs, 'seeds': list(seeds), 'archive_every': every, 'signed_off_by': who}
