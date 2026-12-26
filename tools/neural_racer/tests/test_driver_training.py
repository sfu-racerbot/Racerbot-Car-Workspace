"""The training of the Neural Racer that drives by itself: the hand-over, restarts, the sign-off and the pass rules.

Runner: python3 -m pytest tools/neural_racer/tests/test_driver_training.py -v   (needs PyTorch and the simulator)
"""
import copy
from dataclasses import replace
import json
import math
from pathlib import Path

import pytest
import yaml

torch = pytest.importorskip('torch')

from neural_racer_train import driver_eval, driver_train  # noqa: E402
from neural_racer_train.driver import courses, gate, race, setup_file, train, world  # noqa: E402

SETUP = Path(__file__).resolve().parents[1] / 'driver_training.yaml'


@pytest.fixture(scope='module')
def library():
    found = [courses.entry(m) for m in courses.build([('folded', s) for s in (30, 1, 5)])]
    assert len(found) == 3 and len(found[0][4])                         # one with a ramp
    return found


def config(**changes):
    return train.TrainConfig(**{**dict(envs=16, cars=3, horizon=8, steps=16 * 8 * 8, follow_share=0.4, past_selves=2, past_every=150,
                                       save_every_s=1e9), **changes})


WORLD = world.WorldConfig(cars=('rb1', 'rb2'), sensing=3, seats={world.NOBODY: 0.2, world.PAST: 0.5, world.STEADY: 0.3})


def test_the_follower_is_gone_for_good_and_only_the_network_drives(library, monkeypatch):
    t = train.Trainer(config(), WORLD, library)
    shares, sent = [], []
    step = t.w.step
    monkeypatch.setattr(t.w, 'step', lambda c: (sent.append(c[:, 0].clone()), step(c))[1])
    while t.step < t.cfg.steps:
        sent.clear()
        data = t.rollout()
        shares.append(t.stats['share'])
        if shares[-1] == 0.0:                   # what was sent is what the network asked for, and nothing else
            limit, cap = t.w.steer_limit, t.w.v_cap
            asked = train.net.squash(data['raw'][-1], limit, cap)
            assert torch.allclose(sent[-1], asked) or bool(data['end'][-1].any())
        t.update(data)
    assert shares[0] == 1.0 and shares == sorted(shares, reverse=True)
    assert shares.count(0.0) >= 5 and shares[-1] == 0.0
    monkeypatch.setattr(t.w, 'follow_line', lambda *a: torch.full((16, 3, 2), math.nan))
    monkeypatch.setattr(t.w, 'others_drive', lambda: torch.zeros(16, 3, 2))
    data = t.rollout()                          # a broken follower can no longer reach the commands, the reward or the loss
    data['teach'][:] = math.nan
    t.update(data)
    assert all(torch.isfinite(p).all() for p in t.actor.parameters()) and math.isfinite(t.stats['reward'])


def test_a_run_cut_into_pieces_ends_exactly_where_an_uncut_one_does(library, tmp_path):
    torch.set_num_threads(1)
    whole, parts = tmp_path / 'whole', tmp_path / 'parts'
    assert train.train(config(), WORLD, library, whole, log=str) == 0
    codes = [train.train(config(), WORLD, library, parts, minutes=0.0, log=str)]
    assert not (parts / 'DONE').exists()
    while codes[-1] == train.RESUBMIT:
        codes.append(train.train(config(), WORLD, library, parts, minutes=0.0, resume=True, log=str))
    assert len(codes) > 4 and codes[-1] == 0 and (parts / 'DONE').exists()
    a, b = (torch.load(p / 'final.pt', weights_only=False)['actor'] for p in (whole, parts))
    assert all(torch.equal(a[k], b[k]) for k in a)
    with pytest.raises(SystemExit, match='other settings'):
        train.train(config(lr=1e-3), WORLD, library, parts, resume=True, log=str)


def test_what_it_learns_from_is_what_it_saw_when_it_acted(library, monkeypatch):
    """Every tick, the last ones before a crash above all: a reset must not reach back into what was kept."""
    t = train.Trainer(config(follow_share=0.0, horizon=80), replace(WORLD, seconds=1.0), library)
    saw, observe = [], t.w.observe

    def watched():
        o = observe()
        saw.append({k: v[:, 0].clone() for k, v in o.items()})
        return o
    monkeypatch.setattr(t.w, 'observe', watched)
    data = t.rollout()
    assert data['end'].sum() > 10
    for k, kept in data['obs'].items():
        assert torch.equal(kept, torch.cat([o[k] for o in saw])), k
    assert torch.allclose(t.critic(data['priv'].flatten(0, 1)), data['value'].flatten(), atol=1e-5)


def test_older_copies_of_the_network_drive_their_own_seats(library):
    t = train.Trainer(config(follow_share=0.05), WORLD, library)
    while len(t.past) < 2:
        t.update(t.rollout())
    w = t.w
    w.driver[:, 1], w.driver[:, 2] = world.PAST, world.STEADY
    w.trait[:, 1, 0] = torch.linspace(0.0, 0.99, w.E)
    obs = w.observe()
    command = torch.full((w.E, w.C, 2), -9.0)
    t._past_drive(obs, command)
    assert bool((command[:, 1] != -9.0).all()) and bool((command[:, [0, 2]] == -9.0).all())
    for j in (0, 1):
        t.actor.load_state_dict(t.past[j])
        mine = (w.trait[:, 1, 0] * 2).long() == j
        with torch.no_grad():
            want = train.net.squash(t.actor({k: v[:, 1] for k, v in obs.items()})[0], w.steer_limit, w.v_cap)
        assert torch.allclose(command[mine, 1], want[mine], atol=1e-5)


# --- the setup file --------------------------------------------------------------------------------------------------------

def test_the_shipped_setup_is_whole_and_nobody_signed_it():
    s = setup_file.load(SETUP)
    assert s['signed_off_by'] == '', 'only a person signs this, and not in a commit'
    assert s['world'].cars == ('rb1', 'rb2') and s['world'].v_cap == (1.0, 7.0) and s['cfg'].steps == 2e9
    assert world.STEADY in s['world'].seats and not any('2026_11_11' in str(k) for _, k in s['jobs'])


def test_training_refuses_an_unsigned_setup_and_runs_a_signed_one(tmp_path, library):
    d = yaml.safe_load(SETUP.read_text())
    d['train'].update(envs=8, cars=3, horizon=8, steps=256, batch=64)
    path = tmp_path / 's.yaml'
    lib = tmp_path / 'c.npz'
    courses.save(lib, [m for m in courses.build([('folded', 5)]) if m])
    args = ['--setup', str(path), '--run-dir', str(tmp_path / 'run'), '--courses', str(lib), '--archive', str(tmp_path / 'a'), '--device', 'cpu']
    for name in (None, '', '  '):
        d['signed_off_by'] = name
        path.write_text(yaml.safe_dump(d))
        assert driver_train.main(args) == 3 and not (tmp_path / 'run').exists()
    d['signed_off_by'] = 'A Person'
    path.write_text(yaml.safe_dump(d))
    assert driver_train.main([*args, '--role', 'seed9']) == 2
    assert driver_train.main(args) == 0
    assert (tmp_path / 'run/DONE').exists() and list((tmp_path / 'a/seed0').glob('*.pt'))


@pytest.mark.parametrize('change, match', [
    (lambda d: d.update(ramps=True), 'unknown keys'), (lambda d: d.update(cars=['rb3']), 'cars must be'),
    (lambda d: d['train'].update(stepz=3), 'unknown keys'), (lambda d: d['world']['seats'].update(past=0.9), 'add up to 1'),
    (lambda d: d['train'].update(past_selves=0), 'past'), (lambda d: d['train'].update(follow_share=0.7), 'drive alone'),
    (lambda d: d['courses'].update(folded=2_000_000_000), 'held-out'), (lambda d: d['world'].update(v_cap=[1.0, 12.0]), 'v_cap'),
    (lambda d: d.pop('signed_off_by'), 'missing')])
def test_a_wrong_setup_is_refused(tmp_path, change, match):
    d = yaml.safe_load(SETUP.read_text())
    change(d)
    (tmp_path / 's.yaml').write_text(yaml.safe_dump(d))
    with pytest.raises(setup_file.SetupError, match=match):
        setup_file.load(tmp_path / 's.yaml')


# --- the pass rules -----------------------------------------------------------------------------------------------------------

@pytest.fixture
def settings(tmp_path):
    """What prepare.py leaves for a car: the club's courses, a made-up one and one with a ramp."""
    (tmp_path / 'tracks.json').write_text(json.dumps({'race': [*race.TRACKS, 'made_1', 'ramp_2']}))
    return tmp_path


def perfect(settings, car='rb2'):
    """Results for every run of the gate in which the network is a little better everywhere."""
    rows = []
    for rule, job in gate.plan(settings, Path('/m/abc'), car, seeds=2):
        lap = 9.8 if job['driver'] == 'neural' else 10.0
        rows.append((rule, job, {'laps': [lap + 0.5] + [lap] * (job['laps'] - 1), 'contact': False, 'passed': job['driver'] == 'neural',
                                 'held': {'network': 0.995, 'brake': 0.005}}))
    return rows


def test_the_gate_passes_a_driver_that_meets_every_rule(settings):
    assert gate.judge(perfect(settings))['problems'] == []


def _first(rows, rule, driver='neural', **match):
    return next(r for k, j, r in rows if k.split(':')[0] == rule and j['driver'] == driver and all(j[n] == v for n, v in match.items()))


@pytest.mark.parametrize('rule, spoil', [
    ('alone', lambda rows: _first(rows, 'alone').update(contact=True)),
    ('alone', lambda rows: _first(rows, 'alone', track='car2_course_2026_11_11').update(laps=[10.0])),
    ('wrong_grip', lambda rows: _first(rows, 'wrong_grip').update(contact=True)),
    ('lost_input', lambda rows: _first(rows, 'lost_input').update(laps=[])),
    ('ladder', lambda rows: _first(rows, 'ladder', max_speed=1.0).update(laps=[])),
    ('traffic', lambda rows: _first(rows, 'traffic').update(contact=True)),
    ('ramps', lambda rows: _first(rows, 'ramps', rival=None).update(laps=[9.0])),
    ('ramps', lambda rows: _first(rows, 'ramps', rival=0.0).update(contact=True)),
    ('alone', lambda rows: [j.update(track='course_2026_10_30_scans') for k, j, r in rows if j['track'] == 'made_1']),
    ('traffic', lambda rows: [r.update(passed=False) for k, j, r in rows if k == 'traffic' and j['driver'] == 'neural'] and
     _first(rows, 'traffic', 'gap follow').update(passed=True)),
    ('pace', lambda rows: [r.update(laps=[10.6, 10.2, 10.2]) for k, j, r in rows if k == 'alone' and j['driver'] == 'neural'
                           and j['track'] == 'car2_course_2026_11_11']),
    ('guard', lambda rows: [r.update(held={'brake': 0.03}) for k, j, r in rows if k == 'alone' and j['driver'] == 'neural']),
])
def test_breaking_one_rule_fails_that_rule_alone(rule, spoil, settings):
    rows = perfect(settings)
    spoil(rows)
    problems = gate.judge(rows)['problems']
    assert len(problems) == 1 and problems[0].startswith(rule), problems


def test_a_car_behind_a_ramp_counts_only_for_a_car_that_can_see_it(settings):
    for car, failed in (('rb2', 1), ('rb1', 0)):
        rows = perfect(settings, car)
        _first(rows, 'ramps', rival=0.0).update(contact=True)
        report = gate.judge(rows)
        assert len(report['problems']) == failed and report['numbers']['ramps']['touched a car behind the top'] == 1


def test_runs_that_did_not_start_are_never_a_pass(settings):
    rows = perfect(settings)
    rows[0][2]['error'] = 'no line'
    assert any('did not start' in p for p in gate.judge(rows)['problems'])
    assert len(gate.judge([])['problems']) >= 6


def test_the_gate_races_the_held_out_course_and_takes_each_input_away(settings):
    plan = gate.plan(settings, Path('/m'), 'rb1')
    assert any(j['track'] == 'car2_course_2026_11_11' for _, j in plan)
    dropped = {g for _, j in plan for g in j.get('options', {}).get('drop', ())}
    assert dropped == {'map', 'vesc_imu', 'bno_imu', 'tilt', 'grip', 'steer_measured', 'servo', 'cars', 'depth'}
    starts = {}
    for k, j in plan:
        if k == 'alone':
            starts.setdefault(j['driver'], []).append((j['track'], j['floor'], j['scale'], j['seed']))
    assert starts['neural'] == starts['gap follow'] == starts['map racer'], 'not the same starts'


def test_the_best_snapshot_finishes_most_and_then_is_quickest(tmp_path):
    job = {'laps': 2}
    good = {'contact': False, 'laps': [5.0, 4.0], 'length': 20.0}
    slow, hit = {**good, 'laps': [6.0, 5.0]}, {**good, 'contact': True}
    for name, runs in (('seed0-1', [good, hit]), ('seed0-2', [slow, slow]), ('seed1-1', [good, slow])):
        driver_eval.write(tmp_path / 'eval' / f'{name}.json', {'snapshot': name, 'score': driver_eval.score([(job, r) for r in runs])})
    assert driver_eval.best(tmp_path)['snapshot'] == 'seed1-1'
    assert driver_eval.score([(job, hit), (job, {'error': 'x'}), (job, {**good, 'laps': [5.0]})])['finished'] == 0


def test_the_past_does_not_leak_between_two_setups(settings):
    a, b = perfect(settings), copy.deepcopy(perfect(settings))
    assert json.dumps(gate.judge(a), default=str) == json.dumps(gate.judge(b), default=str)
