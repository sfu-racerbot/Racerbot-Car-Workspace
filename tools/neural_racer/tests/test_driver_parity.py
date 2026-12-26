"""The network must meet the same inputs on the car as in training, and give the same answers.

Runner: python3 -m pytest tools/neural_racer/tests/test_driver_parity.py -v   (needs PyTorch)
"""
import math

import numpy as np
import pytest

torch = pytest.importorskip('torch')

from neural_racer.driver import guard, inputs, ramps  # noqa: E402
from neural_racer.driver.map_view import Line, MapView  # noqa: E402
from neural_racer.driver.network import Network  # noqa: E402
from neural_racer_train import tracks  # noqa: E402
from neural_racer_train.driver import courses, export, net, world  # noqa: E402


def load(seed):
    """One folded course as training holds it, and as the car would load it."""
    made = courses.make(('folded', seed))
    library = courses.entry(made)
    raster, line, rows = made[1], made[2], library[4]
    return library, MapView(raster.occupancy, raster.resolution, *raster.origin, rows), Line(line[:, :2], line[:, 2], line[:, 4], line[:, 5], rows)


@pytest.fixture(scope='module')
def course():
    return load(5)


@pytest.fixture(scope='module')
def ramped():
    library, view, line = load(RAMPED)
    assert len(library[4]) and len(view.ramps)
    return library, view, line


RAMPED = 30


def drive(library, ticks, cars=1, **fixed):
    """A world, driven by the line follower with its observations kept in step."""
    torch.manual_seed(0)
    w = world.World(3, cars, [library], world.WorldConfig(cars=('rb2',), beams=180, fixed={
        'perfect_map': True, 'hard': 0.0, 'v0': 0.0, 'mu': 0.6, 'v_cap': 2.0, **fixed}), seed=5)
    seen = [w.observe()]
    for _ in range(ticks):
        command = w.others_drive()
        command[:, 0] = w.follow_line(torch.full((3, cars), 0.6), torch.zeros(3, cars))[:, 0]
        w.step(command)
        seen.append(w.observe())
    return w, seen


@pytest.mark.parametrize('which', ['course', 'ramped'])
def test_every_input_the_car_builds_is_the_one_training_saw(which, request):
    library, view, line = request.getfixturevalue(which)
    have = {f'have_{g}': 1 for g in world.MISSING if g not in ('practice', 'corner_points')}
    start = {}
    if which == 'ramped':                                                # 1.2 m before the first ramp, at 2 m/s
        first = int(np.flatnonzero(library[3][:, 6])[0])
        start = {'start': (first / 512 - 1.2 / line.length) % 1.0, 'v0': 2.0}
    w, _ = drive(library, 0, alone=1, have_practice=0, have_corner_points=0, lean=ramps.LEAN, **{**have, **start})
    w.hist.zero_()                                                       # drive() already looked once
    memory = inputs.Memory()
    cfg, on_floor, high = guard.GuardConfig(laser_x=float(w.p.lidar_offset_x[0]), laser_z=float(w.heights_told[0]),
                                            wheelbase=float(w.p.wheelbase[0])), 0, 0.0
    for tick in range(60 if which == 'ramped' else 25):
        state = w.gen.get_state()
        value, _ = w.signals()                                          # the same noise that observe() is about to draw
        w.gen.set_state(state)
        o = w.observe()
        x, y, yaw = (float(v[0, 0]) for v in w.rear_axle())
        ahead, _ = line.ahead(x, y, yaw)
        ahead[2] = np.minimum(ahead[2] * math.sqrt(0.85 * float(w.told[0, :2].min()) / courses.REFERENCE_GRIP), 2.0) * float(w.line_error[0, 0])
        ahead[2] = np.minimum(ahead[2], np.interp(inputs.LINE_AT, np.arange(0, 20, 0.05), line.near(x, y, yaw, line.locate(x, y), 19.95, 0.05)[:, 4]
                              .clip(max=99)) * w.HOP * float(w.line_error[0, 0]))
        ahead[4:6] = np.maximum(ahead[4:6] + float(w.line_error[0, 1]), 0.0)
        pose = [float(v[0, 0]) for v in w.believed()]
        scan, valid = w.scans[0, 0, 0].double().numpy(), w.valid[0, 0].numpy()
        expected, ground, nose = view.expected(*pose, cfg, ramps.lean(float(value['speed'][0, 0]), float(value['bno_gyro_z'][0, 0])))
        floor, high = ramps.is_floor(scan, valid, ground).astype(np.float32), max(high, nose)
        got = inputs.build(memory, inputs.Signals(scan, valid, {k: float(v[0, 0]) for k, v in value.items()}, map_ranges=expected, line=ahead,
                                                  floor=floor, depth=w.picture[0, 0].double().numpy()))
        for block, loose in (('now', 1e-4), ('history', 1e-4), ('cars', 1e-6), ('depth', 1e-6), ('colour', 0)):
            want = o[block][0, 0].numpy()
            worst = np.unravel_index(np.abs(got[block] - want).argmax(), want.shape)
            assert np.abs(got[block] - want).max() <= loose, (tick, block, worst, got[block][worst], want[worst])
        want = o['line'][0, 0].numpy()
        assert np.abs(got['line'][[0, 1, 4, 5]] - want[[0, 1, 4, 5]]).max() < 0.03, tick
        assert np.abs(got['line'][2] - want[2]).max() < 0.06, tick       # a crest's limit may start one point earlier
        assert np.abs(got['line'][3] - want[3]).max() < 0.15, tick       # curvature: two ways to differentiate one line
        assert np.abs(got['line'][6:8] - want[6:8]).mean() < 0.02, tick  # slope and bank: a step may fall one point earlier
        want = o['scan'][0, 0].numpy()
        assert np.array_equal(got['scan'][[1, 5]], want[[1, 5]]) and np.abs(got['scan'][[0, 2]] - want[[0, 2]]).max() < 1e-5
        assert np.abs(got['scan'][3] - want[3]).mean() < 0.02 and np.abs(got['scan'][4] - want[4]).mean() < 0.05, tick
        assert np.abs(got['scan'][6] - want[6]).sum() <= 6, tick         # a beam at the edge of the tolerance
        on_floor += want[6].sum()
        w.step(w.follow_line(torch.full((3, 1), 0.6), torch.zeros(3, 1)))
        # the car's order: this tick's command is the next tick's "previous command"
    if which == 'ramped':
        assert on_floor > 500 and high > 0.05, 'the drive never met the ramp'


def test_the_car_is_told_a_place_that_is_a_little_wrong(course):
    w, _ = drive(course[0], 40, perfect_map=False)
    x, y, yaw = w.rear_axle()
    bx, by, byaw = w.believed()
    off = torch.hypot(bx - x, by - y)
    assert (off > 0.002).all() and (off < 0.3).all() and (byaw != yaw).all()
    still = w.map_error.unsqueeze(1)[..., 0]
    assert not torch.allclose(bx - x, still, atol=1e-4), 'it wanders as well'


def test_numpy_and_pytorch_give_the_same_command(course):
    _, seen = drive(course[0], 70, cars=3, alone=0)
    torch.manual_seed(3)
    model = net.DriverNet()
    with torch.no_grad():
        for p in model.parameters():
            p += 0.05 * torch.randn(p.shape)                            # nothing left at zero to hide a wrong column
    car = Network(export.weights(model.state_dict()))
    worst = 0.0
    for o in seen[::7]:
        one = {k: v[:, 0] for k, v in o.items()}
        one['depth'], one['colour'] = torch.rand(3, inputs.DEPTH_DIM), torch.randn(3, inputs.COLOUR_DIM)
        one['now'][:, [inputs.FLAG_INDEX['depth'], inputs.FLAG_INDEX['colour']]] = 1.0
        one['now'][0, inputs.NOW_INDEX['v_cap']] = 0.5 / inputs.NOW['v_cap'][1]             # one that asks for more than it may have
        with torch.no_grad():
            raw, guess = model(one)
        limit = one['now'][:, inputs.NOW_INDEX['steer_limit']] * inputs.NOW['steer_limit'][1]
        cap = one['now'][:, inputs.NOW_INDEX['v_cap']] * inputs.NOW['v_cap'][1]
        want = net.squash(raw, limit, cap)
        assert float(want[0, 1]) == pytest.approx(0.5) and float(want[1, 1]) < 2.0
        for k in range(3):
            out = car.step({n: v[k].numpy() for n, v in one.items()})
            worst = max(worst, abs(out.steering - float(want[k, 0])), abs(out.speed - float(want[k, 1])),
                        float(np.abs(out.cars[:, 1:] / 5.0 - guess[k, :, 1:].numpy()).max()))
    assert worst < 1e-4


def test_an_input_nothing_was_trained_on_changes_nothing(course):
    _, seen = drive(course[0], 60)
    model = net.DriverNet()
    # a few real training steps: the columns must still be at zero afterwards
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    for o in seen[-3:]:
        one = {k: v[:, 0] for k, v in o.items()}
        opt.zero_grad()
        model(one)[0].square().sum().backward()
        opt.step()
    one = {k: v[:1, 0].clone() for k, v in seen[-1].items()}
    before = model(one)[0]
    for name, (group, _, _) in inputs.NOW.items():
        if group in net.UNTRAINED_GROUPS:
            one['now'][:, inputs.NOW_INDEX[name]] = 2.0
    for g in net.UNTRAINED_GROUPS:
        if g not in ('depth', 'colour'):
            one['now'][:, inputs.FLAG_INDEX[g]] = 1.0
    one['history'][:, list(inputs.HISTORY).index('motor_current')] = 1.0
    assert torch.equal(before, model(one)[0])
    one['now'][:, inputs.NOW_INDEX['speed']] += 0.5                     # while a trained one does change it
    assert not torch.equal(before, model(one)[0])


def test_nothing_in_a_time_trial_says_another_car_could_exist(course):
    w, seen = drive(course[0], 5, cars=3, alone=1)
    assert not w.active[:, 1:].any()
    for o in seen:
        assert float(o['now'][..., inputs.NOW_INDEX['cars_possible']].abs().max()) == 0.0
        assert float(o['now'][..., inputs.FLAG_INDEX['cars']].abs().max()) == 0.0 and float(o['cars'].abs().max()) == 0.0
    w, seen = drive(course[0], 5, cars=3, alone=0, have_cars=1)
    assert float(seen[-1]['now'][..., inputs.NOW_INDEX['cars_possible']].min()) == 1.0


def test_quick_ranges_are_the_exact_ones_to_a_few_centimetres(course):
    from neural_racer_train.gpu_sim import lidar
    w, _ = drive(course[0], 3, cars=2, alone=0)
    x, y, yaw = (v[:, :1] for v in w.rear_axle())
    exact = lidar.cast(w.pool, w.slot, *w.rear_axle(), w.angles, None, cast_limit=inputs.R_MAX, iters=300, refine=12)[:, :1]
    quick = world.cast(w.pool, w.slot, x, y, yaw, w.angles, steps=w.cfg.cast_steps)
    off = (quick - exact).abs()
    assert float(off.median()) < 0.01 and float((off > 0.05).float().mean()) < 0.05


def test_folded_courses_can_be_driven():
    made = [courses.make(('folded', s)) for s in range(20)]
    made = [m for m in made if m]
    assert len(made) >= 8
    for _, raster, line in made:
        assert not tracks.check(raster.spec, courses.FOLDED)
        assert np.abs(line[:, 3]).max() < math.tan(0.33) / 0.36 + 0.05, 'a bend car 1 cannot steer'
        assert line[:, 4:6].min() > 0.155, 'the line passes a wall closer than half the car'


def test_a_held_out_course_is_refused():
    from neural_racer_train import learn
    with pytest.raises(ValueError, match='held out'):
        courses.make(('club', sorted(learn.heldout_real())[0]))
    with pytest.raises(ValueError, match='held-out'):
        courses.make(('folded', learn.HELDOUT_SEED_BASE))
