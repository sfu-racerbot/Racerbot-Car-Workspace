"""From the tuner's measurements to the drivers' settings, with the arithmetic in the open. No ROS, numpy only.

``summarise`` turns one clean LimitTester session into numbers with ranges: cornering limit left and right, braking
limit and delay, steering delay and understeer. ``settings`` turns those into driver settings, each with a reason a
person can check. Nothing here writes a file or touches a driver: racerbot_car.venue does, after a person approves.

A range is where the true value should lie about 19 times in 20, from the spread of this session's own readings. Every
driver setting is taken from the careful end of its range, then reduced by the margin.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

MARGIN = 0.85                 # drivers may ask for this share of the measured limit
MARGIN_MAX = 0.95
CORNERING_MOST = 4.0          # m/s^2: no floor makes a driver ask for more (racerbot_car.venue.BOUNDS)
TOP_SPEED = 5.0               # m/s, the drivers' max_speed
SENSING_ALLOWANCE = 0.20      # s, what following_response_sec counts on top of the car's own braking delay


@dataclass(frozen=True)
class Reading:
    value: float
    low: float
    high: float
    unit: str
    note: str = ''

    def as_dict(self):
        return dict(value=round(self.value, 4), low=round(self.low, 4), high=round(self.high, 4), unit=self.unit,
                    note=self.note)


@dataclass(frozen=True)
class Setting:
    config: str
    node: str
    key: str
    value: float
    why: str


# --- the measurements ---------------------------------------------------------------------

def wheel_scale(measurements):
    """(wheel speed over ground speed, standard error), from every steady straight of the session."""
    values = [measurements['steering_steps']['wheel_over_ground']]
    values += [s['wheel_over_ground'] for s in measurements.get('stops', [])]
    values = np.asarray(values, float)
    if len(values) < 2:
        return float(values[0]), 0.02
    return float(np.mean(values)), max(0.008, float(np.std(values, ddof=1)) / math.sqrt(len(values)))


def cornering(circle, used_scale, scale, scale_se) -> Reading:
    """One side's limit. ``used_scale`` is the wheel scale the climb was driven with, ``scale`` the session's best."""
    fix = used_scale / scale
    best, again = circle['limit'] * fix, circle['repeat'] * fix
    value = 0.5 * (best + again)
    spread = math.sqrt((2.0 * scale_se * value) ** 2 + (best - again) ** 2 + (0.02 * value) ** 2)
    # A tyre that was still creeping up at the top has a little more than was seen.
    steps = circle['steps']
    more = max(0.0, 1.5 * (steps[-1][1] - steps[-3][1])) * fix if len(steps) >= 3 else 0.0
    return Reading(value, value - spread, value + spread + more, 'm/s^2',
                   f'{len(steps)} speeds, reached twice: {best:.2f} and {again:.2f}')


def understeer(circle) -> Reading:
    """Extra steering (degrees) per m/s^2 of cornering, over the climb up to 80% of the limit."""
    steps = np.asarray([s[:4] for s in circle['steps']])
    keep = steps[:, 1] <= 0.8 * circle['limit']
    if keep.sum() < 4:
        keep = np.arange(len(steps)) < 4
    delivered, turned = steps[keep, 1], steps[keep, 3] / steps[keep, 2]
    wheelbase = math.tan(abs(circle['steer'])) / circle['k_ref']      # the wheelbase this car steers like
    used = np.degrees(np.arctan(turned * wheelbase))
    lost = math.degrees(abs(circle['steer'])) - used
    c, cov = np.polyfit(delivered, lost, 1, cov='unscaled') if keep.sum() < 4 else np.polyfit(delivered, lost, 1, cov=True)
    se = float(math.sqrt(max(cov[0, 0], 0.0)))
    return Reading(float(c[0]), float(c[0]) - 2 * se, float(c[0]) + 2 * se, 'deg per m/s^2')


def braking(stops, scale) -> tuple:
    """(limit, delay): the hardest deceleration over the ground, and how long after a slower command it bites."""
    value, spread = plateau([(s['ask'], s['decel'], s['decel_sd']) for s in stops])
    limit = Reading(value, value - spread, value + spread, 'm/s^2',
                    f"{len(stops)} stops from {stops[-1]['start_speed']:.1f} m/s, wheels {100 * stops[-1]['slip']:.0f}% "
                    'slower than the ground in the hardest')
    # How far the car trails a falling command, in time. Only stops that kept up with the ask say this: past the limit
    # the car falls further and further behind.
    kept_up = [s for s in stops if s['wheel_decel'] >= 0.85 * s['ask']] or stops[:1]
    lag = np.asarray([s['offset'] / s['wheel_decel'] for s in kept_up])
    value, spread = float(np.mean(lag)), 2.0 * _se(lag, 0.04)
    delay = Reading(value, max(0.0, value - spread), value + spread, 's',
                    f'how long the car trailed a falling speed command, over {len(lag)} stops')
    return limit, delay


def plateau(stops) -> tuple:
    """(level, spread) of stops that follow the ask up to a limit and no further: least squares over every stop, because
    the single hardest reading of several noisy ones is always too high."""
    ask, got, sd = np.asarray(stops, float).T
    sd = np.maximum(sd, 0.04 * got)
    levels = np.arange(0.5, float(ask[-1]) + 0.005, 0.01)
    cost = np.sum(((np.minimum(ask[None, :], levels[:, None]) - got[None, :]) / sd[None, :]) ** 2, axis=1)
    value = float(levels[int(np.argmin(cost))])
    past = ask > value
    scatter = float(np.std((got - np.minimum(ask, value)), ddof=1)) if len(ask) > 2 else 0.0
    each = max(scatter, float(np.mean(sd)))
    return value, 2.0 * each / math.sqrt(max(1, int(past.sum())))


def _se(values, floor):
    if len(values) < 2:
        return floor
    return max(floor / math.sqrt(len(values)), float(np.std(values, ddof=1)) / math.sqrt(len(values)))


def steering_delay(log, servo_gain, servo_rate) -> Reading:
    """Seconds from a steering command to the wheels starting to follow it, with the servo gain and speed the
    controller already assumes. So the three together turn the simulated wheels when the real car turned."""
    t = log.array('t') - log.t[0]
    steer, speed, yaw = log.array('steer'), log.array('speed'), log.array('yaw_rate')
    use = speed > 1.0
    fine = np.arange(0.0, t[-1], 0.005)
    # Commands hold between ticks.
    command = steer[np.clip(np.searchsorted(t, fine, side='right') - 1, 0, len(t) - 1)]
    wheel, angle = np.zeros(len(fine)), 0.0
    for i, target in enumerate(command):
        angle += min(max(servo_gain * (target - angle), -servo_rate), servo_rate) * 0.005
        wheel[i] = angle
    delays, errors = np.arange(0.0, 0.2001, 0.0025), []
    for delay in delays:
        turned = np.interp(t - delay, fine, wheel, left=0.0) * speed
        basis = np.column_stack((turned[use], speed[use], np.ones(use.sum())))
        errors.append(float(np.sum((yaw[use] - basis @ np.linalg.lstsq(basis, yaw[use], rcond=None)[0]) ** 2)))
    errors = np.asarray(errors)
    best = int(np.argmin(errors))
    noise = errors[best] / max(int(use.sum()) - 4, 1)
    inside = delays[errors <= errors[best] + 4.0 * noise]
    # Half a control tick either way: commands and gyro readings are only that well aligned.
    return Reading(float(delays[best]), max(0.0, float(inside[0]) - 0.0125), float(inside[-1]) + 0.0125, 's',
                   f'with the servo at {servo_gain:g}/s and {servo_rate:g} rad/s')


def summarise(measurements, *, servo_gain=15.0, servo_rate=2.5) -> dict:
    """Every number of a clean session, as Readings by name, plus ``braking_limited_by``."""
    used = measurements['steering_steps']['wheel_over_ground']
    scale, se = wheel_scale(measurements)
    out = {}
    for side in ('left', 'right'):
        circle = measurements[f'circle_{side}']
        out[f'cornering_{side}'] = cornering(circle, used, scale, se)
        out[f'understeer_{side}'] = understeer(circle)
    out['braking'], out['braking_delay'] = braking(measurements['stops'], scale)
    out['steering_delay'] = steering_delay(measurements['steer_log'], servo_gain, servo_rate)
    out['wheel_over_ground'] = Reading(scale, scale - 2 * se, scale + 2 * se, '')
    commands = [s['start_speed'] / s['command_speed'] for s in measurements['stops']]
    out['ground_over_command'] = Reading(float(np.mean(commands)), float(np.min(commands)), float(np.max(commands)), '')
    out['braking_limited_by'] = measurements['stop_kind']
    return out


# --- the drivers' settings -------------------------------------------------------------------

def lateness(brake, assumed) -> float:
    """Seconds of extra delay that make stopping at ``assumed`` m/s^2 as long as at ``brake``, from TOP_SPEED.

    Two braking settings have a second job. gap_follow's ``max_braking_decel`` also sets how far its arc guard looks: lower
    it, and the guard bends the car away from tight corners (in the simulator, onto a wall). ``following_brake`` is also
    what the car ahead is assumed to brake with. So poor brakes go into the delay beside each, which only ever slows the
    car: v * T + v^2 / (2 a) is matched at TOP_SPEED and longer than the real stop at every speed below it."""
    return max(0.0, 0.5 * TOP_SPEED * (1.0 / brake - 1.0 / assumed))


def settings(readings, circles, today, *, margin=MARGIN) -> list:
    """The settings to propose, given ``today``: {config: {key: value the car uses now}}.

    What each number does was read from the code (docs/venue-tuner.md, "What each setting does"):

    * The drivers turn a lateral limit into a speed with v = sqrt(limit / curvature) and send that speed to the motor
      controller. So the limit is divided by (real speed per commanded speed) squared, and where the curvature comes
      from the steering command, by how much more than the command the car really turns.
    * A braking value is a promise ("I can stop this hard") and a delay is a warning. Both only ever get more careful
      than today's: a good floor never makes the car trust its brakes more.
    """
    if not 0.5 <= margin <= MARGIN_MAX:
        raise ValueError(f'margin must be 0.5 to {MARGIN_MAX}')
    left, right = readings['cornering_left'], readings['cornering_right']
    speed = max(1.0, readings['ground_over_command'].value) ** 2
    out = []

    def add(config, node, key, value, why):
        out.append(Setting(config, node, key, round(float(value), 3), why))

    def share(low, extra=1.0):
        return min(CORNERING_MOST, margin * low / (speed * max(1.0, extra)))

    turn = {side: circles[side]['k_ref'] * circles[side]['radius'] for side in ('left', 'right')}
    single = min(share(left.low, turn['left']), share(right.low, turn['right']))
    weak = 'left' if share(left.low, turn['left']) <= share(right.low, turn['right']) else 'right'
    low = readings[f'cornering_{weak}'].low
    corner = f'{margin:.0%} of {low:.2f} m/s^2, the least the limit turning {weak} (the weaker side) could be'
    add('gap_follow.yaml', 'gap_follow_node', 'max_lateral_accel', single, corner)
    if today['gap_follow.yaml']['adaptive_grip_ceiling'] > single:
        add('gap_follow.yaml', 'gap_follow_node', 'adaptive_grip_ceiling', single,
            'adaptive grip may not climb past what was measured here')
    add('pure_pursuit.yaml', 'pure_pursuit_node', 'max_lateral_accel', single, corner)
    for side, key in (('left', 'profile_max_lateral_accel'), ('right', 'profile_max_lateral_accel_right')):
        reading = readings[f'cornering_{side}']
        add('auto_map_race.yaml', 'auto_map_race_node', key, share(reading.low),
            f'{margin:.0%} of {reading.low:.2f} m/s^2, the least the limit turning {side} could be')

    stop, delay = readings['braking'], readings['braking_delay']
    brake = margin * stop.low
    why_brake = (f"{margin:.0%} of {stop.low:.2f} m/s^2, the least the hardest stop could have been (held back by the "
                 f"{readings['braking_limited_by']})")
    for config, node, key in (('pure_pursuit.yaml', 'pure_pursuit_node', 'arc_braking_decel'),
                              ('auto_map_race.yaml', 'auto_map_race_node', 'profile_max_brake')):
        if brake < today[config][key]:
            add(config, node, key, brake, why_brake)
    # (delay setting, its braking setting if that one must stay, seconds on top)
    for config, node, key, kept, extra in (
            ('gap_follow.yaml', 'gap_follow_node', 'braking_latency_sec', 'max_braking_decel', 0.0),
            ('pure_pursuit.yaml', 'pure_pursuit_node', 'arc_braking_response_sec', None, 0.0),
            ('pure_pursuit.yaml', 'pure_pursuit_node', 'following_response_sec', 'following_brake', SENSING_ALLOWANCE),
            ('auto_map_race.yaml', 'auto_map_race_node', 'profile_speed_delay', None, 0.0)):
        why = f'braking took {delay.value:.2f} s to answer here'
        if extra:
            why += f', plus {extra:.2f} s to notice the car ahead'
        late = 0.0
        if kept is not None:
            late = lateness(brake, today[config][kept])
            if late > 0.0:
                why += (f', plus {late:.2f} s because {kept} ({today[config][kept]}) stays: the brakes give {why_brake}')
        if delay.value + extra + late > today[config][key] + 0.01:
            add(config, node, key, delay.value + extra + late, why)
    lag = readings['steering_delay']
    if not lag.low <= today['pure_pursuit.yaml']['delay_lqr.actuation_delay'] <= lag.high:
        add('pure_pursuit.yaml', 'pure_pursuit_node', 'delay_lqr.actuation_delay', lag.value,
            f'the steering answered {1000 * lag.value:.0f} ms after the command, {lag.note}')
    return out


# --- the end of a session ----------------------------------------------------------------------

FULL_SESSION = {'steer', 'left', 'right', 'stops'}


def finish(tester, car_id, venue_name, *, measured_at=None, report='', margin=MARGIN):
    """(draft path or None, [lines for the operator]). A draft is written only for a session that finished every test
    cleanly and whose settings pass every check a launch would make. Anything else writes nothing for the drivers."""
    from racerbot_car import layers, venue
    if not tester.ok:
        return None, [f'NO RESULT: {tester.why or "the session did not finish"}.',
                      'Nothing was written for the drivers: they race on what they had.']
    missing = FULL_SESSION - set(tester.tests.tests)
    if missing:
        return None, [f'Finished, but only part of the tests ran (left out: {", ".join(sorted(missing))}), so no '
                      'settings were written.']
    assumed = layers.effective_config('pure_pursuit.yaml', 'pure_pursuit_node', car_id)
    readings = summarise(tester.measurements, servo_gain=float(assumed['delay_lqr.servo_gain']),
                         servo_rate=float(assumed['delay_lqr.servo_rate']))
    today = venue.current(car_id)
    circles = {side: tester.measurements[f'circle_{side}'] for side in ('left', 'right')}
    rows = settings(readings, circles, {venue.CONFIG_OF[node]: values for node, values in today.items()}, margin=margin)
    lines = [f'{name.replace("_", " ")}: {r.value:.2f} {r.unit} ({r.low:.2f} to {r.high:.2f})'
             for name, r in readings.items() if isinstance(r, Reading)]
    try:
        draft = venue.write_draft(
            car_id, venue_name, [(s.node, s.key, s.value, s.why) for s in rows],
            {name: (r.value, r.low, r.high, r.unit) for name, r in readings.items() if isinstance(r, Reading)},
            measured_at=measured_at, report=report, today=today)
    except venue.VenueError as exc:
        return None, [*lines, f'NO RESULT: {exc}.', 'Nothing was written for the drivers: they race on what they had.']
    return draft, [*lines, f'Draft settings: {draft}', "Look at it with 'ros2 run racerbot_car venue show'. No driver uses "
                                                       "it until you run 'ros2 run racerbot_car venue approve'."]
