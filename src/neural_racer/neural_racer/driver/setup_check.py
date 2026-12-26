"""What a launch may do with what it was given: how fast, on whose practice, and the lines that say so. No ROS."""
from dataclasses import dataclass
import math
from pathlib import Path

from racerbot_car import race_save

from neural_racer.driver import floor as floors, inputs, session

UNPROVEN = 1.0                                  # m/s, a race without practice on this course
UNMEASURED = 2.0                                # m/s, the most practice may reach on a floor nobody measured


@dataclass(frozen=True)
class Plan:
    max_speed: float
    table: object = None                        # practice.Table, or None for the planned line alone
    floor: str = ''                             # digest of the venue file
    proven: float = 0.0                         # m/s, the fastest step with clean laps
    laps: int = 0


def plan(car: str, run_dir, asked: float, practice: bool, model: str, today: floors.Floor) -> Plan:
    """asked: m/s; 0 means as fast as practice proved. ValueError says why the car may not go."""
    if not 0.0 <= asked <= session.STEPS[-1]:
        raise ValueError(f'max_speed {asked} is outside 0 to {session.STEPS[-1]} m/s')
    digest = race_save.floor_digest(car)
    fastest = math.floor(10 * today.guard().fastest()) / 10
    if (asked or 3.0) > fastest:                                         # said now, not when practice gets there
        raise ValueError(f'on this floor it can only stop in time from {fastest} m/s. Pass max_speed:={fastest} or less')
    if practice:
        if run_dir is None:
            raise ValueError('practice needs a mapped course: run_dir:=<the folder map_course printed>')
        top = asked or 3.0
        if not today.measured and top > UNMEASURED:
            raise ValueError(f'nobody measured this floor, so practice stops at {UNMEASURED} m/s. Run the venue tuner first, or '
                             f'pass max_speed:={UNMEASURED}')
        return Plan(top, None, digest)
    d = None
    if run_dir is not None and (Path(run_dir) / session.FILE).is_file():
        d = session.read(run_dir)
        for what, have, want in (('car', d['car'], car), ('model', d['model'], model), ('floor', d['floor'], digest)):
            if have != want:
                raise ValueError(f'the practice on this course was with another {what} ({have or "none"}, now {want or "none"}). '
                                 'Practise again')
    proven = d['clean_speed'] if d else 0.0
    most = max(proven, UNPROVEN)
    if asked > most + 1e-9:
        raise ValueError(f'max_speed:={asked} is faster than clean practice laps have shown here ({most} m/s). Practise first')
    return Plan(asked or most, d['table'] if d and proven > 0 else None, digest, proven, len(d['laps']) if d else 0)


def summary(car, card, p: Plan, today: floors.Floor, run_dir, practice, time_trial, shadow) -> list[str]:
    """What the driver is about to do, before anyone holds LB."""
    grip = (f'cornering {min(today.left, today.right):.2f} m/s^2, braking {today.brake:.2f} m/s^2, measured' if today.measured
            else 'NOT measured: driving on cautious numbers')
    names = [g for g in inputs.GROUPS if g in card.get('trained', inputs.GROUPS)]
    return ['-' * 60,
            f"Neural Racer on car {car}: {'RIDING ALONG, it does not drive' if shadow else 'IT DRIVES while LB is held'}",
            f"  mode      {'practice' if practice else 'race'}, {'time trial: nothing else is on the track' if time_trial else 'other cars may be there'}",
            f"  course    {run_dir if run_dir else 'no map: LiDAR only'}",
            f"  top speed {p.max_speed:.1f} m/s" + (f', proven in {p.laps} practice laps' if p.table is not None else
                                                    ', starting at 1.0' if practice else ', no practice on this course'),
            f"  floor     {grip}",
            f"  model     {card['id']}, trained on: {', '.join(names)}",
            '-' * 60]
