#!/usr/bin/env python3
"""Reproduce the November 6 steering comparison; runs sequentially."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path[:0] = [str(Path(__file__).resolve().parents[1]),
                str(Path(__file__).resolve().parents[2] / 'src/pure_pursuit')]
import pure_course as course
from pure_pursuit import racing_math


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lines', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--law', default='pure_pursuit')
    parser.add_argument('--set', action='append', default=[])
    parser.add_argument('--seeds', nargs='+', type=int, default=[12345, 12346, 12347])
    args = parser.parse_args()
    params = dict((key, float(value)) for key, value in
                  (item.split('=', 1) for item in args.set))
    report = dict(law=args.law, params=params, runs=[])
    for label in ('a', 'b'):
        line = args.lines / f'line_06{label}_v29_mintime.csv'
        xy, speeds = racing_math.load_profiled_csv(line)
        plan = course.rv.PathPlan(xy=xy, speed=speeds,
                                 seg_len=racing_math.compute_segment_lengths(xy, closed=True))
        for seed in args.seeds:
            result = course.rv.run_pure_solo(
                course.eval_gap.track_path(f'car2_course_2026_11_06{label}_scans'),
                seed, 70, calibration=course.with_floor('sfu_course_2026_11_06'),
                plan=plan, law_name=args.law, law_params=params or None,
                max_speed=5.0, max_lateral_accel=2.9, safety='map',
                laps=4, steering_limit=0.42)
            report['runs'].append(dict(course=f'06{label}', seed=seed,
                                      line_sha256=hashlib.sha256(line.read_bytes()).hexdigest(),
                                      result=result))
            args.output.write_text(json.dumps(report, indent=2) + '\n')
            print(json.dumps(report['runs'][-1]), flush=True)


if __name__ == '__main__':
    main()
