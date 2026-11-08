#!/usr/bin/env python3
"""Run scoped source mutations in fresh interpreters, never editing driving files.

Each child executes the real module with one source-level break, then runs only
the relevant pytest oracle. Exit 1 (assertion failure) kills a mutation; collection
errors and other exit codes are errors in this check, not successful evidence.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
TEST = 'src/pure_pursuit/test/test_preview_law.py'
INTEGRATION = 'src/pure_pursuit/test/test_tracking_law_integration.py'
CASES = {
    'stub': (TEST, 'raise NotImplementedError instead of steering'),
    'constant': (TEST + '::test_arc_feedforward', 'return constant zero steering'),
    'sign': (TEST + '::test_lateral_magnitude_and_schedule', 'negate feedback sign'),
    'preview': (TEST + '::test_delay_sample_point', 'remove speed times preview_time'),
    'feedback': (TEST + '::test_heading_and_feedback_prediction', 'remove feedback prediction'),
    'angle': (TEST + '::test_angle_clamp', 'delete angle clamp'),
    'slew': (TEST + '::test_slew_clamp', 'delete slew clamp'),
    'reject': (TEST + '::test_nonfinite_input', 'return zero without validating inputs'),
    'short': (TEST + '::test_short_path', 'return zero for short paths'),
    'degenerate': (TEST + '::test_degenerate_path', 'return zero for degenerate paths'),
    'params': (TEST + '::test_invalid_parameters', 'delete parameter validation'),
    'defaults': (TEST + '::test_yaml_and_node_defaults_match_dataclass', 'increase frequency default by 10%'),
    'node-default': (INTEGRATION + '::test_node_defaults_are_the_law_defaults[preview-PreviewParams]',
                     'constructor ignores parameters and uses frequency 99'),
    'node-override': (INTEGRATION + '::test_delay_and_smoothing_params_reach_the_law[preview-preview.preview_time-preview_time]',
                      'factory ignores dotted parameter overrides'),
    'node-live': (INTEGRATION + '::test_law_params_are_not_live_tunable[preview-preview.frequency]',
                  'parameter callback accepts every runtime change'),
}


def child(case):
    sys.path.insert(0, str(ROOT / 'src/pure_pursuit'))
    from pure_pursuit import tracking_laws as tl
    source = Path(tl.__file__).read_text()
    start = source.index('class PreviewLaw:')
    end = source.index('# Factory', start)
    body = source[start:end]
    if case == 'stub':
        body = body.replace('        _require_finite(inp.x,',
                            '        raise NotImplementedError\n        _require_finite(inp.x,', 1)
    elif case in ('constant', 'reject', 'short', 'degenerate'):
        body = body.replace('        _require_finite(inp.x,',
                            "        return SteeringResult(0.0, 0.0, 'broken')\n        _require_finite(inp.x,", 1)
    elif case == 'sign':
        body = body.replace('future - correction', 'future + correction')
    elif case == 'preview':
        body = body.replace('s + max(inp.speed, 0.0) * p.preview_time', 's')
    elif case == 'feedback':
        body = body.replace('max(inp.speed, 0.0) * p.feedback_delay', '0.0')
    elif case == 'angle':
        body = body.replace('steering = min(max(steering, -angle), angle)', 'steering = steering')
    elif case == 'slew':
        body = body.replace('steering = min(max(unclipped, inp.previous_steering - step),\n'
                            '                       inp.previous_steering + step)', 'steering = unclipped')
    elif case == 'params':
        a = body.index("        for key in ('preview_time'")
        b = body.index('        self.limits = limits', a)
        body = body[:a] + body[b:]
    elif case == 'node-default':
        body = body.replace('self.params = params', 'self.params = PreviewParams(frequency=99.0)')
    modified = source[:start] + body + source[end:]
    if case == 'defaults':
        modified = modified.replace('frequency: float = 3.0', 'frequency: float = 3.3')
    elif case == 'node-override':
        modified = modified.replace("float(params.get('preview.' + key, getattr(d, key)))", 'getattr(d, key)')
    if case != 'node-live':
        assert modified != source
        exec(compile(modified, tl.__file__, 'exec'), tl.__dict__)
    else:
        from pure_pursuit import pure_pursuit_node as node
        source = Path(node.__file__).read_text()
        marker = '    def _parameter_callback(self, parameters):'
        assert marker in source
        modified = source.replace(marker, marker + '\n        return SetParametersResult(successful=True)')
        exec(compile(modified, node.__file__, 'exec'), node.__dict__)
    import pytest
    return pytest.main([CASES[case][0], '-q', '--tb=short'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=CASES)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.case:
        return child(args.case)
    report = []
    for name, (test, description) in CASES.items():
        result = subprocess.run([sys.executable, __file__, '--case', name],
                                cwd=ROOT, text=True, capture_output=True)
        killed = result.returncode == 1 and 'failed' in result.stdout
        report.append(dict(test=test, break_description=description, killed=killed,
                           exit_code=result.returncode, output=result.stdout + result.stderr))
        print(f'{name}: {"KILLED" if killed else "ERROR/SURVIVED"}', flush=True)
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + '\n')
    return 0 if all(row['killed'] for row in report) else 1


if __name__ == '__main__':
    raise SystemExit(main())
