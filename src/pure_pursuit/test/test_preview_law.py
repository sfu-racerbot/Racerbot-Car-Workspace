"""Closed-form preview-law oracles; collected by the pure_pursuit pytest suite."""
import ast
from dataclasses import fields, replace
import math
from pathlib import Path
import sys

import numpy as np
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pure_pursuit import tracking_laws as tl
from test_tracking_laws import straight_context, circle_context


LIMITS = tl.VehicleLimits(0.36, 0.42, 100.0, 0.025)


def law(**params):
    return tl.make_law('preview', LIMITS, {'preview.' + k: v for k, v in params.items()})


def inp(**kwargs):
    return replace(tl.TrackingInput(1.0, 0.0, 0.0, 3.0, 5, 0.0), **kwargs)


@pytest.mark.parametrize('speed', [-1.0, 0.0, 1.5, 5.0])
def test_straight_zero(speed):
    # A straight at zero error has zero geometric curvature and feedback.
    assert law().steer(inp(speed=speed), straight_context()).steering == pytest.approx(
        0.0, abs=1e-12)  # rad


@pytest.mark.parametrize('radius,ccw', [(1.0, True), (2.0, True), (4.0, False)])
def test_arc_feedforward(radius, ccw):
    # Rear axle on a circle: delta=atan(L/R), either direction. At a vertex
    # the interpolated central chord is exactly tangent; 2e-5 rad allows
    # only polyline projection roundoff, not feedback-induced corner cutting.
    ctx = circle_context(radius=radius, spacing=0.002, ccw=ccw)
    x, y = ctx.xy[0]
    yaw = math.atan2(x, -y) if ccw else math.atan2(-x, y)
    curvature = (1 if ccw else -1) / radius
    expected = math.atan(LIMITS.wheelbase * curvature)
    result = law().steer(inp(x=x, y=y, yaw=yaw, nearest_idx=0,
                             previous_steering=expected), ctx)
    assert result.steering == pytest.approx(expected, abs=2e-5)  # rad


@pytest.mark.parametrize('offset,speed', [(-0.1, 3.0), (0.1, 3.0), (0.1, 5.0), (0.1, 0.0)])
def test_lateral_magnitude_and_schedule(offset, speed):
    # e_ddot + omega^2*e=0 at theta=0; delta=atan(-L*omega^2/v^2*e).
    p = tl.PreviewParams()
    expected = math.atan(-0.36 * (p.frequency / max(speed, p.speed_floor))**2 * offset)
    result = law().steer(inp(y=offset, speed=speed), straight_context())
    assert result.steering == pytest.approx(expected, abs=1e-12)  # rad


def test_heading_and_feedback_prediction():
    # Straight-line kinematic error propagation, independently expanded.
    theta, speed, delay, previous = 0.04, 3.0, 0.08, 0.02
    p = tl.PreviewParams()
    e = speed * delay * math.sin(theta)
    predicted_theta = theta + speed * delay * math.tan(previous) / 0.36
    expected = math.atan(-0.36 * ((p.frequency / speed)**2 * e
                         + 2 * p.damping * p.frequency / speed * predicted_theta))
    result = law(feedback_delay=delay).steer(
        inp(yaw=theta, previous_steering=previous), straight_context())
    assert result.steering == pytest.approx(expected, abs=1e-12)  # rad


def test_delay_sample_point():
    # Synthetic curvature field kappa(s)=0.1*s on a straight isolates the
    # sampling oracle: at x=0 the feedback is zero, kappa(v*t)=0.1*v*t.
    ctx = straight_context(n=101, length=10)
    ctx = replace(ctx, curvature=0.1 * ctx.xy[:, 0])
    for delay in (0.0, 0.075, 0.2):
        result = law(preview_time=delay).steer(inp(x=0, nearest_idx=0), ctx)
        assert result.steering == pytest.approx(
            math.atan(0.36 * 0.1 * 3 * delay), abs=1e-12)  # rad


@pytest.mark.parametrize('sign', [-1, 1])
def test_angle_clamp(sign):
    result = law().steer(inp(y=-sign * 10), straight_context())
    assert result.steering == pytest.approx(sign * 0.42, abs=1e-12)  # rad
    assert sign * result.unclipped > 0.42


@pytest.mark.parametrize('sign', [-1, 1])
def test_slew_clamp(sign):
    limits = replace(LIMITS, max_steering_rate=1.0)
    controller = tl.PreviewLaw(limits, tl.PreviewParams())
    result = controller.steer(inp(y=-sign * 0.3), straight_context())
    assert result.steering == pytest.approx(sign * 1.0 * 0.025, abs=1e-12)  # rad


@pytest.mark.parametrize('field', ['x', 'y', 'yaw', 'speed', 'previous_steering'])
@pytest.mark.parametrize('value', [math.nan, math.inf, -math.inf])
def test_nonfinite_input(field, value):
    with pytest.raises(tl.TrackingLawError, match='non-finite'):
        law().steer(inp(**{field: value}), straight_context())


@pytest.mark.parametrize('n', [0, 1, 2])
def test_short_path(n):
    ctx = straight_context()
    ctx = replace(ctx, xy=ctx.xy[:n])
    with pytest.raises(tl.TrackingLawError, match='at least three'):
        law().steer(inp(), ctx)


def test_degenerate_path():
    ctx = straight_context(n=5)
    ctx = replace(ctx, xy=np.zeros((5, 2)), seg_len=np.zeros(5))
    with pytest.raises(tl.TrackingLawError, match='degenerate'):
        law().steer(inp(nearest_idx=2), ctx)


@pytest.mark.parametrize('field', ['preview_time', 'feedback_delay', 'frequency', 'damping', 'speed_floor'])
@pytest.mark.parametrize('value', [-0.01, math.nan, math.inf])
def test_invalid_parameters(field, value):
    with pytest.raises(ValueError, match='preview.' + field):
        law(**{field: value})


def test_yaml_and_node_defaults_match_dataclass():
    # Configuration contract: each default must be declared, loaded by the
    # factory, listed in the node's parameter registry, and mirrored in YAML.
    root = Path(__file__).resolve().parents[1]
    cfg = yaml.safe_load((root / 'config/pure_pursuit.yaml').read_text())
    cfg = cfg['pure_pursuit_node']['ros__parameters']
    tree = ast.parse((root / 'pure_pursuit/pure_pursuit_node.py').read_text())
    declarations = {node.args[0].value: ast.literal_eval(node.args[1])
                    for node in ast.walk(tree) if isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr == 'declare_parameter'
                    and len(node.args) >= 2 and isinstance(node.args[0], ast.Constant)
                    and isinstance(node.args[1], ast.Constant)}
    registry = next(ast.literal_eval(node.value) for node in ast.walk(tree)
                    if isinstance(node, ast.Assign)
                    and any(isinstance(t, ast.Name) and t.id == '_LAW_PARAM_NAMES' for t in node.targets))
    defaults = tl.PreviewParams()
    for field in fields(defaults):
        key = 'preview.' + field.name
        assert cfg[key] == getattr(defaults, field.name)
        assert declarations[key] == cfg[key]
        assert key in registry['preview']
        assert getattr(law(**{field.name: 0.237}).params, field.name) == 0.237
