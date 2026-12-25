# ramp_support

What a ramp on the course is, in one place, for the simulators, the course map and the drivers. Pure Python, no ROS needed.

Start with [docs/ramps.md](../../docs/ramps.md). In code:

- `geometry.py`: `Ramp`, its height and slope, and the course map's `<map>_ramps.yaml`.

Tests: `python3 -m pytest src/ramp_support/test/`
