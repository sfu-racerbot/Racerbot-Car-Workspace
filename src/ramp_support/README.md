# ramp_support

What a ramp on the course is, in one place, for the simulators, the course map and the drivers. Pure Python, no ROS needed.

Start with [docs/ramps.md](../../docs/ramps.md). In code:

- `geometry.py`: `Ramp`, its height and slope, and the course map's `<map>_ramps.yaml`.
- `tilt.py`: the car's tilt from the IMU and the wheels.
- `depth_check.py`: is it a slope or a wall, from a depth picture.
- `zones.py`: marked ramps: where the car is on one, and its crest speed.
- `awareness.py`: the rules. A scan in, a cleaned scan and a speed limit out.

Tests: `python3 -m pytest src/ramp_support/test/`
