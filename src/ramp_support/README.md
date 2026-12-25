# ramp_support

What a ramp is, and how the drivers handle one. Only `ramp_node.py` needs ROS.

Start with [docs/ramps.md](../../docs/ramps.md). In code:

- `geometry.py`: `Ramp`, its height and slope, and the course map's `<map>_ramps.yaml`.
- `tilt.py`: the car's tilt from the IMU and the wheels.
- `depth_check.py`: is it a slope or a wall, from a depth picture.
- `zones.py`: marked ramps: where the car is on one, and its crest speed.
- `awareness.py`: the rules. A scan in, a cleaned scan and a speed limit out.
- `core.py`, `ramp_node.py`: the ROS node, and `RampLimit` for a driver.

Tests: `python3 -m pytest src/ramp_support/test/`
