# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

ROS2 Jazzy workspace for SFU Racerbot's two roboracer/F1TENTH cars, `rb1` (car 1) and `rb2` (car 2), both Jetson Orin Nano Super, JetPack 7.2, Ubuntu 24.04.

This is a physical robot that can hurt itself, people, or property if driving code is wrong. Treat any change to a node that can publish `/drive` with matching care (see "Safety model" below).

`docs/` is the primary source of truth and is thorough. Read the relevant doc before making non-trivial changes rather than inferring behavior from code alone. Start with `docs/architecture.md` (node/topic graph, safety model) before writing or touching any driving code. Full index in [README.md](README.md).

### Two cars, one workspace

- `racerbot_car.identity.current_car_id()` matches the Jetson serial from `/proc/device-tree/serial-number` against `src/racerbot_car/cars/machines.yaml`. Set `RACERBOT_CAR=rb1` or `RACERBOT_CAR=rb2` on a dev box or in the simulator; on a known car it must agree with the serial or resolution refuses.
- Car 1 has a USB-serial Hokuyo UST-30LX at `/dev/sensors/hokuyo` and a UVC webcam at `/dev/video0`. Car 2 has an Ethernet Hokuyo UST-10LX at `192.168.0.10:10940` and a RealSense D435i.
- Each car's profile is `src/racerbot_car/cars/<id>/car.yaml`, beside `calibration/`, optional `tuning/`, and `imu/`. `racerbot_car.layers` loads shared config, then that car's calibration overlay, then its tuning overlay. In paths below, `<id>` means `rb1` or `rb2`, and `calibration/`, `tuning/` and `imu/` are relative to that car's profile directory.
- Physical values are per car; algorithm tuning is shared (decision 13 in `docs/superpowers/plans/2026-10-31-unified-car-workspace.md`). Neither car has a tuning overlay directory yet. Create one only for a physically motivated override, explained with a `# why:` comment.
- The hardware guard `src/racerbot_launch/test/test_car_profiles.py` must pass after any change to a profile, a vendored file or a hardware-facing launch. If a change clobbers either car, fix the change, not the guard. Add a profile fact and a guard check for any new hardware difference.
- Timestamped data and `metadata/` paths are run outputs, not files in a fresh checkout. Submodule paths need the pinned submodule checkout.
- Details: `docs/car-profiles.md`, `docs/hardware-reference.md` and `src/racerbot_car/README.md`.

## Build, test, run

```bash
source /opt/ros/jazzy/setup.bash        # every new terminal, always first
cd ~/racerbot-ws
colcon build --symlink-install          # full build
colcon build --symlink-install --packages-select <pkg>   # fast, single-package build while iterating
source install/setup.bash               # every new terminal, always second
```
- On the Jetson's 8GB RAM, add `--parallel-workers 1` to a full rebuild to avoid OOM.
- `--symlink-install` means edited `.py`/launch/config files take effect on next launch with no rebuild — only rebuild after touching `package.xml`, `setup.py`, C++ sources, or adding/removing files.
- `rm -rf build install log && colcon build` is safe if the build state is ever broken (these three dirs are gitignored, pure build artifacts).

### Running the tests: source ROS, and use the separate test network

**Always run ROS tests on their own ROS domain, never on the car's graph.** Sourced, these tests start real driving nodes that join whatever ROS graph they can see. Every driving-node test publishes on `/test_only/drive`, never the real `/drive` (`gap_follow`'s `test_no_test_here_builds_a_node_on_the_real_drive` enforces it). The remap must come after any `--params-file`, or the YAML's `drive_topic: /drive` wins. Even remapped, the tests still put latched topics (`/racing_line`, `/drive_intent`) on whatever graph they join.

Source ROS first. `gap_follow`, `pure_pursuit` and `usb_cam_stream` have test files that import `rclpy`; unsourced, those fail to collect, hiding every deadman, watchdog and node-behavior test in them.

```bash
source /opt/ros/jazzy/setup.bash && source install/setup.bash
export ROS_DOMAIN_ID=79 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST   # never the car's graph
python3 -m pytest src/<pkg>/test/ -v                              # one package
colcon test --packages-select <pkg> && colcon test-result --verbose
python3 -m pytest tools/f1tenth_sim/tests/ tools/racerbot_sim/tests/ tools/run_analysis/tests/ -q   # the tool suites
python3 -m pytest tools/imu_calibration/tests/ -q   # IMU calibration (racer_imu), run from tools/imu_calibration
```
`tools/dev/rostest.sh <paths> [pytest args]` does the sourcing and the domain for you, and also works from a git worktree.

- The three tool suites are not colcon packages, so `colcon test` never runs them; the tool-suites line does.
- Check that everything was collected: compare the collected count against `grep -c '^def test' src/<pkg>/test/*.py`. Don't use `--continue-on-collection-errors`; it turns a loud abort into a green run over part of the suite.
- One test picks its own domain: `race_diagnostics`' `test_the_bag_holds_the_run_from_soon_after_the_algorithm_appears` uses bringup's `SUBNET` discovery on an empty domain from 90 to 101 (`docs/run-diagnostics.md`). Every other test stays on domain 79 with `LOCALHOST`.
- The vendored suites have 18 known failures on every machine: upstream lint in `f1tenth_stack` (3), `particle_filter` (3), `key_teleop` (3), `mouse_teleop` (4) and `joy_teleop` (4), plus `joy_teleop`'s `test_parameter_failures.py::test_no_buttons_or_axes`. That last one expects upstream's refusal of a command with no buttons or axes; f1tenth's fork replaced the refusal with the `default` profile that publishes a neutral `/teleop` continuously, which the arbitration in `docs/architecture.md` relies on. Change neither side to make them pass.
- `tools/imu_calibration/tests/`: never widen the 0.1° bound or swap a car's `imu/car.yaml` to make a test pass.
- The incidents and measurements behind these rules are in `TEST_QUALITY_STANDARDS.md` §7.

Tests never see a car's Jetson serial or USB devices, so a suite gives the same result on a car as on a dev box. The workspace `conftest.py` points `racerbot_car.identity.SERIAL_PATH` and `racerbot_car.hardware.USB_DEVICES_ROOT` at missing paths for every test, and `tools/dev/test_support/hide_car_hardware/sitecustomize.py` does the same in subprocesses that keep the inherited `PYTHONPATH`. The root `pytest.ini` makes the workspace pytest's rootdir for every suite, `colcon test` included; without it a package with a `setup.py` is its own rootdir and never loads that `conftest.py`. To keep that working:
- A test that runs a subprocess prepends to `PYTHONPATH` rather than replacing it.
- No package-level `pytest.ini` or `[tool:pytest]` section: it silently drops the isolation for that package. `src/racerbot_car/test/test_no_package_pytest_config.py` refuses one; register markers from the package's `conftest.py` instead. The vendored `teleop_tools/pytest.ini` is the one exception.
- Any new host probe in `racerbot_car` gets a module-level path the fixture patches the same way.

Details: `docs/car-profiles.md#tests-on-a-car`.

`drive_intent`, `odom_calibration`, `race_diagnostics`, `racerbot_sim`, and (apart from one rclpy file) `web_dashboard` are pure Python and do run unsourced — that is the pattern to follow for any new package with non-trivial math or parsing: keep the logic importable without `rclpy` (`pure_pursuit/racing_math.py`, `web_dashboard/protocol.py`, all of `drive_intent`).

Drive the car (manual):
```bash
ros2 launch f1tenth_stack bringup_launch.py     # terminal 1: hardware + arbitration, never moves the car alone
ros2 launch f1tenth_stack teleop_launch.py       # terminal 2: control layer, hold LB, sticks = drive
```
Full command reference for every workflow (mapping, localization, autonomy, racing, shutdown) is in `docs/operations.md`.

## Architecture

Everything communicates over ROS2 topics only — no shared memory, no direct function calls between packages. The topic graph *is* the system; full diagram and topic table in `docs/architecture.md`.

Two-tier launch pattern, always:
1. `bringup_launch.py` (`f1tenth_stack`) — the shared foundation, started once: `joy_node`, VESC chain, LiDAR (`urg_node`), `ackermann_mux`, and `race_diagnostics`' `auto_record` (records every run of an algorithm; off with `record:=false`). Deliberately starts nothing that can move the car by itself.
2. Exactly one control layer on top, in a separate terminal: `teleop_launch.py` (manual), `gap_follow_launch.py` (reactive autonomy), `pure_pursuit_launch.py` (map-based race controller), or a new node. Each publishes `AckermannDriveStamped` to either `/teleop` or `/drive`; `ackermann_mux` arbitrates.

Arbitration: `/teleop` (priority 100) always beats `/drive` (priority 10) while `/teleop` hasn't timed out. `joy_teleop`'s default profile publishes continuously even when LB isn't held, so `/teleop` never times out while `teleop_launch.py` is running, and autonomy's `/drive` commands never reach the VESC if `teleop_launch.py` is also up. Running autonomy means not launching `teleop_launch.py` at all, not starting and then stopping it.

**Packages** (`src/`). One line each; launch arguments, topics, write paths and boot services for each are in [docs/architecture.md, "Package details"](docs/architecture.md#package-details).

| Package | Kind | Role |
|---|---|---|
| `f1tenth_system` (+ `ackermann_mux`, `teleop_tools`, `vesc`) | vendored, plain tracked files (not a submodule, see `docs/git-setup.md`) | VESC driver, `urg_node`, joystick teleop, command muxing; owns driver launch files + shared YAML config; per-car calibration is layered from `racerbot_car` |
| `racerbot_car` | local, pure Python | car identity, hardware profiles, shared/calibration/tuning layering and guards; per-car data paths |
| `transport_drivers` | git submodule (`humble`) | serial transport dep for `vesc` |
| `particle_filter` (+ `range_libc`) | git submodules (`humble-devel`) | Monte Carlo localization against a saved map |
| `gap_follow` | local | reactive autonomy, follow-the-gap on `/scan` → `/drive`, no map — the reference template for new driving nodes. Opponent awareness (since 2026-10-28) and launch boost (since 2026-10-30) are on by default and off in the mapping launches; launch boost is simulator-validated only |
| `pure_pursuit` | local | map-based race controller: recorded+paced racing line, pure pursuit control, reactive safety net, opponent overtaking — see `docs/racing-autonomy.md` |
| `drive_intent` | local | shared schema + trajectory prediction for `/drive_intent`; pure Python, no `rclpy`, plus a single-header C++ port for `racerbot_a`/`racerbot_b` — see `docs/drive-intent.md` |
| `racerbot_sim` | local | F1TENTH Gym behind the car's own topics, so the real stack runs unchanged above it; `sim_race_launch.py` runs two cars. Has a hard interlock against running beside real drivers — see `docs/ros-simulator.md` |
| `web_dashboard` (+ `usb_cam_stream`) | git submodule `src/web_dashboards` → [sfu-racerbot/web-dashboards](https://github.com/sfu-racerbot/web-dashboards) (`main`) | car-side server of the browser dashboard; runs at boot on both cars; publishes to no ROS topic. Start with `ros2 launch racerbot_launch dashboard_launch.py` — see `docs/web-dashboard.md` |
| `race_diagnostics` | local | read-only run recorder (`auto_record`, started by every bringup, records manual driving too) + post-run analyzer; runs go under `data/<id>/` — see `docs/run-diagnostics.md` |
| `racerbot_doctor` | local | read-only hardware + bringup self-check, `ros2 run racerbot_doctor doctor`; never publishes |
| `racerbot_console` | local | the `racerbot` terminal menu for test sessions, watch only: subscribes, publishes nothing, and can't start anything that moves the car — see `docs/console.md` |
| `imu_bridge` | local | the only owner of `/imu/*`: calibrated IMU, `/imu/status` (which `neural_racer` requires), `/odom/fused`, `/steering/measured` and gyro odometry; never publishes drive topics — see `src/imu_bridge/README.md` |
| `racerbot_wiimote` (`racerbot_wiimote_driver`, `racerbot_wiimote_msgs`) | team git submodule `sfu-racerbot/ros2_wiimote_driver` `main` (pinned; fix it there, then bump the pointer) | Wiimote → `/wiimote/joy`, never `/joy`. `wiimote_teleop_launch.py` is a manual control layer: run it instead of `teleop_launch.py`, never beside it — see `docs/wiimote.md` |
| `racerbot_launch` | local | launch glue not owned by any single driver repo (SLAM, race-day localization+pure_pursuit combos, `ros2 run racerbot_launch map_course`). Daily commands: `docs/launchstart.md` |
| `car_explorer` | local | finds the car's limits by stepping `gap_follow`'s speed and cornering settings; `explorer_node` publishes no drive topic. Its `autotest_node` **does drive** (`/drive`, LB required): staged calibration manoeuvres. So does `venue_tuner_node`, up to the grip limit. Simulator-validated only — see `docs/explorer.md`, `docs/autotester.md` and `docs/venue-tuner.md` |
| `ramp_support` | local | ramp geometry shared by the simulators, the course map and the drivers, plus support code `ramp_node` (`/scan` + IMU + depth → `/scan/ramps`, `/ramp/state`; started by the drivers' `ramps:=true`, off by default, never publishes a drive topic). Only `ramp_node.py` imports `rclpy`; the rest runs unsourced — see `docs/ramps.md` |

`slam_toolbox` is apt-installed (`ros-jazzy-slam-toolbox`), not vendored.

## Safety model — read before writing or running any driving code

**Workspace policy, currently in force, do not relax unilaterally:** every node that can move the car requires the driver to be actively holding **LB** on the physical F710 controller (XInput mode), on top of `ackermann_mux` arbitration. This is enforced in code, independently, by every autonomy node — `gap_follow_node`, `pure_pursuit_node`, `auto_map_race_node` and `neural_racer_node` each subscribe to `/joy` directly and refuse to publish non-zero drive commands without a live LB hold (`enable_deadman: true` default in every shipped config). **Never set `enable_deadman: false`** — that's a unilateral policy change, not a tuning knob. Full reasoning: `docs/architecture.md#workspace-policy-the-lb-deadman-button-is-mandatory-for-every-node-that-can-move-the-car`.

**Any new node that publishes to `/drive`, `/ackermann_cmd`, or `/commands/motor|servo/*` must implement the same LB deadman check** — copy-paste pattern from `gap_follow_node.py`'s `joy_callback`/`_deadman_engaged`, documented in full in `docs/writing-your-own-node.md`. Decide which category new code falls into (driving vs. support/tooling) using `docs/adding-your-own-code.md` — when in doubt, treat it as driving code.

Diagnostics published from a driving node (currently only `/drive_intent`) must never be able to cost the car anything: publish strictly after the drive command for the tick, wrap the whole thing in one try/except that disables the diagnostic rather than the node, and read only what the control path already computed. Full contract and tests: `docs/drive-intent.md#safety-contract-for-publishers-read-this-first`.

Test order for any new driving node, without skipping a step: static topic check (no driver stack running) → wheels off the ground (full stack + LB held) → floor, low speed, open space. See `docs/writing-your-own-node.md#testing-before-its-on-wheels`.

One day's venue settings are the last layer, and only once approved. `racerbot_car/venue.py`: the venue tuner writes drafts to `data/<id>/venue/drafts/`; `ros2 run racerbot_car venue approve` makes `active.yaml`, which `layers.layered()` adds for `gap_follow`, `pure_pursuit` and `auto_map_race` only. No file: every launch is as before. Bad file (other car, unapproved, edited, over 18 h old, outside `BOUNDS`): the launch refuses and names `venue off`. Braking promises may only go down and delays only up. `effective_config()` leaves it out unless `venue=True`, so simulators never see it. Never commit one (`data/*/venue/` is ignored). `race_launch.py` refuses a saved line planned for more grip than today's.

A car's tuning overlay can never relax safety. `racerbot_car.guards.check_tuning_overlay` refuses `enable_deadman`/`enable_ttc`/`enable_swept_clearance` other than true, any `deadman_button`, a ceiling key above its shared value, a floor key below it, and any key without a non-empty `# why:` comment immediately above it. The ceiling/floor key sets are in `src/racerbot_car/racerbot_car/guards.py` (every `*_timeout_sec` is also a ceiling); calibration keys and keys absent from the shared node block are refused too. `racerbot_car.layers.layered()` makes launch refuse such an overlay.

## Test Quality

Source of truth: [TEST_QUALITY_STANDARDS.md](TEST_QUALITY_STANDARDS.md) — the reasoning, worked examples from this tree, and copy-paste sweeps live there. This section is the short version. It applies to all test-writing in this repo — new packages, edits to existing suites, and work by anyone, human or agent — not only to the audit that produced it.

The rule behind all of it: a test that cannot fail is worse than no test. It costs review time, occupies the name of coverage it isn't providing, and turns "the suite is green" from evidence into noise. On a car that can hurt someone, that is a safety problem, not a tidiness one.

### Hard rule 1 — prove every new test can fail, before calling it done

Before marking any new or changed test complete, break the code it covers and watch the test fail.

1. Stub the unit under test — `pass`, `return <the exact constant the test expects>`, or `raise NotImplementedError`.
2. Run only that test.
3. It must fail. If it still passes, the test is hollow — it is detecting nothing. Rewrite it.
4. Revert the break, re-run, confirm green. Never commit a stub.

`return <the expected constant>` is the case people skip and the one that catches a test that has memorised an answer instead of checking a computation. For math, geometry, and control code, also require at least one of these to be caught: flipped comparison (`<`→`<=`), negated sign, a constant changed by 10%, two adjacent same-typed args swapped, an input returned unchanged, a clamp deleted. Line coverage is not evidence — a test can execute every line of `racing_math.py` and assert nothing about any of it. `tools/dev/mutation_check.py` and `tools/check_mutations.py` automate this.

### Hard rule 2 — never weaken a test to make a suite pass

A failing test is a finding, not an obstacle. The default response is to fix the code.

Do not widen a tolerance, weaken an equality to a bound or a bound to a type check, drop the edge case that failed, add `skip`/`xfail`, or delete the test — and never do any of these in the same change as an edit to the code it covers.

If a test genuinely looks wrong after a spec change, stop and flag it to whoever asked for the change, with your reasoning, instead of editing it silently. Say what the old test asserted, what the new behavior is, where that behavior is written down (a `docs/` section, datasheet, or message definition), and why the old behavior was wrong rather than merely inconvenient. "Flaky", "no longer relevant", "failing after the refactor", and "the new value is what the code does now" are not reasons.

### Anti-pattern checklist

| # | Reject a test that… |
|---|---|
| A1 | asserts on a mock's own `return_value`, or whose only assertion is `assert_called_*`. Mock only a real process boundary (socket, serial, clock, filesystem) — never our own ROS-free modules (`racing_math`, `protocol`, `netbind`, `drive_intent`); they were split out precisely so they can be called for real. |
| A2 | would still pass against a stub — asserts only a type or shape (`isinstance`, `len(out) == 2`), only that nothing raised, or only on a value the test itself passed straight through. |
| A3 | hardcodes today's output with no independent oracle. Every expected value must trace to a closed form recomputed in the test, an invariant, a cited spec (give the path), or a recorded measurement (name the run) — and the test must say which. An unexplained golden number is a change detector: label it `# change-detector (not an oracle)` and give the same unit a real-oracle test too. |
| A4 | covers only the happy path. Required edges: zero, negative, exactly at the boundary and one step past it, `NaN`/`inf`, empty and single-element input; parsers also need truncated, wrong-type, unknown-field, oversized, malformed-UTF-8; scan consumers also need all-`inf`, all-zero, `NaN` beams, wrong beam count, stale stamp. For driving code the specified edge behavior is nearly always "command zero / publish nothing", never "raises whatever it happens to raise". |
| A5 | asserts something trivially true, swallows exceptions (`except: pass`), uses `pytest.raises(Exception)` rather than a specific error with `match=`, uses a bare `pytest.approx` with no explicit tolerance and unit (`abs=1e-3  # 1 mm`), or hides its only assertion behind an `if`/loop filter that may match zero times and pass vacuously. |
| A6 | was loosened, skipped, or deleted because it was failing — see Hard rule 2. Every `skip`/`xfail` needs a reason naming an issue or doc section and a condition for removal; prefer `xfail(strict=True)`. |
| A7 | takes its verdict from the thing under test. Above all, gym's own collision flag is not a verdict (see "Known non-obvious facts" below). The pass/fail signal must be computed independently of the system producing the behavior. |
| A8 | tests only the permissive side of a safety check. "LB held → the car drives" is the half that fails safely; the refusal is the half that matters. |
| A9 | isn't run by the command people actually run. State which runner executes a new test, and check it is actually collected — never paper over a collection error with `--continue-on-collection-errors`. |

### Standing requirement — the LB deadman

Every node that can publish `/drive`, `/ackermann_cmd`, or `/commands/motor|servo/*` implements the deadman gate independently, so **each node needs its own four deny-path tests — another node's coverage does not transfer.** Assert the published **command**, not an internal flag:

| State | Required assertion |
|---|---|
| LB held | non-zero command published |
| LB released | zero command / no command |
| `/joy` never received | zero command / no command |
| `/joy` stale past timeout | zero command / no command |

**`enable_deadman:=false` is permitted in a node test only when the same node construction also passes `drive_topic:=/test_only/drive`** — without the remap, a test publishes live commands straight into `ackermann_mux` if the driver stack is up. Never in shipped config, and never in a test whose subject is the deadman.

## Package anatomy (local `ament_python` packages)

Local ROS packages such as `gap_follow`, `pure_pursuit` and `racerbot_launch` follow this shape; pure-Python support packages such as `racerbot_car` need no ROS node or launch file. See `docs/concepts.md#anatomy-of-a-package` for the full breakdown:
```
src/<pkg>/
├── package.xml            # deps: rclpy for Python ROS nodes; message packages as needed
├── setup.py / setup.cfg   # ament_python build, registers console_script entry points
├── resource/<pkg>         # empty marker file, required by ament_python
├── <pkg>/                 # importable module; ROS-dependent node + any framework-agnostic logic split out
├── launch/<pkg>_launch.py
├── config/<pkg>.yaml      # tune behavior here, not in code — every knob is a declared ROS parameter
└── test/                  # ROS-free logic tests and isolated-domain ROS node tests (see above)
```
New packages go under `src/`, one per feature — don't add files into an existing package unless genuinely extending its purpose.

## Known non-obvious facts worth knowing before you touch things

- `f1tenth_system` is vendored, not a submodule, to carry local fixes and bringup additions: `joy_teleop.yaml`'s `human_control` steering axis (`axis: 3`, not upstream's `axis: 2`, the F710's right stick, not its left trigger); splitting `joy_teleop` out of `bringup_launch.py` into its own `teleop_launch.py`; the odometry sign correction; geometry; and car 1's USB LiDAR selection. Per-car values now live in `src/racerbot_car/cars/<id>/calibration/`: `vesc_to_odom_node`'s negative `speed_to_erpm_gain` (`-4040.0` on car 1, `-4447.983786` on car 2; the sign is the fix, the magnitude is calibration), the servo map, steering limits and sensor address. `vesc_to_odom.cpp` must stay upstream, since car 1's old in-code sign fix plus this one would cancel. The shared geometry remains `wheelbase: 0.36` in the shared `vesc.yaml`, and `0.26 0.0 0.11` on the `base_link`->`laser` static transform in all three bringups. Addition 6 includes `race_diagnostics`' `auto_record_launch.py` behind a `record` argument; Addition 7 resolves identity and loads the car's calibration/tuning overlays through `racerbot_car.layers` in bringup and teleop. An upstream sync that loses that wiring silently loses per-car calibration. See `docs/git-setup.md` before touching this package.
- Both cars use the geometry tape-measured on car 2 on 2026-08-24, not the Traxxas spec; car 1 assumes the same values and has not been measured. Wheelbase 0.36 m (not 0.324), 0.30 m outer tire to outer tire (not the 0.281 body figure), LiDAR 0.10 m behind the front axle = 0.26 m ahead of the rear-axle `base_link` (not 0.33). `car_width: 0.31` is that 0.30 plus 5 mm a side of deliberate padding; `car_length: 0.58` pads an unmeasured overall length. Minimum turning radius is 1.05 m at car 1's controllers' 0.33 rad, about 0.81 m at car 2's 0.42 rad, and 1.16 m at both cars' planner's 0.30 rad. Racing lines recorded under the old 0.33 m LiDAR offset are about 0.07 m out. Every file each number has to stay in step with is listed in `docs/hardware-reference.md#physical-dimensions-used-in-config` — change a row together or two parts of the stack model different cars. The history of these numbers is in that doc.
- Servo position `0.366` is neutral/center on car 1, not a bug (`servo_position = -0.83 * steering_angle + 0.366`); car 2's is `0.5904` (`servo_position = -0.78 * steering_angle + 0.5904`). Each car's map is in `src/racerbot_car/cars/<id>/calibration/vesc.yaml`; see `docs/hardware-reference.md`. Full stick is 0.38 rad on car 1, 0.436 rad on car 2 (`calibration/joy_teleop.yaml`); autonomy is capped at 0.33 rad on car 1, 0.42 rad on car 2 (calibration/gap_follow.yaml, calibration/pure_pursuit.yaml; car 2's calibration/neural_racer.yaml stays at 0.349), and the race planner at 0.30 rad on both (`src/pure_pursuit/config/auto_map_race.yaml`). `src/racerbot_launch/test/test_steering_limits_fit_servo.py` checks the limits against each car's effective `vesc.yaml`.
- None of the upstream f1tenth/roboracer repos have a `jazzy` branch yet; everything here is `humble`/`humble-devel` source built against Jazzy.
- Two simulators, deliberately: `tools/f1tenth_sim/run_validation.py` calls the controller *math* with no ROS at all (`docs/simulator.md`), while `racerbot_sim` puts the same F1TENTH Gym physics behind the real ROS topics so whole launch files can be validated (`docs/ros-simulator.md`). Wiring bugs are invisible to the first and are most of what has actually broken. The official ROS bridge `f1tenth_gym_ros` is still not installed.
- The web dashboard lives in a submodule and speaks a contract with this workspace. `src/web_dashboards` (sfu-racerbot/web-dashboards) is pinned to a commit; take a newer one per `docs/web-dashboard.md#updating-the-submodule`. Two agreements cross the repo boundary and are tested on both sides: the `live_tunable_spec` format and YAML save (`gap_follow`/`pure_pursuit` `test_*_live_tuning.py` against the submodule's `tuning.py`), and each car's `src/racerbot_launch/config/web_dashboard_<id>.yaml` (`src/racerbot_launch/test/`, against the node's declared parameters and the bringup transforms). `drive_intent` stays here and is optional for the dashboard. The `foxglove-bridge` systemd unit runs from `src/web_dashboards/car/systemd/` (reinstall: `docs/web-dashboard.md`).
- **`racerbot_sim` must never run beside the real drivers**: `sim_joy_node` forges the LB deadman and `gym_bridge_node` publishes a second `/scan` and `/odom`. Both start blocked for a 3 s ROS discovery hold, then refuse while `vesc_driver_node`/`urg_node`/`joy` are on the graph, re-checked continuously. **Do not defeat that check.**
- Runs and maps are saved into the git repo, under `data/<id>/` (`data/README.md`). `data/<id>/racerbot_runs/<ts>/` (`record_run.py`, bringup's `auto_record`, `map_course` logs), `data/<id>/racerbot_auto/<ts>/` (what `auto_map_race_node` writes), `data/<id>/racerbot_sim/auto/<ts>/` (the simulator's); every default is pinned by `src/racerbot_launch/test/test_run_output_paths.py`. They are committed and pushed with `tools/save_runs.sh`, so no file in `data/` may exceed GitHub's 100 MB limit: bags are split at 50 MB (`src/race_diagnostics/race_diagnostics/recording.py`, `src/race_diagnostics/test/test_record_run_storage.py`). Older runs and maps may still be in `~/.ros/racerbot_{runs,auto,sim}/` or the old unpartitioned `data/` roots. The git-tracked upstream demo maps are in `src/particle_filter/maps/`, and the manual `map_saver_cli` workflow writes into whatever CWD you ran it from. The dashboard's delete panel (`map_roots` in each car's `src/racerbot_launch/config/web_dashboard_<id>.yaml`) lists only its own `data/<id>/racerbot_auto` and `data/<id>/racerbot_sim/auto`; roots inside a git tree are allowed (`web-dashboards` `f5b711d`, `mapstore.py`). Record deletion of a committed run with `git rm` as well. Never make the particle_filter maps deletable.
- Gym's own collision flag is not trusted by anything here. In the pinned F1TENTH Gym revision it fires on the padded envelope, not the real chassis, and its response zeroes the car's yaw (history: `tools/f1tenth_sim/README.md` #12, and `TEST_QUALITY_STANDARDS.md` §7). `FidelityPlant` disables that response in the `plant`/`car` profiles (`tools/f1tenth_sim/README.md` #12, `tests/test_gym_collision_response.py`); `SimBridge` also disables it with `ttc_threshold = -inf` (two-run test in `src/racerbot_sim/test/test_controlled_cars.py`). Neither simulator takes its verdict from the flag: `tools/f1tenth_sim/sim_fidelity/` checks the chassis against the map distance transform and does car-to-car overlap itself (`tools/f1tenth_sim/README.md`), and `racerbot_sim` samples the body against the occupancy grid. Do not reinstate a "no collision" claim that rests on gym's own flag.
