# Changelog

> **Who this is for:** members checking what changed between runs or releases.
> **Read first:** [Concepts](docs/concepts.md) for the ROS 2 workspace and configuration files.
> **You'll be able to:** find behaviour changes, new parameters and their validation evidence.
> **Time:** a few minutes for the latest entry; older entries are reference material.

Notable changes to the workspace's own packages, newest first. Format:
one dated section per work session, grouped by package, with behavior
changes and new/removed parameters called out explicitly. Upstream
submodule bumps don't go here (see `docs/git-setup.md`) — this file is
for changes the team made.

## 2026-12-26 (latest): Neural Racer can drive by itself, once it is trained

A second network in `neural_racer`: it steers and sets the speed itself, on the map racer's map and line, with other cars and ramps. **Not trained yet, never run on a car or under ROS.** The full training waits for a person's name in `tools/neural_racer/driver_training.yaml`. Guide: [docs/neural-racer-driver.md](docs/neural-racer-driver.md).

- **New node `neural_driver_node`** in `neural_racer`. LB and an emergency brake check every command. `neural_racer_node` is unchanged.
- **New launch file `racerbot_launch neural_race_launch.py`:** practice (`practice:=true`), race on a save (`track:=`), `time_trial:=`, `shadow:=`, `corner_points:=`, `camera:=`. It stops on an option it does not know.
- **New commands:** `ros2 run neural_racer driver_benchmark` (time and memory on a Jetson), `ros2 run neural_racer approve_driver`, `ros2 run racerbot_car race_save` (`save`, `list`, `show`, `use`).
- **New training,** `tools/neural_racer/neural_racer_train/driver/`, and its cluster steps, `slurm/fir_driver.sh`.
- **No existing driver, launch file or car setting changes.**

## 2026-12-26: every open pull request merged

28 pull requests went into `main` together, so both cars can run the same code. **Nothing below marked "default" has driven on a real floor yet.** Test it the usual way: wheels up, then the floor at 3 m/s or less, then up in 0.5 m/s steps.

### Drives differently by default

- **`gap_follow`, both cars:** holds up to 1.0 m/s beside a wall that is not in its way (`near_wall_speed`, #139), stops following a post or wall as if it were a stopped car (`opponent_follow_hold_min_travel`, #141), and keeps the way out ahead in a hard turn (`gap_keep_ahead_deg`, #147). Set any of the three to 0 for the old behaviour.
- **`pure_pursuit`, both cars:** the wall escape keeps creeping once the car is a few cm off the wall (#131). Racing lines built from now on stay inside the solver's bound (#115).
- **Car 2's new racing lines** are planned at 2.8 m/s² of cornering, down from 3.2 (#47). Lines already saved don't change.
- **`time_trial:=true`** aims inside wide openings (#95) and works on the map racer too, with nothing that assumes another car (#143).

### Off unless you ask for it

- Ramps (`ramps:=true`, #145, #148, #149), backing out of a nose-in stop (`enable_reverse_escape`, #146), and today's venue settings (only after `ros2 run racerbot_car venue approve`, #142).
- New nodes that drive only when launched, with LB held: `autotest_node` (#137) and `venue_tuner_node` (#142). `explorer_node` (#124) only changes `gap_follow`'s settings.
- Neural Racer model `a0eef2af0a3757b6` is in the repo for shadow mode only (#91).

### Not driving

- Manual driving is recorded too (#113). Neural Racer sends its last stop before ROS shuts down (#116).
- Car 2's BNO085 mount and accelerometer calibration, measured 2026-12-21 (#132). Its IMU features stay off, and the impact threshold is still car 1's 33.7 m/s² (`docs/sim-calibration.md` proposes 19.7).
- `src/web_dashboards` moves to `c42c794`: Lichtblick is view only (below), and the dashboard node uses less CPU (web-dashboards #10).
- `src/particle_filter` moves to `672ea43` (#127). The RealSense driver's submodule follows `r/4.58.4` (#144); car 2 needs the repair in `docs/realsense-camera.md`.
- The `racerbot` terminal menu, watch only (#125).
- **Simulators:** the exact LiDAR (#128) now also reads the walls on a course with ramps, where gym's own caster read them half a cell long.

## 2026-12-25: Lichtblick is view only

Lichtblick could change any setting on any node and call any service on a running car, `/slam_toolbox/reset` included. It could not drive one: publishing has been off since 2026-09-27. Now it can only watch. Tune from the web dashboard.

**Needs doing on each car**: [Making a car view only](docs/web-dashboard.md#making-a-car-view-only). Not yet run on a car.

### web_dashboard (submodule)

- `src/web_dashboards` moves to `c05c4ca`: `parameters`, `parametersSubscribe` and `services` leave the bridge's `capabilities`. All three have to go, because the bridge gives `parametersSubscribe` the same permission as `parameters`. Nothing else changes from `836a004`.
- Checked with foxglove-sdk 0.25.1 and 0.28.0, the versions inside car 1's bridge (3.4.1) and car 2's (3.6.0): with those permissions a client's setting change and service call arrived; without them both were refused.
- Cost: Lichtblick can't show a node's settings either. Use `ros2 param get` on the car.

## 2026-12-24: simulated car 2 steers when the real one does

Simulator only; no car config or driving code changed. Replayed against 43 recorded drives kept out of the fit, car 2's position error after 4 s fell 17 to 41% and its yaw rate error 26 to 36%. How, and what is still uncertain: [docs/sim-calibration.md](docs/sim-calibration.md#steering-that-answers-sooner-car-2-2026-12-24).

- **Car 2's default plant:** steering delay 3 ticks → 1, servo gain 15 → 25.9 /s, rate 3.2 → 2.45 rad/s, a 0.008 rad trim, yaw inertia 0.0498 → 0.119 kg m², friction 0.55 → 0.477, stiffer tyres. Simulator results on car 2's default from before this are not comparable; `--floor before_replay_2026_12_rb2` brings the old plant back. The measured floor profiles and car 1 give the same results as before.
- **New floor profile `sliding_2026_12_rb2`:** car 2 on tyres that can let go. The grip scale now works with such tyres.
- **New tools:** `fit_replay.py` (fit, choose, judge) and `replay_fast.py` (compiled replays).
- **Plausible ranges** for every fitted number, car and floor kept apart: `PLAUSIBLE_CAR`, `PLAUSIBLE_FLOOR` in `sim_fidelity/calibration.py`.
- **Neural Racer's training simulator** follows the car's steering linkage, spreads the steering delay around the selected car's own, and has a `floors` randomization profile for one car on any floor. No policy was retrained.

## 2026-12-17: the Wiimote connects from its launch command; the driver is a submodule

`ros2 launch racerbot_wiimote_driver wiimote_teleop_launch.py` (or `wiimote_driver_launch.py`) now gets the Wiimote connected by itself and prints what to press: the red SYNC button for a first pairing, any button to wake a paired one. Before, you ran `wiimote_connect` by hand first. Tested with the driver's pytest suite against fake `bluetoothctl` (17 passed; every new test was checked to fail with the code broken). Not yet run on the car.

### racerbot_wiimote

- **Now a git submodule** of `sfu-racerbot/ros2_wiimote_driver` (`main`), at the same path, instead of plain files. That repo's `main` held the original driver, which never built on Jazzy; it now carries this workspace's fixed copy plus the change below. Run `git submodule update --init src/racerbot_wiimote` once after pulling.
- **New launch argument `connect`** (default `true`) on both launch files. It runs `wiimote_connect --wait`, which reconnects a paired Wiimote, pairs the first one in SYNC mode only when none is paired yet (never a stranger's once one is known), repeats the instructions every 30 s, reports disconnects, and stops with the `[FAIL]` lines when Bluetooth itself is not ready. `connect:=false` turns it off; `tools/wiimote_e2e` uses that.
- The driver node's waiting and lost messages now say what to press.

## 2026-12-02: recorder processes no longer outlive their run; dataset inventory moved

A recording whose watcher died could leave processes running for good. On car 1's 2026-11-16 session the recorder was killed and left an unclosed bag. `test_auto_record_node`'s killed-watcher test failed about half the time on the Jetson; after the fixes below it passed 30 times out of 30, and the full `race_diagnostics` suite passed (541 tests). No driving code, parameter or calibration changed.

### race_diagnostics

- **`system_log` could deadlock on its own stop signal.** A parent's death delivers two signals at once (`setpriv`'s SIGINT and the logger's own SIGTERM). The handler called `threading.Event.set()`, and the second signal, landing inside the first handler, waited forever on the lock its own thread held (faulthandler dump). The handler now only sets a flag and wakes the sleep through `signal.set_wakeup_fd`, with no lock.
- **`system_log` stops if its parent died while it was still starting.** It used to read its parent after Python started (about 1 s on the Jetson), so a parent already gone looked like init and passed. New `--parent-pid`: `record_run.py` and `auto_record` pass their own pid, and the logger also re-checks its parent every sample.
- **`race_diag_node` and `snapshot_params` stop with the launch that started them** (`system_log.follow_parent`, a SIGINT on parent death). `record_run.py`'s last resort when its own shutdown hangs is `os._exit`, which stops none of its children; they ran on under init.
- New tests: a burst of stop signals (`test_system_log.py`), a parent gone before start and mid-run, and a SIGKILLed `record_run.py` launch leaving no process (`test_record_run_shutdown.py`). Each was seen to fail with its fix removed.
- The dataset inventory moved to `data/dataset_lookup/dataset_inventory.csv`, with a how-to `README.md` beside it. The classifier creates the folder if it is missing.

## 2026-11-26: dataset analysis examples (IMU project)

One offline analysis per dataset use, so a graded run can be turned into numbers for state estimation and pure pursuit: localization, velocity estimation, steering response, lateral acceleration and algorithm accuracy. Each gives the model, the topics, measured against predicted, plots and metrics, and its limits. See `docs/dataset-examples.md`.

The tools only read recordings: no driving code, parameter or calibration changed.

### tools/run_analysis

- New `dataset_examples/`: one script per use, plus `run_all.py` to run all five on a run. No ROS needed; results go to `~/.cache/racerbot/dataset_examples/`, and a folder inside `data/` is refused. Reuses `bagread`, `loc.py`, `grip_truth`, `yaw_tracking`, `speed_tracking`, pure pursuit's `racing_math` and the classifier's LB windows.
- Algorithm accuracy is two separate results. Command tracking works on every run. Path tracking runs only against the run's own racing line, checked against its parameters and the node's `/rosout` log; `loc.py` is a second position estimate, not ground truth.
- Every example checks the accelerometer's axes before using it, and warns instead of printing a wrong number.

### Findings (not acted on)

- Car 1's wheel odometry reads 6.9% far (run `20261026-194514`, gain −4040). Its steering matches the bicycle model (slope 0.994 with map speed); steering delay 137 ms.
- Heading from the gyro drifts about ten times less than heading from the steering model, on both cars.
- Car 2 understeers at speed: it turns 67% of what is commanded above 3.5 m/s. On the racing line it ran 0.18 m RMS, 0.11 m wide on average (run `20261111-152132`, `delay_lqr`).
- The accelerometer axes in `imu/car.yaml` are wrong on 3 of the 4 IMUs: both VESC IMUs read x and y inverted, and car 2's BNO085 is rotated 90°. The gyros are right. `vehicle_state_node`'s forward acceleration on car 2 is affected.

### Tests

- New `tools/run_analysis/tests/test_dataset_examples.py`: 37 tests against closed forms, run once per car.
- Hard rule 1: `tools/mutations/dataset_examples.json`, 40 of 40 breaks caught with `tools/check_mutations.py --no-ros`.

## 2026-11-26: dataset qualification of every recording

Every recording in `data/<id>/racerbot_runs/` is now graded for five uses: localization, velocity estimation, steering response, lateral acceleration and algorithm accuracy.

Each use gets `usable`, `conditional` or `unusable` with its reason, in a new `qualification.yaml` beside the bag. `data/dataset_inventory.csv` has one row per run. All 63 existing folders are graded, 61 of them with a bag.

The grading only reads: every one of the 2,462 files already in `data/` is byte for byte unchanged. It does not yet run automatically after each recording. See `docs/run-diagnostics.md#dataset-qualification`.

### race_diagnostics

- New `dataset_classifier/` (no rclpy): reads a bag once with `rosbag2_py` or `rosbags`, grades it, and writes atomically, only when something changed.
- New `config/classification_rules.yaml`: every threshold, checked on load. Installed by `setup.py`; `package.xml` gains `python3-numpy`.
- Its `algorithms:` list names the code that can drive as `<package>/<executable>`, with its repository. Team A's `reactive` package and our `gap_follow` both start `gap_follow_node`.
- A run's node is matched by `metadata/processes.txt`, else a node name only one entry starts, else the parameter snapshot. `enable_deadman` is only ours and `use_fallback_method` only team A's.
- The inventory's `algorithms` column shows that code, and a new `algorithm_repos` column its repository. Car 2's three `reactive` runs, listed as ours before, now show `reactive/gap_follow_node` and `racerbot_a`. No grade changed.

### tools/run_analysis

- `run_triage.py`: new `--qualify RUN... | --qualify --all`, `--inventory`, `--dry-run`, `--jobs`, `--rules`, `--data-root`.
- `run_triage.py`'s `scan_change` and `moved_between` moved into the classifier and are imported back. Its list of driving code is the classifier's `algorithms:` list.
- **Behavior change:** `run_triage.py` names driving code as `package/executable` (`reactive/gap_follow_node`, not `gap_follow_node`), so team A's code is not mistaken for ours. It also now recognises `pure_pursuit_a_node`, `obs_detection` and `pure_pursuit_tech_node`, which the old name pattern missed.
- **Behavior change:** `moved_between` no longer calls a car carried across an LB release shorter than the 0.5 s it ignores while the car coasts. Car 1's `20261111-153721` was called carried over a 0.4 s release at 2.7 m/s. Six runs' carried counts dropped.

### Results (2026-11-26, 63 folders)

| Use | usable | conditional | unusable |
|---|---|---|---|
| localization | 11 | 42 | 10 |
| velocity estimation | 8 | 43 | 12 |
| steering response | 13 | 37 | 13 |
| lateral acceleration | 13 | 38 | 12 |
| algorithm accuracy | 11 | 38 | 14 |

### Tests

- New: `src/race_diagnostics/test/test_dataset_classifier_runs.py` and `test_dataset_classifier_metrics.py` (synthetic runs and closed forms), and `tools/run_analysis/tests/test_dataset_classifier_bag.py` (real bags against their own metadata and the car's `activity`; change detectors on the committed results, labelled as such). `test_run_triage.py`: the short-release case.
- New: `src/race_diagnostics/test/test_dataset_classifier_algorithms.py` (which code drove, from process lines and parameter snapshots copied from real runs). In the tool suite, car 2's three `reactive` runs must come out as team A's, and on all 20 runs with both records `processes.txt` and the parameter snapshot must name the same package.
- Hard rule 1: `tools/mutations/dataset_classifier.json`, every break checked with `tools/check_mutations.py --no-ros`: 78 of 78 caught on 2026-11-26.

## 2026-11-16: the neural racer crawls away from a wall alongside

The neural racer's safety wrapper now has `gap_follow`'s flank creep (PR #52). Its swept-path braking cap reads zero for a wall a few cm off the body, so a car parallel to a wall with open road ahead stopped for good. Car 1's recorded latch (rb1 `20261111-155542`, `gap_follow`'s fixture) stops the neural racer on all 60 scans without it, and crawls away on 59 with it. This branch is also merged with `main` 041568a.

### neural_racer (driving code)

- **Flank creep:** with the braking cap at zero, a crawl at up to `escape_creep_speed` is allowed while the body, widened by `flank_creep_margin` a side, can drive `flank_creep_length` along both the arc asked for and the slew-limited one without meeting a return.
  - Touching the wall, steering into it, or a wall ahead still stops.
  - It is a ceiling, like every other cap: a slower network or a lower `max_speed` still sets the speed. It can still only lower the speed.
  - New parameters, `gap_follow.yaml`'s names and values: `flank_creep_length` 0.50, `flank_creep_margin` 0.02, `escape_creep_speed` 0.40. `test_config.py` pairs them with `gap_follow`'s.
  - The node refuses (zero commands, `REFUSING TO DRIVE`) a length outside [0, 2] m, a margin outside [0, 0.10] m, a speed outside (0, 0.5] m/s, or a length the crawl can't stop inside (latency included).
  - `/drive_intent` names it `flank_creep` when it sets the speed.
  - Cost: about 0.2 ms more per tick on the pit PC, and only on ticks where the braking cap reads zero. `test_latency.py` has a new gate for that tick: re-run it on the Jetson.
- **Simulation, solo time trials** on `main` 041568a's simulator, at the shipped 2.0 m/s² cap: the creep fired on one course (car 2's Nov 6a, default physics, 103-111 ticks a race) and cut 1.3-1.7 s off its 3-lap time. No finish or contact changed on the 7 courses and 2 floors tested.

### tools/neural_racer

- The training sim's wrapper (`gpu_sim/safety_torch.py`) models the flank creep, batched, for the cars whose braking cap reads zero. New parity tests hold it to `gap_logic.body_arc_free_distance` (800 scenes) and to the car's wrapper (300 scenes beside a wall).

### Tests

- `test_safety_wrapper.py`: the creep beside a wall, the recorded latch (with and without the creep, and steering into the wall), touching, steering into the wall (including the arc asked for before the slew reaches it), a wall ahead, a small but non-zero braking cap, the creep as a ceiling, the never-raises invariant beside walls, and the config bounds.
- `test_wall_alongside_the_body_stops` (added 2026-11-11, not on `main` before) now runs with the creep off: it isolates the braking cap, and its baseline is the latch the creep removes, as `gap_follow`'s test did in PR #52.
- `test_latency.py::test_latched_tick_within_budget`: the tick beside a wall, where the creep traces the body's arc every tick.
- `check_mutations.py`: 14 new breaks, each caught. 60 of 71 caught on the pit PC; the 11 missed need ROS (7) or the gym (4), as before.

## 2026-11-11: the first neural racer model, and a braking cap it can drive with

`src/neural_racer/models/a0eef2af0a3757b6/` is the best neural racer so far (FIR league-v1-smoke, main0 update 1200), with its results and run commands in `models/README.md`.
- **It reads the car's current inputs (observation spec v1).** The cornering cap it was trained to read is built in at the shipped 2.0 m/s².
- **It's approved for shadow mode only** and has never been driven on a car.

In simulation at the 2.0 cap it finished 15 of 18 time trials (`gap_follow` 17), about level with `gap_follow` except slower on car 1's course. It rarely overtakes.

### neural_racer (driving code)

- **Safety wrapper, braking cap:** clearance is now `gap_follow`'s swept path. That is how far the body can drive along the arc asked for and along the slew-limited arc, whichever is shorter, over the forward window's beams.
  - It replaces the nearest return in any direction, which read a course's side walls. On our 1.0–1.5 m courses that held the car to about 0.7 m/s, and the model finished 0 of 18 time trials.
  - New parameters, `gap_follow.yaml`'s names: `forward_fov_deg` 180, `swept_clearance_margin` 0.05 and `swept_clearance_max_length` 3.0 (`gap_follow` uses 5.0; the model was trained with 3.0).
  - It can still only lower the speed.
  - About 0.1–0.25 ms more per tick on the pit PC: re-run `test_latency.py` on car 1's Jetson.

### tools/neural_racer

- The training sim's wrapper (`gpu_sim/safety_torch.py`) reads the same swept-path clearance, batched, so training and the car keep the same braking cap. `apply()` is unchanged. New `test_swept_clearance_matches_gap_logic` checks it against `gap_logic` over 300 corridors.

### Tests

- `test_safety_wrapper.py`: corridor side walls don't brake; turning into a wall, the arc asked for before the slew reaches it, or a wall alongside the body does; returns behind the forward window are ignored.
- `check_mutations.py`: three new breaks (the asked arc dropped, the forward window ignored, the training sim's swept margin dropped), each caught; the torch curvature break follows the code to `curvature_speed`. 46 of 57 breaks caught on the pit PC; the 11 missed need ROS or the gym, as on `main` (43 of 54).
- `test_config.py`: the swept-path pairs are checked against `gap_follow`. The wrapper values that deliberately differ are pinned to their own values: `reserve_distance` 0.20 (`gap_follow` 0.12), `swept_clearance_max_length` 3.0 (`gap_follow` 5.0), and car 2's `max_steering_angle` 0.349 (`gap_follow` 0.42). The first and last failed on `main`.
- `test_latency.py::test_half_width_is_faster` times the forward pass alone. The swept path traces one arc or two depending on the network's output, so whole ticks compared two random networks' outputs rather than their widths.

## 2026-11-09: map racer, faster lines and an earlier throttle

The map racer (`auto_map_race` line + `pure_pursuit`) now beats car 2's best gap_follow configuration on our own courses at the current 5 m/s VESC limit, in simulation only: 06a 10.75 s against 11.33 s (about 5 % faster), 06b 8.63 s against 8.28-8.60 s across gap_follow configurations (up to 4 % slower; its zero-margin plan bound is 7.78 s), no contact on 6 seeds each. Never run on the floor yet. The 10 % target across the course suite was met only with a 7 m/s top speed (24 courses, +6.1 % mean, 0 contact), which is not shipped: the acceleration model above 5.4 m/s is estimated, not measured.

### pure_pursuit

- Race line builder: the minimum-time optimizer starts from the minimum-curvature, recorded and shortest lines and keeps the fastest one that passes the body checks (`RaceLineConfig.min_time_starts`). It had been stuck on the wide minimum-curvature line.
- New `race_line_speed_floor_gain` / `race_line_speed_floor_from` (`auto_map_race.yaml`): extra body clearance per m/s of planned speed. Shipped at 0.0; set 0.06 before raising the top speed (at 7 m/s three suite courses touched walls without it, none with it).
- New `speed_lead_time` (`pure_pursuit_node`, shared default 0.0, range 0-1 s): command the speed the profile asks for that far ahead whenever it is higher, so a lagging speed loop starts accelerating earlier. It never brakes early. `racing_math.lead_speed`.
- **Car 2:** `speed_lead_time: 0.25` (tuning overlay, car 2's measured speed-loop lag) and online `max_lateral_accel` 2.7 -> 3.1 (calibration). **Car 1 unchanged.**

### tools/f1tenth_sim

- `course_suite/`: map racer against gap_follow on 50 courses (our physical courses, F1TENTH maps, scaled real F1 circuits, generated ones), local or on the pit PC. See its README.
- Speed loop: acceleration falls off linearly above `speed_loop_accel_fade_from` to zero at `speed_loop_accel_no_load` (car 2's floor: 5.4 / 16 m/s, ESTIMATED). It changes nothing at or below 5.4 m/s.
- `law_sweep.py`: the cache digest encodes infinite calibration values.

### Tests

- New: `lead_speed` (16 cases), the node's `speed_lead_time` refusals and lead (8), multi-start keeps the fastest passing start, the speed floor in `check_line`, `speed_floor_extra`, `_respond_early` equivalence, the speed-loop fade (28). Each was seen to fail against a broken unit.
- `test_line_calibration.py`: car 2's online cap pin 2.7 -> 3.1, same equality check.

## 2026-11-09: passing planner follow-up, still off by default

### pure_pursuit

- Pass paths may need at most 80 % of the steering limit (`Limits.steering_headroom`); the measured-offset blend is a steerable shift, not a fixed metre.
- Two margin tiers: plan with 0.15 / 0.08 / 0.15 m (wall / beside / along the car's box), keep going and move off a stop with 0.05 / 0.04 / 0.08 m (`pass_planner.keeping`).
- Stopped-abort exits: carry on in a clear lane past a car beside it, and hand a car lost ahead back to stage-1 following once it has been unseen for the lost timeout and the LiDAR has seen the rejoin flank empty for as long (review, gpt-6.1-sol).
- Abort order gains `wall_clear_brake` (brake along a wall-clear path) before holding the steering.
- The acceleration gate clears only on a full 0.6 s window.
- **Car 2 unchanged:** the planner stays off; with it off, all 72 stage-1 races reproduce exactly. With it on, `indoor_wide` against a map x0.8 car now finishes 6/6 with no contact; against the 1.5 m/s blocker 0/6 still finish (one wall contact), worse than following. Next: a tracking-error tube in the stop checks. See docs/racing-autonomy.md, "Follow-up, 2026-11-09".

### tools/f1tenth_sim

- `race_two.py`: `wall_clear_brake` in the abort-branch counts; `_pass_flank_clear` in the source adapter.

### Tests

- Two existing planner tests repinned for the new default wall margin, assertions unchanged: the measured-pose test pins the 0.10 m its numbers were derived for; the wall-slack test places the wall half way into the slack (closed form), so it still detects the slack.

## 2026-11-08: stage-2 passing planner, off by default

### pure_pursuit

- Add `pass_planner.py` (ROS-free): passes round a slower car on a path anchored to the track, committing only while a delayed 3 m/s² stop along it stays clear of the walls (whole-chassis distance-field check; unsteerable poses count as walls) and of everywhere the other car could reach. Rejoin uses the other car's last sighting pushed forward at its measured speed + `pass_speed_uncertainty` for at most 1 s out of sight, with a `pass_clear_margin` body lead (tech lead, 2026-11-08: car 2's ±135° LiDAR loses a passed car ~0.35 m after drawing level, so a measured lead can never be confirmed on a straight; then "as long as the car physically fits it should attempt to pass").
- Node: new state machine (`_local_pass_update`: idle -> pass -> return, abort brakes to zero in the approved order lane / checked rejoin / hold steering, never forgetting the car); the steering law tracks the pass path through the existing miss-policy wrapper, once per tick; mid-pass, "lost" is judged against the pass path as well as the line.
- New parameters: `enable_local_pass_planner` (**false**), `pass_speed_uncertainty` 0.5 m/s, `pass_clear_margin` 0.5 m, `pass_standoff` 2.5 m. The node refuses the planner together with the legacy `enable_opponent_overtake`, or without `enable_opponent_following`.
- `WallDistance.at_many` for vectorised wall lookups.
- Independent review (gpt-6.1-sol) fixes, each with a regression test seen failing first: planner-only parameter checks no longer run with the planner off (a `following_reserve` above 2.5 m stopped the node starting); a lost car's speed bound never falls mid-manoeuvre; every plan starts from the measured body offset; the stopped-for-good check uses the sample short of the stop; the harness applies the node's hard watchdog stops before the planner.
- **Car 2 is not enabled.** With the planner off the stage-1 matrix is identical in all 72 races (before and after the review fixes). With it on, the 6 Nov courses have zero contact and stage-1 following times but no passes (no room: single-side stretches with space for a second car are at most 8.4 m on 06a and 6.0 m on 06b). On the 2.6 m `indoor_wide` track 5 of 6 blocker races ended in wall contact (pass paths too close to the steering limit to track), so it stays off. See docs/racing-autonomy.md, "Passing: stage 2".

### tools/f1tenth_sim

- `race_two.py`: `--pass-planner` (car 2 only), a `stalled` opponent that stops for good at one of six evenly spaced points per seed, per-tick `pass_state` and abort branch in the trace, and the node's planner methods in the source adapter.
- Evidence: `race_two_pass_planner_2026_11_08.json`.

### Validation

- Suites on `65c7c2b`: `pure_pursuit` 1129 passed, 11 existing skips, only the known trust-region failure; simulator tools 702 passed; car profiles 231 passed; launch 312 passed.
- New tests seen failing under deliberate breaks (break table in the docs): `test_pass_planner.py` (28, ROS-free), `test_pass_planner_node.py` (real node: refusals, the four LB deny paths with the planner on plus one mid-pass, the pass plan tracked, solo commands unchanged), and the state machine through the node's own methods in `test_race_two.py`.

## 2026-11-08: approved measured pass-completion contract

### pure_pursuit

- Implement the stronger completion contract approved by the tech lead on 2026-11-08. A pass completes only after a current confirmed [scan](docs/glossary.md#scan) establishes a conservative measured body-to-body lead, held for 0.50 s. Loss of sight resets the hold; predicted progress cannot complete a pass.
- Keep the 1.0 m clear margin, add 0.1 m arming hysteresis and a 0.35 m measurement allowance, and restart the hold when the live margin changes. Active passes can use the scan's actual alongside/rearward coverage while retaining all confirmation checks.
- Update `test_overtake_resolves_once_ego_is_past_the_opponent` under that approval, retaining a measured positive case through a bend. Add a separate lost-sight deny test, ROS-free geometry/timing tests, a source-adapter regression and observed deliberate-break checks.
- Car 2 retains passing disabled; stage 2's local trajectories and swept-body planner remain future work. The validated stage-1 matrix contains zero physical passes: 0/12 against map ×0.8 and 0/12 against the blocker.

### Validation

- Repeat the complete 72-run matrix after completion changes: all recorded race outcomes exactly match stage-1 commit `3ab0f2e`.
- Suites: `pure_pursuit` 1084 passed, 11 existing skips and only the known trust-region failure; simulator tools 684 passed; car profiles 231 passed; launch 312 passed. The targeted colcon runner passes 57 following/completion tests.

## 2026-11-08: car 2 follows traffic without contact

### pure_pursuit

- Enable car 2's braking-aware following and disable its unsafe offset-point passes through its tuning overlay. Following retains `delay_lqr` and caps speed using body gap, measured 3.0 m/s² braking and a 0.45 s response allowance. Only uncertainty-bounded fresh tracks receive stopping-distance credit.
- Retain line steering while braking for temporarily unconfirmed traffic. The checkpoint's two 06a wall contacts followed switches into generic gap steering. Global opponent projection and one-time retirement of safely traversed old surfaces fix stale-window aliasing and half-lap resurrection that caused repeated 0.25 m/s timeouts.
- Make mapped pass ceilings lowering-only. Preserve the existing confirmation thresholds, [LB deadman](docs/glossary.md#deadman), body-contact, arc and emergency checks. `tracking_laws.py` is unchanged.

### Validation

- Six seeds on 06a and 06b: all 60 traffic races finish with zero car contact, zero wall contact and zero ego emergency-stop ticks, including the braking scenario. Ego finishes second in every race, with zero attempted or completed passes. All finish before 100 s; the verification command permits 120 s.
- Twelve full-safety solo controls exactly match the checkpoint. Separate flying controls retain 06a 11.40–11.47 s and 06b 8.75–8.87 s at 2.7 m/s², with zero contact or stop ticks.
- Archive per-seed results, source hashes, braking snapshots, checkpoint failure traces and solo measurements. Commands, finish gaps and deliberate-break evidence are in [stage-1 traffic results](docs/racing-autonomy.md#following-traffic-on-car-2-stage-1).
- Suites run separately: pure pursuit 1063 passed, 11 existing dependency skips and the known trust-region failure; simulator tools 682 passed; car profiles 231 passed; launch 312 passed. LB command-denial tests remain in the complete pure-pursuit run.

## 2026-11-08: measure car 2 racing in traffic

### No-ROS simulator

- Add `tools/f1tenth_sim/race_two.py`: shipped car 2 lines and `delay_lqr` against map racers at ×0.8/×0.9 profile speed, shipped `gap_follow`, or a 1.5 m/s blocker. Results include independent passes, stuck time, emergency stops, body contacts and four-lap race time.
- Execute the [node](docs/glossary.md#node)'s opponent and reactive method bodies without ROS through an explicit source adapter. This includes the real confirmation gate and pass give-up/retry rules missing from the legacy `run_pure_traffic` mirror.
- Archive six seeds for eight two-car scenarios and two solo controls on the 6 Nov floor. All 48 traffic runs end in body contact with no physical pass; all 12 solo controls finish without contact. The solo speed advantage does not establish traffic performance.
- Screen a cap-only correction and a 1.5 m passing preview in the harness. Neither meets zero-contact promotion: 0/8 and 2/8 clean runs respectively, with no completed physical pass. Driving-node behaviour and gate thresholds retain the baseline.
- Add 18 collected harness tests, each seen failing under a deliberate stub; signed progress, lateral direction and persistence thresholds also fail under numerical mutations. Document traces, commands, break evidence and a proposed collision-checked passing planner in [Racing autonomy](docs/racing-autonomy.md#two-car-racing-on-the-6-nov-courses-2026-11-08).
- Verification: simulator tools 654 passed; pure pursuit 976 passed, 11 existing dependency skips and the known trust-region failure; launch 312 passed. Fresh-worktree dashboard/launch dependency failures were resolved by initialising pinned submodules and building prerequisites.

## 2026-11-08: experimental delay MPC, promotion rejected

### pure_pursuit

- Add `delay_mpc`: a warm-started OSQP steering plan over lateral error, heading error and first-order servo angle, starting at the delayed command's action point. Hard bounds cover command angle, command rate and predicted servo rate.
- Extract `DelayPredictor` for both delay laws. All 35 existing delay LQR tests pass unchanged; 500 varied ticks match the original implementation's steering, unclipped output and detail exactly.
- Add launch-only `delay_mpc.*` parameters: `dt` 0.025 s, `horizon_steps` 32, `q_lateral` 4, `q_heading` 4, `r_steer` 1, `r_rate` 0, `deadline_sec` 0.008 s, `max_iter` 4000 and `max_consecutive_misses` 3. Sensing delay 0.05 s, actuation delay 0.075 s, servo gain 15 /s and servo rate 2.5 rad/s use car 2's simulator model.
- Share deadline-law dispatch between the controller [node](docs/glossary.md#node) and simulator. Delay MPC uses MPC's one-tick fallback, repeated-miss stop [latch](docs/glossary.md#latch), LB re-arm, timing reports and diagnostic plan replay. Tests cover both solver laws and delay MPC's LB gate; each new test was observed failing under a deliberate break.

### Simulator result and limitations

- Across seeds 12345–12347, delay MPC at 2.7 m/s² completed both courses without body contact. Flying medians were 11.525 / 9.125 s versus delay LQR's 11.425 / 8.800 s; 06b had 77 safety-stop ticks. Higher ceilings did not satisfy the zero-stop requirement.
- Car 2 retains `delay_lqr`. No six-seed promotion run was attempted after the three-seed failure. All tuning configurations, rejected alternatives, timings and reproduction commands are in [delay MPC results](docs/steering-laws.md#delay-mpc-results).
- Simulator-host timing p50 was about 2.7–3.0 ms with per-run p99 up to 6.85 ms for the selected configuration. These are x86-64 measurements; Jetson budget verification and physical-car validation remain open.
- Suites: pure pursuit 1029 passed, 11 existing skips and only the known trust-region optimiser failure; simulator tools 636 passed; car profiles 231 passed; launch 312 passed. The four suites ran separately with ROS domain isolation.

## 2026-11-08: car 2 map racer beats the shipped gap_follow reference

**Simulator-validated only, not driven on the car.**

### pure_pursuit

- Fix falling-profile braking: cap the measured-speed ramp basis at the target, so a lower target ramps down from the last command instead of braking only one slew step below measured speed. The no-ROS simulator mirrors the fix.
- Raise shared `race_line_body_floor` from 0.08 to 0.22 m; add `race_line_body_floor_tight: 0.30` m. Clearance rises near the planning steering limit and is held for 0.6 m either side to allow for tracking error.
- Minimum-time building allows up to four retries after the first attempt, adding 0.01 m body room and 0.03 m cone margin per retry while retaining the final configured checks. This fixes 06b's 0.0138 m clearance shortfall after dense resampling (`b5f6427`).
- Review fixes re-seed delay LQR's steering history after foreign commands, wrap closed paths at the true seam and refuse a servo too slow for the history window.

### racerbot_car

- Car 2's first tuning overlay, `cars/rb2/tuning/pure_pursuit.yaml`, selects `steering_law: delay_lqr` because its measured steering delays cause weave with pure pursuit. Car 1 retains pure pursuit. The car 2 dashboard configuration lists the overlay.
- Car 2 calibration sets planning lateral acceleration to 3.2 m/s², `profile_speed_delay` to 0.22 s and the controller's `max_lateral_accel` to 2.7 m/s². The lower online ceiling prevents full-lock wedging; the planned delay allows braking to take effect before corners.

### Shipped-path verification and documentation

- Shipped CLI selects `min_time` for both copied 6 Nov runs: estimated laps 10.581 / 8.039 s, minimum body clearance 0.2500 m on both. Six seeds per course, four laps each, on `sfu_course_2026_11_06`: zero contact and stop ticks; flying medians 11.42 / 8.82 s, ranges 11.40–11.47 / 8.75–8.87 s.
- Supplied `gap_follow` references at its shipped 5 m/s ceiling are 11.77 / 8.91 s, about 3% / 1% slower than the map racer. At 3.5 m/s, `gap_follow` is still about 3% faster on 06b (8.58 s), but slower on 06a (11.85 s). The earlier probe-built 06b line skipped the final dense check and was about 0.1 s faster than the accepted shipped line.
- Update racing autonomy, steering-law defaults and results, car profiles and the daily race commands. Full measurement conditions and cross-track results: [car 2 shipped-path verification](docs/racing-autonomy.md#shipped-path-verification-2026-11-08).

## 2026-11-07: delay LQR steering law, simulator only (not the default)

### pure_pursuit

- Add steering law `delay_lqr` (`steering_law:=delay_lqr`). It predicts the car's steering delays out of the loop (position estimate 2 ticks old, command transport 3 ticks, servo time constant 1/15 s), reads the curvature feedforward one servo time constant past the action point, and applies a speed-scheduled LQR. Code: `tracking_laws.py` (`DelayLqrLaw`, `ServoLqrGainTable`, `DelayLqrParams`), `pure_pursuit_node.py`, `run_commands.py`.
- New parameters in `pure_pursuit.yaml`, launch-time only like the other laws' parameters: `delay_lqr.q_lateral` 1.0, `delay_lqr.q_heading` 1.0, `delay_lqr.r_steer` 1.0, `delay_lqr.v_grid_max` 6.0, `delay_lqr.sensing_delay` 0.05 s, `delay_lqr.actuation_delay` 0.075 s, `delay_lqr.servo_gain` 15 /s, `delay_lqr.servo_rate` 2.5 rad/s. The last four are car 2's floor values. Car 1's are not measured.
- Default `steering_law` is still `pure_pursuit` for both cars. On the 2026-11-06 floor the law did not reach zero wall contact: after the merge, six of six judged runs contacted, against three of six for pure pursuit (all three on 06a).
- The merge of origin/main (which includes PR #33) changed the delay law's 06b runs from a long safety stop to a wall contact after a short stop. Details: [Delay LQR results](docs/steering-laws.md#delay-lqr-results).
- Tests: `test_delay_lqr_law.py` (32 tests), and in `test_tracking_law_integration.py` eight reach tests for the `delay_lqr.*` parameters plus `delay_lqr` in each law-parametrised node test. The law's tests and the reach tests were each seen to fail against a deliberate break.

### No-ROS simulator

- `pure_course.py` prints the mean cross-track next to the max. `--law` takes its choices from `tracking_laws.LAW_NAMES`.
- The two racing lines behind the results are committed in `tools/f1tenth_sim/lines/`.

## 2026-11-07: arc-aware Tier 1 emergency check

**Behavior change. Simulator-validated only, not yet driven on the car.** Simulator validation has one
line that contacts (06a, seed 12345), and the same contact happens on the code before this change.

### pure_pursuit

- Tier 1 (the emergency stop) trips when the body's swept path is blocked within `emergency_arc_clearance`
  (0.14 m, measured from the body's front edge), or when a return sits inside `emergency_hard_stop_distance`
  (0.25 m) in the 60deg cone at any steering. It replaces the raw 0.35 m cone rule, which stopped a car on a
  full-lock turn whose path was clear. Straight ahead, 0.14 m is the old 0.35 m rule shifted by the 0.21 m from
  the LiDAR to the front edge. See [The emergency swept-path check](docs/racing-autonomy.md#the-emergency-swept-path-check-2026-11-07).
- The arc is the rack's last commanded steering and this tick's steering, over the same +/-90deg window as the
  footprint check. Returns behind the sensor are not read.
- New parameters: `emergency_arc_clearance` (0.14), `emergency_arc_length` (1.0, at least the clearance),
  `emergency_hard_stop_distance` (0.25). `emergency_stop_distance` (0.35) keeps the avoidance brake reserve and
  the committed-pass speed cap; it no longer stops the car in Tier 1.
- The node refuses to start with a non-finite or negative threshold, or a horizon that is not positive or is
  shorter than the clearance.
- `racing_math.tier1_arc_clearance` and `swept_path_clearance` are the single source. `swept_path_clearance` is
  a verbatim port of gap_follow's `gap_logic.py`, and a test fails if the two texts drift.

### racerbot_car

- The three new keys are in `SAFETY_FLOOR`: a car's tuning overlay may raise them and may not lower them.

### No-ROS simulator

- `tools/f1tenth_sim/run_validation.py` applies the same arc and backstop in `apply_map_safety`. `run_pure_solo`
  passes the rack's last command as `applied_steering` on the map path.

### race_diagnostics and run analysis

- New `tools/run_analysis/tier1_replay.py`: replays the old and new triggers over recorded runs and classifies the
  new-only trips (mapped wall, persistent, transient, isolated).

### Measured (2026-11-07)

- Replay: 15,387 scans on three car 2 runs. The old rule trips 2 times, the new rule 3 times, and the one
  new-only trip is a persistent surface, not noise. The 06b run has a pose and map, and the map check
  puts 92% of returns on the map (51% with the pose shifted 0.5 m). Table in `docs/racing-autonomy.md`.
- Backstop: on 856 in-cone returns per car, at 25 steering pairs, the arc always trips before the backstop does.
- Simulator, six lines: 06b contact 0 on three seeds; 06a seeds 12346 and 12347 contact 0; **06a seed 12345
  contacts the right rear flank** (blind spot: returns beyond +/-90deg). The HEAD code makes the same contact on
  that seed. Fixing it needs a rear window and is a separate decision.

### Tests

- `test_tier1_arc.py` (new): 54 node test items, each run for both cars, and the control-loop command that reaches
  the drive topic. `test_racing_math.py`: the port's text parity and the brute-force contact oracle.
- `test_map_safety_escape.py` and `test_pure_solo_map_safety.py` (simulator): the escape rows use the arc
  threshold, and the rack-only and backstop cases are checked.
- `test_guards_tuning.py`: a lower value for each new key is refused, and removing them from `SAFETY_FLOOR` fails.
- Mutation checks: 21 mutants against the node, racing_math and config (20 caught; the survivor is the
  call-site argument swap, which no direct test can separate), 4 simulator mutants (4 caught), and the guard
  mutant (3 of 3 refusal tests fail when the keys are removed).

## 2026-11-07: measured November 6 simulator floor for car 2

### No-ROS simulator

- Add opt-in floor `sfu_course_2026_11_06`, fitted only to runs `163633`, `164401` and `170803`. Measured grip, linkage/servo response, speed loop, odometry and LiDAR evidence are committed as small JSON fixtures with per-value sources. The plain and 10-30 calibrations are unchanged.
- Held-out command replay improves mean yaw-rate RMS from 0.1213 to 0.1032 rad/s and speed RMS from 0.2259 to 0.2027 m/s. Six-seed lap validation at each run's launched 0.349 rad cap remains mixed: 06b gives 9.33 s versus 9.14 s real with no wedges; 06a gives 13.84 s on completed flying laps, but five of six seeds eventually wedge near the hairpin approach. The profile is not tuned to lap time.
- Add track `car2_course_2026_11_06b_scans`, retaining the original 06b map and centreline. Walls come from held-out run `184753` as course geometry, separate from plant fitting; in-sample contact/beam bias falls from +4.8/+4.8 cm to +1.6/+2.6 cm.
- Document the approved split, measurements, exact reproduction commands and remaining mismatch in [Simulator calibration](docs/sim-calibration.md#car-2-floor-of-2026-11-06). Six regression tests pin provenance and measured/fitted values; all were seen to fail under deliberate breaks, then restored. No driving node, configuration or safety code changes.

## 2026-11-07: calibrated offline racing lines and a separate floor-test profile

### pure_pursuit, racerbot_car

- Both cars use the offline `race_line` builder after `map_course` and during `rebuild_run`. The default `fastest` mode compares recorded, minimum-curvature and minimum-time candidates against final-waypoint steering, body and forward-cone checks. The driving supervisor retains its existing profile generation.
- Supervisor configuration is layered by car in mapping launches, including the simulator's included launch. Car 2's new calibration sets planner steering to 0.38 rad, lateral acceleration to 2.9 m/s² on both sides, acceleration to 4.0 m/s² and steering linkage gain to 0.99. Its controller also uses 2.9 m/s². Sources: the 6 Nov `car_measure.py` runs and simulator evidence in [Racing autonomy](docs/racing-autonomy.md#minimum-time-racing-line). Car 1 retains shared physics values and has no supervisor overlay.
- Shared `profile_max_speed` and controller `max_speed` rise from 4.0 to 5.0 m/s. New supervisor keys: `race_line_mode`, `profile_max_lateral_accel_right`, `profile_steering_linkage_gain`, `profile_steering_rate`, `profile_steering_delay`, `profile_speed_delay`, `race_line_wall_margin`, `race_line_cone_margin`, `race_line_body_floor` and `floor_test_speed`.
- `RaceLineConfig.from_params` maps effective parameters to builder physics. `race_line --car ID` defaults to the current car; the hand-run curvature optimizer takes its steering default from that car's effective planner limit. The apex editor also reads effective calibration.

### racerbot_launch, run-analysis tools

- `map_course` runs the builder after shutdown, logs candidate output and prints a one-line result. On failure it restores the node's profile and any pre-existing builder outputs. A custom `supervisor_config:=` base is passed to both offline paths.
- `race_launch.py` gains `profile`, default `raceline_profiled.csv`. First use `profile:=raceline_floor_test.csv`, after the wheels-off-the-ground check, for the 1.5 m/s capped copy. Missing selected files are refused by name. Generated commands put this floor test before the default-speed commands.
- Rebuilds use recorded car identity, then the car-partitioned run path, then the current car; `--car` selects explicitly. They write the selected line, the floor-test copy and candidate verdicts, including in `rebuild.json`. The old 1.5 m/s default for the full profile and the `raceline_2p5.csv` / `raceline_4p0.csv` copies are removed. `--max-speed` remains an optional lower ceiling.
- Tests now check effective per-car planner limits, exact permitted shared physics defaults, calibrated CLI inputs, post-shutdown building, failure restoration and selected-profile launch wiring. Rebuild geometry tests make optimized candidates ineligible with an oversized wall margin, preserving their known recorded-path oracle; a measured-course test separately checks fastest-candidate selection. Existing mutation targets follow the new writer and speed-cap paths.

## 2026-11-07: gap_follow reaches full lock sooner in sharp corners

### gap_follow

- **Behavior change: `steering_gain_speed_ref` is 3.5 m/s (was 1.8).** At 1.8 the steering response halved by ~3.3 m/s, so the car turned into sharp corners late and reached full lock only after slowing. Simulator, car 2 at 0.42 rad, 6 seeds: 06a 11.35 -> 11.09 s, 06b 8.46 -> 8.20 s, no contact. Off entirely was 10.94 / 8.20 s; kept at 3.5 until a floor test shows the weave it prevents (run 20261019-200703) is gone. Not yet driven.

## 2026-11-07: gap_follow's forward reserve 0.20 -> 0.12 m, and car 2 steers to 0.42 rad

### gap_follow, racerbot_car

- **Behavior change: `forward_stop_clearance` is 0.12 m (was 0.20).** The tech lead saw the car stop its sharp turns near walls with room still to turn. Car 2's 2026-11-06 runs, turning at or near full lock, were held to 0.4 m/s or less by the creep and clearance ceilings over 400 times; TTC and emergency clearance fired 4 times in all. In the simulator (car 2, 0.42 rad, 6 seeds) 0.12 m took course 06a from 11.50 s to 11.35 s and left 06b at 8.46 s, no contact. The bubble (`safety_margin` 0.12) and `swept_clearance_margin` 0.02 were tried and not shipped: they gave contact. TTC, emergency clearance and swept clearance are unchanged. Not yet driven.
- Three test scenes sized for the 0.20 m reserve now move with it (`test_launch_boost_node.py`, `test_gap_mirror_parity.py` blocked grids; `test_gap_follow_corners_node.py`'s narrow straight, 0.75 -> 0.70 m a side). Their assertions are unchanged and each still fails when the code it guards is broken.
- **Car 2's autonomy steering limit is 0.42 rad** (PR #27): inside its 2026-10-16 measured circles.

## 2026-11-07: pure_pursuit confirms a car before passing it, and gives up a pass that isn't working

### pure_pursuit

- **Behavior change: a detected opponent is only tracked and overtaken once `OpponentGate` confirms it.** That takes 6 sightings over at least 0.15 s within 0.3 s, no jump over 0.5 m, an along-track speed between −1.5 and 8 m/s, and at least 0.30 m from the nearest mapped wall. On car 2's solo run `20261106-175300` the node overtook a phantom (a wall, misread from a wrong particle-filter pose) and ended in `body_contact`. Replayed, every phantom on that day's four map-racer runs sat 0.05–0.25 m from a mapped wall; with the gate none is confirmed. A real car within about 0.15 m of a wall is followed but not passed. The reactive safety net is not behind the gate.
- **Behavior change: a pass is given up** when the lead hasn't grown by 0.10 m for 1.5 s, or after 8 s unfinished, and no new pass starts for 3 s (`overtake_stall_sec`, `overtake_min_lead_gain`, `overtake_max_duration_sec`, `overtake_retry_sec`).
- `test_opponent_integration.py`'s three node fixtures now confirm a detection on its first sighting (`opponent_confirm_count:=1`, `opponent_confirm_min_span_sec:=0.0`). No assertion changed. The gate's shipped defaults are tested in `test_opponent_gate.py` and `test_opponent_confirmation.py`.
- New tool: `tools/run_analysis/replay_opponent_gate.py` replays a recorded run's detections through the gate.

## 2026-11-07: race from anywhere on the course

### pure_pursuit, racerbot_launch

- **Behavior change: `race_launch.py run_dir:=...` now finds the car from its LiDAR anywhere on the saved map (`start:=anywhere`, the new default).** It used to seed the particle filter at the spot where mapping stopped, so the car had to be put back there. `start:=start_pose` keeps the old behaviour. `seed_start_pose` searches the whole map (`map_localize.localize_scan`), confirms on later scans that the car is still, and seeds the filter only then. It refuses, saying why and retrying for 2 minutes, on a poor fit, more than 6% of beams passing through the map's walls, a near-tie with another place on the course, or a car facing more than 60° against the racing line. pure_pursuit still starts only after the seeder succeeds.
- **The filter must settle within 0.30 m of that seed in anywhere mode** (`start_pose` mode keeps 1.0 m). On car 2's run `20261106-175300` the filter sat 2.0-2.2 m along a straight from the truth, and a phantom opponent and a false overtake followed.
- Tests: `test_map_localize_anywhere.py` (six real scans of run `20261106-164401`, found within 7 cm), `test_seed_anywhere.py`, `test_run_commands.py`. New tool: `tools/run_analysis/scan_fixture.py`.

## 2026-11-07: map_course brakes to a stop instead of cutting the controls

### pure_pursuit (auto_map_race_node)

- **Behavior change: leaving the mapping phase brakes under gap_follow's steering.** The last lap's closure used to send an all-zero command at once (speed 0 *and* steering 0), from 3+ m/s. On car 2 on 2026-11-06 that put the body into a wall in 4 of 5 `map_course` runs: gap_follow logged clearance -0.009 to -0.146 m about a second later while asking for -0.28 to -0.35 rad. Now gap_follow's command keeps going out, steering unchanged, with its speed capped by `v0 - mapping_stop_decel * t`, then the node holds the all-zero stop as before. gap_follow's own stops win (min), and LB released or a stale gap_follow command is an immediate full stop. The map save, and in map-then-race mode the handover, wait for the ramp. A profile refused in map-then-race mode (state `error`) brakes the same way.
- **New parameters:** `mapping_stop_decel` (2.0 m/s², must be positive and finite or the node refuses to start), `mapping_stop_hold_sec` (0.5 s).
- Tests: `src/pure_pursuit/test/test_auto_map_race_controlled_stop.py` (11, each seen to fail against the old code or a deliberate break).

### Tools

- `tools/racerbot_sim/run_map_course_validation.py` always reports the simulator's contact verdict for the mapping step, even when an earlier check fails.

## 2026-11-02: car 1's motor command gain, from the 2026-10-30 lap gap

### racerbot_car (rb1 calibration)

- **Behavior change, car 1 only: `/**` `speed_to_erpm_gain` 3650 -> 4600** in `cars/rb1/calibration/vesc.yaml`. At 3650 car 1 delivered 0.79 of every commanded speed (map-located runs of 2026-10-30), so **every commanded speed is now about 26% faster in reality**, manual teleop included. The odometry gain stays -4040. First run after it: wheels off the ground, then the floor at low speed ([procedure](docs/rb1-lap-gap-2026-10-30.md#first-run-after-the-gain-change)). Why: [docs/rb1-lap-gap-2026-10-30.md](docs/rb1-lap-gap-2026-10-30.md).

### Tools and tests

- **New `tools/run_analysis/speed_gain.py`**: per LB hold, map distance against commanded, odometry and wheel distance, and the command gain that would have delivered the command. Tests in `tools/run_analysis/tests/test_speed_gain.py`.
- **New `src/racerbot_launch/test/test_speed_limits_fit_vesc.py`**: every shipped top speed times each car's command gain stays inside the VESC's `speed_max`.
- `test_car_profiles.py`: `test_rb1_command_gain_matches_hardware_doc`, and a `RECALIBRATED` table so the frozen car 1 oracle keeps checking every other key exactly. `test_no_direct_calibration_reads.py` allow-lists `speed_gain.py` (it reads a recorded run's parameter snapshot).
- `tools/neural_racer` car 1 top speed: 23250 / 4600 = 5.05 m/s (was 23250 / 3650 = 6.37).
- The study's scripts: `tools/run_analysis/studies/rb1_lap_gap_2026_10_30/`.

## 2026-11-01: one workspace for both cars

### racerbot_car (new)

- **New package.** Each car's identity (Jetson serial to car id, `src/racerbot_car/cars/machines.yaml`), profile (`cars/<id>/car.yaml`: LiDAR, camera, dashboard site, full-lock steering), calibration overlays (`cars/<id>/calibration/`) and tuning overlays (`cars/<id>/tuning/`, each key with a `# why:`, checked by `racerbot_car.guards`). Launches load the shared config, then the running car's overlays. See `src/racerbot_car/README.md`.

### Workspace

- **Car 2's workspace merged in** (Racerbot-Car-2-Workspace `9c2c2ed`), keeping the best of both. Car 2's newer gap_follow, SLAM-on-gyro and recorder work now runs on both cars; every change to what each car runs is listed in `docs/superpowers/plans/unify-behaviour-changes.md`, with a simulator A/B of each car against its old code.
- **Runs and maps per car:** `data/<id>/racerbot_runs`, `data/<id>/racerbot_auto`, `data/<id>/racerbot_sim`.
- Sections below marked `(car 1)` or `(car 2)` were written in that car's repo before the merge; unmarked ones are shared history from before the two repos split.

## 2026-10-31 — Automatic recorder: catch more of a run's start, report failures properly (car 2)

Follows a check of the 2026-10-30 session's 19 automatic recordings. All were intact, but two bags began with the car already moving. **Tested on an isolated ROS domain against fake publishers, not yet on a real run.**

- **`race_diagnostics` recording start** (behavior change): `auto_record` starts `ros2 bag record` itself, then `record_run.py` with `record_bag:=false` once the bag is live. **`start_delay_sec` 3.0 -> 1.5, `poll_period_sec` 0.5 -> 0.25.** New parameter `live_topics`, new terminal line `recording live: ...`. Measured with the same method, the bag now misses 2.95 to 6.9 s of a run (median about 4, 8 runs), against 5.45 to 7.0 s before (median about 6.6, 4 runs). ROS discovery causes the slow end, so the worst case barely moved and a fast press of LB can still be missed.
- **New `auto_record.yaml` fields**: `bag_live_sec`, `bag_exit_code`, `recorder_failures` (`recorder_exit_code` stays 0 when a child dies), `superseded`, and `activity` (`started_late`, `moved`, `max_speed_mps`, `first_odom_speed_mps`, `lb_held_fraction`), from the new `run_activity.py`. `summarize_run` prints them under `Recording problems`.
- **`data/racerbot_runs/auto_record.log`**: every start, stop, refusal and late start, kept with the runs.
- **Shutdown**: `system_log` runs without the `ros2 run` wrapper, which swallowed SIGINT and made every recording wait 5 s and log an error. `race_diag_node` no longer dies with a traceback on rclpy's shutdown race. `record_run.py` is signalled only once it has finished starting.
- **`snapshot_params`**: default `--delay` 15 -> 3 s, so short runs get their parameters.
- **`tools/save_runs.sh`**: lists runs that never moved and stubs; new `--skip-idle`; refuses while `run_activity` is running.
- **`recording.py`**: `DEFAULT_TOPICS` and `MAX_BAG_FILE_BYTES` moved here from `record_run.py`.
- **`ros2 launch` hanging at exit**: seen in `threading._shutdown` with every child gone. `record_run.py` now exits on its own 18 s after shutdown begins. The cause inside launch was not found, so a stop that hits this can still report `recorder_killed: true` after 15 s. The bag is not affected.
- **Test**: `test_auto_record_node.py` failed 4 of 4 runs on the old code, because fixed sleeps were racing the slow bag start. It now waits for the bag to be live.

## 2026-10-30 — Port from car 1: gap_follow's launch boost only (car 2)

Car 1's PR #10 (`git diff bf56121 ffbfac0`). Car 1's PR #9 is not included. **Never driven on car 2.**

- **`gap_follow`**: new `launch_boost.py`. On the first driving tick after LB, once per node: straight to `max_speed` with no ramp, corner, corridor or opponent caps, no speed or traction hold, holding straight while its own path is clear. Deadman, TTC, emergency clearance, braking, curvature and understeer ceilings still apply. New parameters `enable_launch_boost` (shipped `true`), `launch_boost_max_sec`, `launch_boost_max_distance`, `launch_boost_end_steering`; launch argument `launch_boost:=false`. The mapping launches turn it off.
- **`tools/f1tenth_sim`**: `gap_mirror.py` models it.
- **Tests**: car 1's, plus five added on car 2 for what a mutation run showed nothing caught: the braking and curvature ceilings during a launch, the emergency escape, and two mirror parity scenes. Mid-race scenes turn the launch off in their setup; no assertion changed.
- **Simulator, car 2's numbers** ([gap-follow.md](docs/gap-follow.md#launch-boost)): on car 2's room map the solo lap is 0.86 s slower, and two-car runs finish 5 to 6 of 8 against 8 of 8 with it off, no contact.

## 2026-10-29 — alongside abort, and the simulator interlock's clean-graph window (car 1)

### gap_follow

- **New: alongside abort** (`opponent_abort_speed_margin: 0.5`). If a pass is refused or abandoned while the other car is alongside, and that car's centre is ahead of this car's, this car's speed is capped 0.5 m/s below the other car's, so it drops back behind. The car behind is the only one that yields, and the cap applies only on scans that see the other car: the follow memory never holds it. Speed only. See `docs/gap-follow.md#several-cars-at-once`, step 4.
- **New methods:** `OpponentAwareness.follow_law_cap()` (the part the follow memory may hold) and `alongside_cap()`. `follow_cap()` still returns their minimum.
- **Test functions per file:** `test_opponent_tracking.py` 98, `test_opponent_awareness_node.py` 26, `test_gap_mirror_parity.py` 12.

### racerbot_sim

- **New: `interlock_clear_confirm_sec: 3.0`** in `sim_joy_node` and `gym_bridge_node`. After the 3 s discovery hold, the graph must show no car on every check for 3 s before simulated `/joy`, `/scan` or `/odom` start, and again whenever the car's drivers leave. With the hold alone, a forged `/joy` sometimes got out beside a running `urg_node`. The simulator now starts about 6 s after launch. See `docs/ros-simulator.md`.
- The interlock ROS test's "no leak" watch is computed from the nodes' own defaults (hold + confirmation + 4 s, so 10 s today). Raising either default lengthens the watch instead of letting the test pass without checking anything.
- Simulator ROS tests drive `/test_only/...` topics, and `test/conftest.py` fails fast without an isolated ROS domain (`ROS_DOMAIN_ID` non-zero, `ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST`).

## 2026-10-29 — Port from car 1 (to `car1/main` `8a88dcc`): Part B-2/3, SLAM observability and IMU (car 2)

Car 1's PR #8 ([Racerbot-Car-1-Workspace](https://github.com/sfu-racerbot/Racerbot-Car-1-Workspace)),
ported on branch `port-car1-part-b23` (`git diff 4bea6f2 car1/main`, `git apply --3way`,
five conflicts merged by hand). Car 2's differences are in `docs/car1-vs-car2.md`
(new section "IMU feature thresholds"); `test_car2_hardware_config.py` gained three checks.
**Nothing here was driven on car 2.**

- **`race_diagnostics`**: `snapshot_params` keeps watching for the whole run, so nodes that start
  late (or restart, `<name>.<n>.yaml`, or share a name across namespaces) are snapshotted.
  New `system_log` (`<run>/system/tegrastats.log` and 1 Hz per-node `proc.jsonl`;
  `system_log:=false` turns it off; a missing `tegrastats` only warns). `metadata/packages.txt`
  (`ros-jazzy-*` versions, slam_toolbox first) and `metadata/submodules.txt`. Lap-quality parser
  in `run_events.py`.
- **`tools/run_analysis`**: `slam_report.py` (drift, corrections, laps, map consistency, scan drops
  against CPU, `--compare`), `slam_replay.py --exact` with `slam_exact_feed.py`, `grip_replay.py`.
- **`racerbot_sim`**: a simulated IMU per controlled car (`sim_imu.py`; `/imu/*` and `/car2/imu/*`),
  injectable faults (`imu_fault`, `car2_imu_fault`), covered by the interlock.
  `tools/racerbot_sim/run_gap_follow_validation.py` gained the IMU fall-back harness.
- **`imu_bridge`**: `vehicle_state_launch.py hardware:=false` starts only `vehicle_state_node`,
  on the simulator's IMU topics.
- **`gap_follow`**: `fused_speed`, `imu_understeer`, `imu_traction` and `imu_impact_stop`, each with
  its own launch flag, plus `imu`, `imu_all` and `imu_hardware`. All off by default. Every IMU
  failure gives the feature-off command. Conservative safety inputs: with fused speed on, TTC
  and the stale-odometry stop take the more cautious of wheel and fused speed.
- **`racerbot_launch`**: `map_course` takes `imu_all`, `imu_lap_turns` and `imu_hardware`, runs
  `summarize_run`, `imu_report` and `slam_report` after the launch (`analysis:=false` skips them),
  and maps at `mapping_max_speed` **3.5** by default (was empty, i.e. gap_follow.yaml's 5.0).
- **`pure_pursuit`** (`auto_map_race`): odometry-gap reconciliation for gyro lap turns; the minimum
  lap time is `max(4 s, 0.5 × previous lap)` (was a fixed 15 s).
- **Car 2 keeps:** `map_course imu:=false`, `vehicle_state_launch.py bno:=false`,
  `steering_damping:=false` (a literal, not car 1's `imu` default); runs in `data/racerbot_runs/`
  (`grip_replay.py` and the ported tests' run paths changed to match); car 2's four-state speed
  filter (car 1's fused-speed fallback tests pass against it unchanged).
- **Car 1's values, labelled as car 1's, features off:** impact threshold 33.73 m/s², traction slip
  0.246 / 0.123 m/s, understeer bands 0.75 / 0.85, simulated IMU noise and mount offsets.
- **Tests:** car 1's new map_course IMU tests now pass `imu:=true` explicitly (car 2's default is
  false), and `test_imu_flags_both_launches.py` expects car 2's per-launch `imu` defaults.
  `test_snapshot_params_node.py` finds the recorder's child with `pgrep -P`: car 2's Tegra kernel
  has no `/proc/<pid>/task/<pid>/children` (`CONFIG_PROC_CHILDREN` not set).

## 2026-10-29 — Port from car 1 (to `car1/main` `4bea6f2`): racing, Part A and B-1 (car 2)

Car 1's PRs #3 to #7 ([Racerbot-Car-1-Workspace](https://github.com/sfu-racerbot/Racerbot-Car-1-Workspace)),
ported feature by feature on branch `port-car1-part-b1` (`git diff 0265263 car1/main`,
applied in date order with `git apply --3way`, then merged by hand). Car 2's
differences are in `docs/car1-vs-car2.md`; `test_car2_hardware_config.py` gained two checks.

- **`gap_follow`**: the `max_speed:=` launch flag can raise the top speed up to 5.0 m/s.
  Gyro **steering damping** and **adaptive grip** (`gap_logic.py`, the `steering_damping:=` and
  `adaptive_grip:=` launch arguments). **Race defaults** (car 1, 2026-10-27): `max_speed`
  3.5 -> **5.0**, `min_speed` 1.429, `corner_speed` 2.143, `corner_speed_wide` 2.714,
  `narrow_corridor_speed` 3.571, `max_acceleration` 3.0 -> 5.0, `max_lateral_accel` 2.0 -> 2.5, `steering_damping_gain` 0.10,
  `enable_corner_setup` false. **Opponent awareness on by default** (`opponent_awareness:='true'`):
  follow hold, `FollowCapMemory` (`opponent_follow_memory_sec` 1.0), the 0.31 x 0.58 m outline,
  the narrow-section pass refusal and the alongside abort. **Never driven on car 2.**
- **Car 2 keeps:** `max_steering_angle` 0.349 and `arc_guard_max_correction` 0.1745; steering damping **off**
  (`enable_steering_damping: false`, `steering_damping:=false`) until the BNO085 is mounted
  and calibrated; `neural_racer`'s 0.349 wrapper (its `max_lateral_accel` stays 2.0, no longer paired).
- **`racerbot_launch`**: `opponent_awareness` argument, default `false`, in `map_course`,
  `auto_map_race_launch.py` and `autonomous_mapping_launch.py`. `slam_gyro.yaml` (3 m loop
  search with `gyro_odom:=true`). `map_course` keeps `imu:=false`.
- **`race_diagnostics`**: `auto_record`, started by every bringup (`record:=false` turns it off),
  records each algorithm run into `data/racerbot_runs/` (car 1: `~/.ros/racerbot_runs/`).
- **`pure_pursuit`**: `auto_map_race` closes a lap at its closest approach to the start
  (`close_at_closest_approach`); four LB deadman deny-path tests for `auto_map_race_node`.
- **`racerbot_sim`**: two controlled cars (`/car2`), `sim_race_launch.py` and the race referee
  (results in `data/racerbot_sim/races/`), team A as car 2, the interlock's 3 s discovery hold
  plus `interlock_clear_confirm_sec` 3 s starting blocked, `/test_only` drive chains and the
  conftest isolation guard, gym's yaw-zeroing response disabled.
- **`tools/`**: `eval_gap_multi.py` head-to-head score, `recognition.py`, gap_mirror parity,
  car 1's course as a track; `run_analysis` `slam_replay`, `slam_metrics`, `slam_bag`,
  `odom_tf_relay`, `weave.py`.
- **Docs**: gap-follow.md (race defaults, steering damping, adaptive grip, "Several cars at
  once"), ros-simulator.md, launchstart.md, run-diagnostics.md, glossary, git-setup.md
  Addition 6, car 1's plans under `docs/superpowers/`.

## 2026-10-28 — gap_follow other-car layer on by default; follow hold, memory and outline (car 1)

The other-car layer (`opponent_tracking.py`) now runs by default, with a 1 s follow hold, a 1 s follow memory, the measured 0.31 × 0.58 m outline and a narrow-section refusal. Simulator-validated only: **not yet driven on the car.** The numbers, the rejected designs and the first-run order are in `docs/gap-follow.md#several-cars-at-once`.

### gap_follow

- **Changed shipped default:** `enable_opponent_awareness` false → true (`config/gap_follow.yaml`). `gap_follow_launch.py`'s `opponent_awareness` argument now defaults to `'true'`. Off switch: `opponent_awareness:=false`. Anything other than `true` or `false` stops the launch. The node's own code default stays `False`, so a node started without the YAML behaves as before.
- **New: follow-cap memory:** `opponent_follow_memory_sec: 1.0`. The follow cap is held for 1 s after its car is lost. Speed only; `0.0` turns it off. The decision log can show `opponent mode=follow_memory`.
- **New: follow hold:** `opponent_stopped_release_sec: 1.0`. A car confirmed as moving stays followed for 1 s after it drops below 0.3 m/s, then becomes an ordinary obstacle. The hold never enables a pass.
- **Changed meaning: `opponent_radius`** (0.30 m) is now only the rear cutoff. The other car is the measured 0.31 × 0.58 m rectangle (`opponent_length`, `opponent_width`), placed from its visible face.
- **New: narrow-section refusal:** a pass is refused, or abandoned, when the room beside the other car is narrower than `car_width + 2 × opponent_passing_margin` (0.61 m shipped). The car follows instead.
- **Unchanged after the R4 margin sweep:** `opponent_passing_margin` 0.15 m and `opponent_pass_max_steering` 0.10 rad. The evidence is in the YAML comment above them.
- **Test functions per file** (`grep -c '^def test'`): `test_opponent_tracking.py` 95, `test_opponent_awareness_node.py` 23, `test_gap_mirror_parity.py` 10, `test_gap_follow_launch_steering_damping.py` 11.

### racerbot_launch

- `map_course`, `auto_map_race_launch.py` and `autonomous_mapping_launch.py` start `gap_follow` from the same YAML and turn the other-car layer off for their mapping laps, because mapping is always one car. Each takes an `opponent_awareness` argument that defaults to `false`; `opponent_awareness:=true` turns the layer on.

### Needs on-car validation

- The other-car layer has never run on the floor. Order: wheels off with both cars, then a slow two-car run at `max_speed:=1.0`, with a person holding LB on each controller. If a wall shows as `opponent mode=` with no other car moving, let go of LB, relaunch with `opponent_awareness:=false`, and report the run.

## 2026-10-27 — gap_follow race defaults (not yet driven on the car) (car 1)

Shipped defaults for a faster `gap_follow` that weaves less. Simulator-validated only: **not yet driven on the car.** The numbers, and how to go back, are in `docs/gap-follow.md#race-defaults-2026-10-27`.

### gap_follow

- **Changed shipped defaults** (`config/gap_follow.yaml`; the launch arguments follow):
  - `max_speed` 3.5 → 5.0. `min_speed` 1.0 → 1.429, `corner_speed` 1.5 → 2.143, `corner_speed_wide` 1.9 → 2.714, `narrow_corridor_speed` 2.5 → 3.571 (scaled by 5.0/3.5).
  - `max_acceleration` 3.0 → 5.0. This is the speed ramp, never braking.
  - `enable_steering_damping` false → true, and `steering_damping_gain` 0.03 → 0.10 s. The `steering_damping` launch argument now defaults to `true`, so a bare launch starts the IMU stack. Without a healthy IMU the term adds exactly zero.
  - `enable_corner_setup` true → false.
  - Unchanged: `enable_adaptive_grip` (still off), `max_lateral_accel` (2.5), `max_braking_decel` (3.0), the deadman, the time-to-collision brake and the clearance stops.
- **Live tuning:** `corner_speed` range 0.1–2.0 → 0.1–2.85 (2.0 × 5.0/3.5), so the shipped value sits inside the panel's range.
- **Comment fix:** the YAML header and `src/gap_follow/README.md` said `max_acceleration` is the braking the car assumes. That is `max_braking_decel`.
- **Tests:** `test_race_defaults.py` (new, 7 tests, runs unsourced) pins the table. The old-default tests that changed are listed in the commit message.

### racerbot_launch

- `map_course` and the other mapping launches read the same YAML. Unless `mapping_max_speed:=` is given, mapping laps now run at up to 5.0 m/s.

### Needs on-car validation

- All of the above. Order: wheels off, then the floor at `max_speed:=1.0`. Check the IMU with `ros2 topic echo /imu/status --once` before the first run with steering damping on.

## 2026-10-24 — Gyro odometry for SLAM; every mapping run recorded and explained (car 1)

For the first IMU mapping test (A/B, `docs/launchstart.md#testing-the-imu-in-mapping-ab`).
Built and checked off the car: **not yet driven on.**

### imu_bridge

- **Gyro odometry: new `/odom/imu`** (`nav_msgs/Odometry`, frame `odom_imu`),
  always published by `vehicle_state_node`. `vesc_to_odom`'s distance (its
  own pose change along its previous heading, so identical to `/odom`'s) with
  the heading from a gyro: BNO085 first, then the VESC's, then -- when neither
  is usable, a step spans a gyro gap, or the gyros disagree -- `vesc_to_odom`'s
  own heading change, which makes the fallback exactly `/odom`.
- **New `publish_odom_tf`** (default **false**): also publish `odom_imu ->
  odom`, chosen so `odom_imu -> base_link` is the gyro pose. `vesc_to_odom`
  keeps `odom -> base_link`; bringup is untouched. **Interlock:** the node
  watches `/tf` and stops that transform for good the moment anything else
  gives `odom` a parent (logged every 5 s).
- New knobs in `vehicle_state.yaml`: `heading_sources` (`['bno', 'vesc']`;
  `['none']` = steering model), `max_gyro_gap`, `max_heading_extrapolation`,
  `imu_odom_topic`, `imu_odom_frame`, `publish_odom_tf`, `odom_frame`,
  `base_frame`. `check_frames` refuses an `imu_odom_frame` that would loop or
  collide with `map`.
- `vehicle_state_launch.py publish_odom_tf:=`.
- Review fixes: `steering_topic:=/odom` is now refused; detecting a running
  BNO bridge no longer mistakes an editor with the file open for one;
  `bno:=1` means true. `wrap_angle(-pi)` returned `-pi` against its own
  `(-pi, pi]` contract (caught by a new test).
- Tests: `test_gyro_odometry.py` (46). 292 in the package; every new test was
  seen to fail against deliberately broken code.
- Checked on an isolated domain: a fake car on a circle through the real node
  (tf2 chain = `/odom/imu` to 1e-15, heading from the gyro not the model, the
  interlock stopped the transform one message after a fake `map -> odom`); and
  parked with the real LiDAR, real BNO and real `slam_toolbox` on `odom_imu`
  (map built, `map -> base_link` resolved, 0.009 deg of gyro drift in 45 s).

### racerbot_launch

- **`map_course gyro_odom:=true`** (default false): SLAM's `odom_frame`
  becomes `odom_imu` and `vehicle_state` publishes the transform, always
  together (`gyro_odom_settings`); refuses with `imu:=false`. `gap_follow`
  and the lap counter are unchanged (lap turning stays in `odom`).
- **`map_course` records a bag by default** (`record_bag:=true`).
- `slam_launch.py`: new `slam_odom_frame:=` (default `odom`).

### race_diagnostics

- `record_run.py` bags `/odom/imu`, `/pose`, `/slam_toolbox/graph_visualization`,
  `/map_metadata`, `/rosout`, `/diagnostics`, `/drive_intent`, `/initialpose`.
- **New `<run>/metadata/`**: git HEAD, branch, status and full uncommitted
  diff of `racerbot-ws` and `~/imu-calibration`; copies of `car.yaml` and the
  calibration JSONs; and **`snapshot_params`** (new executable, read-only:
  `list_parameters`/`get_parameters` only) writing every node's parameters
  15 s in, plus any node that appears in the next 2 minutes. A metadata
  failure is written down, never stops a run.

### tools/run_analysis

- **New `imu_report.py <run>`**: turn rate from `/odom` (steering model), the
  VESC gyro, `/odom/imu` and LiDAR scan matching against the BNO gyro; steering
  lag and turning gain fitted against the gyro and against scan matching;
  heading correction SLAM applied on top of `/odom` and `/odom/imu`. Ran on the
  car on a real (parked) bag in 13 s including scan matching. Tests:
  `tests/test_imu_report.py` (the bag round trip runs sourced).

### imu-calibration (`~/imu-calibration`, not committed)

- BNO085 `rpy_deg` `[90, 0, 90]` -> `[92.44, 5.22, 90.11]`: roll and pitch
  from 10 s parked on a level floor (gravity in car axes was -0.41 / -0.89 /
  9.71 m/s^2, now 0.00 / 0.00 / 9.76). Yaw not measured: forward-push check is
  step 1 of the A/B.

## 2026-10-24 — imu_bridge: fused speed and measured steering; IMU in `map_course` (car 1)

### imu_bridge

- **New node `vehicle_state_node`**, support code (publishes no drive topic):
  - **`/odom/fused`** (`nav_msgs/Odometry`): `/odom` with the forward speed
    replaced by a Kalman fusion of the wheel speed and the BNO085's forward
    accelerometer (lever arm corrected for its front-axle mount). Wheel speeds
    the filter can't explain are skipped as slip for up to 0.5 s. **Always
    within `max_divergence` (0.3 m/s) of the wheel speed**, and exactly the
    wheel speed when the accelerometer is missing, stale or mounted wrong.
    One message per `/odom`, so it goes silent with `/odom`.
  - **`/steering/measured`** (`sensor_msgs/JointState`, joint `steering`,
    rad, + left, 50 Hz): `atan(wheelbase × yaw rate / speed)`, yaw rate the
    average of both gyros. `NaN` below 0.3 m/s, with no usable gyro, or when
    the gyros steadily disagree by > 0.15 rad/s.
  - Math in `imu_bridge/vehicle_state.py` (no rclpy); every knob in
    `config/vehicle_state.yaml`. `check_output_topics` refuses output names
    that look like drive topics or equal `/odom`.
- **New `vehicle_state_launch.py`**: car 1's whole IMU side in one launch.
  It starts imu-calibration's `tools/bno_i2c_bridge.py --pty /tmp/bno085
  --no-dyncal` (car 1's BNO085 is on the Jetson's I2C bus 7), or uses one
  already running, then `imu_bridge_node` and `vehicle_state_node`.
  `bno:=false` for the VESC IMU only.
- `imu_bridge_node` **restarts its BNO driver after 2 s without samples**:
  racer_imu's driver gave up for good when the bridge's port didn't exist yet.
- Tests: `test_vehicle_state.py` and `test_vehicle_state_config.py` (232 in
  the package, no ROS needed). Every new test was seen to fail against
  deliberately broken code: 40 breaks in the estimator, 12 in the wiring, the
  topic check and the YAML.
- Checked: a static topic check on an isolated domain (fake car on a circle:
  speed exact, angle = closed form), and the launch against the real BNO085
  on the bench (250 Hz, gravity check passed). **Not yet driven on.** The BNO
  read −0.39 m/s² forward and −0.89 sideways at rest (about 2° pitch, 5° roll,
  from the bench or the nominal mount angles): redo its mount step on a level
  floor.

### racerbot_launch

- **`map_course` runs the IMU side by default** (`imu:=true`). New
  **`fused_speed:=true`** (default **false**) gives `gap_follow`
  `odom_topic:=/odom/fused` for TTC braking, its acceleration ramp and its
  stale-odometry stop; it refuses to start with `imu:=false`. SLAM, the
  transforms and `auto_map_race_node` stay on `/odom`. The `map_course`
  wrapper adds `imu:=false` in the simulator. Tests: `test_map_course_imu.py`
  (needs ROS sourced) and two in `test_map_course.py`.
- `test_car1_hardware_config.py`: four new checks guard car 1's I2C BNO085
  setup against a port from car 2 (`docs/car1-vs-car2.md` has the new row).

### race_diagnostics

- `record_run.py` bags `/odom/fused` and `/steering/measured` too.

### imu-calibration (`~/imu-calibration`, separate repo, not committed)

- `config/car.yaml`: car 1's `wheelbase` 0.36 and `speed_to_erpm_gain`
  −4040; the BNO's `position` x 0.18 (front axle). The VESC entry is marked
  as still car 2's. Two of that repo's tests,
  `test_rezero_at_stops_beats_fixed_bias` and
  `test_lidar_heading_calibrates_gyro_without_stopping`, fail with car 1's
  `car.yaml` and pass with the committed one. The first was bisected to the
  BNO `rpy_deg: [90, 0, 90]` line from 2026-10-23, not to these edits. Not
  investigated further.

## 2026-10-24 — Port from car 1 (to `car1/main` `0265263`); branch cleanup (car 2)

Everything car 1 ([Racerbot-Car-1-Workspace](https://github.com/sfu-racerbot/Racerbot-Car-1-Workspace))
built since it took car 2's `38c35a0`, as a patch (`git diff 0cd347f car1/main`,
`git apply --3way`; the repos share no history), with car 2's hardware kept.
Car 1's own entries in its `CHANGELOG.md` (2026-10-23 and 2026-10-24) have the
detail and its measurements. **Nothing below has been driven on car 2.**

### New on car 2

- **`imu_bridge`**: car 1's extension of PR #2's package (merged here the
  same day, `6dec009`): `/imu/status`, the BNO restart watchdog, and `vehicle_state_node` (`/odom/fused`,
  `/steering/measured`, gyro odometry `/odom/imu` + optional `odom_imu -> odom`).
  Support code, publishes no drive topic.
- **`neural_racer`** (new package, driving code, shadow mode by default) and
  `tools/neural_racer/` (FIR training stack; its tests need `torch`, which the
  car doesn't have). `docs/superpowers/specs/2026-10-23-neural-racer-plan.md`.
- **`gap_follow_launch.py max_speed:=`** (`gap_follow/launch_speed.py`), and
  `gap_follow` no longer claims the mux stops the car when `/drive` goes quiet.
- **`map_course`**: `imu:=`, `fused_speed:=`, `gyro_odom:=`; `record_bag:=true`
  by default. `slam_launch.py slam_odom_frame:=`.
- **`race_diagnostics`**: more bagged topics (IMU, SLAM pose graph, `/rosout`,
  `/drive_intent` ...), and `<run>/metadata/` (git state, IMU calibration
  copies, `snapshot_params`).
- `tools/run_analysis/imu_report.py`.
- **Bringup**: the dead `ackermann_cmd_out` remap is gone from all three
  `*_bringup_launch.py`, guarded by `racerbot_launch/test/test_drive_path_wiring.py`.
  `racerbot_sim` follows.
- `optimize_raceline.py --max-steering-angle` defaults to the planner's 0.30.
- **`racerbot_doctor`**: car 1's generic checks only. The joystick layer now
  checks `event*` as well as `js*` (`joy_node` reads `event*`; a user outside
  `input` got a silent `/joy` on car 1), a new *Drive path (teleop)* section
  follows `/joy` -> `/teleop` -> `/ackermann_cmd` -> `/commands/motor/speed`
  with LB-held and non-zero-motor counts, and `/odom` silent before the first
  servo command is `INFO`. Car 2's Ethernet LiDAR and RealSense checks are
  unchanged. New test `test_lb_button_is_the_teleop_deadman` (car 1's live LB
  test took the button index from `car.py` itself). 158 tests.
- Docs: `docs/known-issues.md`, launchstart's two-car first run and IMU A/B,
  and car 1's doc fixes (architecture, ros-simulator, racing-autonomy,
  troubleshooting's `input` group entry, ...).

### Kept as car 2's (`docs/car1-vs-car2.md`, new)

- Ethernet LiDAR, RealSense, `rb2` dashboard, calibration, steering limits,
  odometry gain, VESC udev rule, doctor LiDAR/camera ladders.
- **IMU off by default**: car 2 has no BNO085 yet and no `~/imu-calibration`
  (without it `imu_bridge_node` raises). `map_course imu:=false` and
  `vehicle_state_launch.py bno:=false` here; car 1 ships both `true`.
  `test_map_course_imu.py`'s default test now asserts `false`, and the tests
  that turn on `fused_speed`/`gyro_odom` pass `imu:=true` explicitly.
- **`neural_racer`'s wrapper `max_steering_angle` 0.349** (car 1: 0.33), as its
  own `test_wrapper_values_match_gap_follow` demands; `test_steering_clipped`
  now takes its expected cap from the config instead of a literal 0.33.
- New guard test `racerbot_launch/test/test_car2_hardware_config.py` (12
  tests, each seen to fail against car 1's version of the file it guards).

### Repo housekeeping

- Remote `car1` added. Every extra branch deleted, local and on GitHub, after
  checking each one's commits were already in `main`; the five worktrees
  under `.claude/worktrees/` and `.oc-worktrees/` removed. The one uncommitted
  change found (`wd-migration`: `docs/sim-validation.md`'s dashboard log line)
  is in this commit.

## 2026-10-23 — Car 1: third port from car 2 (to `b3ad3b9`) (car 1)

### race_diagnostics

- `record_run.py` bags **`/sensors/imu/raw`** (the VESC's IMU) by default, so
  recorded runs can show what the gyro would do for odometry and SLAM. Nothing
  drives on it. Ported from car 2's `b3ad3b9`; no car 1 difference involved.

## 2026-10-23 — gap_follow: `max_speed:=` for one run; car 1 + car 2 test plan (car 1)

### gap_follow

- **New launch argument `max_speed:=<m/s>`** on `gap_follow_launch.py`, e.g.
  `max_speed:=1.0` for a first floor run. It only lowers the speed: above
  `gap_follow.yaml`'s `max_speed`, zero, negative, `nan`/`inf` or not a number
  is refused and nothing starts. `min_speed`, `corner_speed` and
  `corner_speed_wide` are lowered to it when they are above it, because the
  node refuses to start otherwise. Empty (the default) changes nothing. Logic
  in `gap_follow/launch_speed.py` (no ROS), tests in
  `test/test_launch_speed.py`, including a real node that never commands above
  the cap and still stops on LB release. Checked with a real launch on a test
  domain: parameters as expected, out-of-range values refused.
- `docs/launchstart.md`: a step-by-step first run with car 1 and car 2
  together (separate ROS graphs, wheels off, then low speed in open space).

### Simulator, car 1's config with opponent awareness (2026-10-23)

`tools/f1tenth_sim/eval_gap_multi.py`, 2 cars, 5 tracks, 4 seeds each way:

- Leader 1.8, follower 3.5 m/s: **40/40, no wall or car-car contact**
  (closest 2.27 m), the same as car 2's published result.
- Leader 0.8, follower 1.0 m/s, corner and minimum speeds lowered as
  `max_speed:=` does: **no contact anywhere except `narrow_1p2`** (1.2 m wide),
  where 1–3 of 8 runs each way touched a wall. Not opponent awareness: with it
  off the rate is the same, and one car alone touched once in 8 reverse runs.
  Car 2's 0.349 rad steering limit does a little better there (1 of 8). The
  big tracks' "unfinished" runs were the 90 s limit at 0.8 m/s, not the car.
  **Open question:** gap_follow at walking pace in a 1.2 m corridor.

## 2026-10-22 — Car 1: second port from car 2 (to `38c35a0`) (car 1)

A per-file three-way merge of car 2's `38c35a0` onto car 1, against car 2's
`7ec6ae6` (what the 2026-10-11 port took). The last three car 2 commits
(2026-10-23) make `map_course` refuse to start without `bringup_launch.py`
already running, instead of starting a second copy of the drivers that
fights the first over the VESC and LiDAR. The three sections directly below
this one were written in car 2's workspace; "this car" there means car 2.
Explicitly requested; car 2 is still not an upstream.

Taken from car 2: gap_follow's corridor rework and opponent awareness (off by
default), the pluggable steering laws (pure pursuit stays the default),
`map_course` one-command mapping and saved-map racing without RViz, the
calibration wizard's circle step and overrides, simulator track import and
`tools/run_analysis`, and their docs and tests.

**Not** taken — car 2's steering calibration (commit `d7456e7`):
`vesc.yaml` (`-0.78`/`0.5904`, `servo_max 0.95`) and `joy_teleop.yaml`
(full stick 0.436) are untouched. Car 1 keeps `-0.83`/`0.366`,
`0.05`–`0.75` and full stick 0.38.

**Behaviour change — car 1's autonomy steers harder.** Car 2 raised its limits
from its own circles; car 1 now does the same from **its own** 2026-10-21
circles (0.388 / 0.401 rad reached at the 0.38 rad full stick):

- `max_steering_angle` **0.26 → 0.33** rad in `gap_follow.yaml` and
  `pure_pursuit.yaml` (minimum radius 1.35 → 1.05 m).
- `profile_max_steering_angle` **0.26 → 0.30** rad in `auto_map_race.yaml`
  (1.35 → 1.16 m), below the controller as car 2's new
  `test_steering_limits_fit_servo.py` requires.
- `odom_calibration.yaml` `planner_max_steering_rad` 0.26 → 0.33.
- `gap_follow.yaml` `arc_guard_max_correction` 0.1745 → **0.165**. It must be
  at most half of `max_steering_angle`; car 2's value is half of *its* 0.349,
  and with car 1's 0.33 `gap_follow_node` refused to start.
- **Not yet validated on car 1:** wheels off the ground, then low speed.

Test fixed, not loosened: `test_arc_guard_blocked_fallback_reaches_the_guard`
measured the gap's request under the shipped steering limit, which car 1's
0.33 clips (the scene's gap sits at 20°), and its "freest moves" precondition
was met by steering slew from the previous command, not by the guard. It now
uses its own 0.5 rad limit and lets the command settle before reading each
mode; seen to fail with either fallback branch broken.

Known gaps:

- Both simulators' vehicle models now carry **car 2's** measured servo map and
  full-lock limits (+0.509 / −0.448 rad); before this port they carried car 2's
  older ones. They have never modelled car 1's steering. Car 1's controllers
  cap at 0.33 rad, inside both, so sim results are not limited by it, but a
  sim run is not evidence about car 1's linkage.
- Car 2's calibration-wizard and steering-curve tests use car 2's recorded
  sessions as fixtures; they test the maths, not car 1's values.

## 2026-10-22 — gap_follow opponent awareness; one-command mapping; launch cheat sheet

All of it is **simulator-validated only**. Bring it up wheels-off first, then at
low speed ([docs/gap-follow.md](docs/gap-follow.md#validation)).

### gap_follow

- **Opponent awareness** (`enable_opponent_awareness`, **off by default**;
  `gap_follow_launch.py opponent_awareness:=true`). New
  `gap_follow/opponent_tracking.py`, no ROS needed:
  - it finds free-standing, car-sized clusters and tracks them against this
    car's dead-reckoned motion (the steering modelled as the servo follows it);
  - behind a moving car it caps speed to `(gap − 0.5 m) / 1.0 s`;
  - it passes only on a straight, and only with 0.15 m of extra room around
    where the other car will be over the next 0.8 s.

  Safety checks still read the real scan. With it off, the commands are
  identical. New `opponent_*` parameters are all commented in
  `config/gap_follow.yaml`.
- Simulator, leader 1.8 m/s and the others 3.5 m/s, both directions:

  | | Layer on | Layer off |
  |---|---|---|
  | Two cars | 40/40 | 34/40 |
  | Three cars | 24/24 | 15/24 |
  | One car | 111/132 | 108/132 |

  There was no contact in any run with it on. It follows rather than
  overtakes on every track tried.

### racerbot_launch / pure_pursuit

- **`ros2 run racerbot_launch map_course`** (with `bringup_launch.py` already
  running; it never starts the drivers and refuses without them): `gap_follow` drives 3 laps, then
  the run saves the map, pose graph, racing line and `start_pose.yaml`, shuts
  down and prints the race commands. It is `auto_map_race_node` in the new
  `finish_after_mapping` mode, with `map_course_launch.py`.
- **`race_launch.py run_dir:=<dir> [steering_law:=...]`**: races a saved run.
  The new `seed_start_pose` node seeds the particle filter where mapping
  stopped the car, so no RViz is needed. `pure_pursuit` only starts once the
  filter has taken that pose.
- `localize_run_launch.py standalone:=true` publishes the filter's TF and
  `/map` when no SLAM is running.
- `tools/racerbot_sim/run_map_course_validation.py` runs the whole flow end to
  end over the simulator. On `indoor_wide`, mapping passed every run. Pure
  pursuit, LQR and MPC each raced 128–142 m with no contact. Stanley once
  swerved around a false "opponent" (a scan/map mismatch) and brushed a wall;
  that is the existing `pure_pursuit` overtake logic.
- `localize_run_launch.py standalone:=true` starts the particle filter 4 s
  after `map_server`. Started together, the filter got an empty map and
  crashed (1 race start in 8 in simulation).

### docs

- New [docs/launchstart.md](docs/launchstart.md): every mode as one
  copy-paste command.

## 2026-10-19 — gap_follow corridor rework; Stanley, LQR and MPC made usable

Both changes are **simulator-validated only**. Bring them up wheels-off first,
then at low speed ([docs/gap-follow.md](docs/gap-follow.md#validation),
[docs/steering-laws.md](docs/steering-laws.md#safety)).

### gap_follow

- **Swept-path clearance** (`enable_swept_clearance`, on): the braking speed
  ceiling uses how far the body can drive along its arc, not the nearest
  return in the ±30° cone (which read hallway side walls as obstacles ahead).
- **Arc guard** (`enable_arc_guard`, on): if the requested steering would
  sweep the body into something, use the nearest clear steering angle, at
  most `arc_guard_max_correction` (0.1745 rad) away.
- **Corner setup** (`enable_corner_setup`, on): move toward the outside wall
  before a corridor turn, so the car turns in late.
- **`max_lateral_accel` 1.0 → 2.0 m/s²** — simulator only, not yet
  validated on the floor.
- New parameters (all documented in `config/gap_follow.yaml`); startup
  refuses arc-guard/corner-setup authority above half of `max_steering_angle`.
- Simulator, 5 indoor layouts × 2 directions × 6 seeds: 36/60 passed with 24
  wall-contact runs → 60/60, none; `asb_10000` lap 24.6 → 18.9 s
  (`docs/gap-follow-sim-results.json`).
- Tools: `tools/f1tenth_sim/gap_mirror.py` (the simulator's copy of the
  per-scan pipeline, reads the YAML, held to the node to 1e-6 by
  `test_gap_mirror_parity.py`), `sweep_gap.py`, and `trace_gap.py` rebuilt on
  it. `run_validation.py`'s stale `gap_command` was replaced by it.

### pure_pursuit steering laws

- **Stanley formula corrected** (a change to spec 02): the separate
  `+atan(L·κ)` feedforward is gone (the front-axle heading error already
  carries it, so it was counted twice and held the car inside every bend),
  and the front axle is steered to the offset a rear-axle racing line implies.
  Spec tests 6/7 now check the kinematic answer, `atan(L/R)` on a circle.
- **New parameters:** `stanley.delay_compensation`, `lqr.delay_compensation`,
  `mpc.delay_compensation` (predict the pose ~0.1 s ahead before steering),
  `stanley.steering_time_constant`, `lqr.steering_time_constant` (output
  low-pass against localisation jitter).
- **Retuned defaults:** Stanley gain 5.0, softening 1.0; MPC `q_lateral` 4.0;
  plus the values above. Dataclasses, YAML and node defaults all agree
  (tested).
- MPC's returned plan is projected onto the exact angle and rate limits.
- The node logs `steering law: <name> <params>` at startup.
- Review fixes: MPC miss latch read a non-existent attribute; live lookahead
  and steering-rate tunes did not reach the law; `/drive_intent` could run the
  MPC solver; MPC's condensed dynamics were wrong at varying speed; the bound
  check was tighter than OSQP's accuracy.
- `tools/f1tenth_sim/run_validation.py` reads its limits from
  `pure_pursuit.yaml` (it had a stale 0.26 rad steering limit);
  `tools/f1tenth_sim/law_sweep.py` runs comparisons in parallel.
- **osqp 1.1.3 installed** on the car (`pip install --user
  --break-system-packages osqp==1.1.3`). MPC benchmark G0 passed: p99.9
  3.5 ms against an 8 ms deadline under load
  (`docs/mpc-benchmark-2026-10-19.json`).
- **Judging (seeds 12345–12349): Stanley, LQR and MPC all PROMOTE**, 15/15
  runs each, no contact, every margin under 5%
  (`docs/tracking-law-comparison.json`). This supersedes the REJECTs in the
  entry below. Pure pursuit stays the default.

## 2026-10-19 — Pluggable steering laws for the race controller

`pure_pursuit_node` can now steer with a choice of tracking law —
`pure_pursuit` (today's, the default), `stanley`, `lqr`, or `mpc` —
selected at launch with `steering_law`, without changing anything else the
node does. Every safety mechanism (LB deadman, pose-stale/frozen and
cross-track watchdogs, off-line recovery, opponent overtaking, the reactive
LiDAR net, steering slew and curvature speed cap) applies to every law,
because the law is swapped in *between* them rather than beside them. The
laws output steering only; speed stays with the profile and the node's caps.

### Behaviour changes

- **New parameter `steering_law`** (default `pure_pursuit`, launch-time only)
  plus per-law `stanley.*`, `lqr.*`, `mpc.*` gains and
  `tracking_curvature_smoothing`. All are refused at runtime (the law is built
  once at startup), and none are live-tunable from the dashboard. The launch
  file passes `steering_law:=...` through.
- **New failure states** in the decision log and `race_diagnostics`:
  `steering_law_failed` (a law that cannot produce a trustworthy command stops
  the car), `mpc_fallback` (a single-tick pure-pursuit fallback on an MPC miss),
  and `mpc_miss_latched` (MPC gave up after `max_consecutive_misses`; cleared
  by releasing LB).
- **`/drive_intent`** re-runs the *active* law (replays the MPC solver's
  predicted sequence rather than re-solving).

### Code

- `pure_pursuit/racing_math.py`: `estimate_signed_path_curvature`,
  `project_onto_path`, `interpolate_along` (all ROS-free, all unit-tested).
- `pure_pursuit/tracking_laws.py` (new, ROS-free): the `TrackingLaw` seam,
  `PurePursuitLaw` (today's steering moved unchanged, verified by a
  change-detector test against the pre-refactor computation), `StanleyLaw`,
  `LqrLaw` + `LqrGainTable`, `MpcLaw` + `MissPolicy`, and `make_law`.
- `tools/f1tenth_sim/run_validation.py`: `PathFollower` steers through the
  pluggable law; `--steering-law`, `--law-param`, and `--compare` run a
  candidate against pure pursuit over the same tracks × seeds. Refactor proof:
  identical `pure_solo` metrics before/after. The promotion rule is pure
  Python in `tools/f1tenth_sim/law_compare.py`, tested in
  `tools/f1tenth_sim/tests/` (`python3 -m pytest tools/f1tenth_sim/tests/ -v`).
- `tools/mpc_benchmark/benchmark_mpc.py` (new): the spec 04 G0 solve-time
  benchmark, ready for the osqp install decision.

### Judging results (spec 01)

Both `stanley` and `lqr` **REJECT** at the shipped starting gains on the
judging seeds (`docs/tracking-law-comparison.json`, command and analysis in
`docs/sim-validation.md`). Neither ships; pure pursuit remains the default and
the baseline. MPC is gated on spec 04 G0 (the osqp install decision and a
Jetson benchmark) before it can be judged. Specs:
`docs/superpowers/specs/2026-09-27-tracking-*.md`.

## 2026-10-11 — Car 1: port car 2's workspace, dashboard as `rb1` (car 1)

Every section below this one was written in **car 2's** workspace
(sfu-racerbot/Racerbot-Car-2-Workspace) and arrived here in one port: a
three-way merge of car 2's `7ec6ae6` onto car 1, against car 2's `e16bda6`
(the last commit the two repos shared in content). Car 2 is still not an
upstream; this was a one-off, explicitly requested sync. "This car" in the
entries below means car 2.

Car 1's hardware differences were kept:

- **LiDAR:** USB-serial Hokuyo UST-30LX at `/dev/sensors/hokuyo`
  (`sensors.yaml` unchanged), not car 2's Ethernet UST-10LX.
- **Camera:** UVC webcam on `/dev/video0`; **no RealSense**. The
  `realsense-ros` submodule, `realsense_camera_launch.py` and
  `docs/realsense-camera.md` were not brought over. New
  `racerbot_launch/launch/webcam_launch.py` starts `usb_cam_stream` with car
  1's settings; `dashboard_test_launch.py` uses it.
- **VESC:** car 1's `3650.0` speed gain, `-1.1135`/`0.4` servo mapping and
  `0.05`–`0.75` servo range. Committed just before the port.
- **Odometry sign — behaviour change in how, not what.** Car 1 used to
  negate speed inside `vesc_to_odom.cpp`; car 2 negates
  `vesc_to_odom_node`'s `speed_to_erpm_gain` in `vesc.yaml` instead. The
  merge would have kept *both*, cancelling out and running `/odom`
  backwards. Now `vesc_to_odom.cpp` is upstream again and
  `vesc_to_odom_node` gets `speed_to_erpm_gain: -3650.0`. Same arithmetic
  as before. **Verify on the car:** drive forward and check
  `/odom` `twist.linear.x` is positive.

Car 1 takes on car 2's geometry (team decision, not measured on car 1):

- `wheelbase` **0.25 → 0.36** (`vesc.yaml`, controllers), LiDAR
  `base_link`→`laser` **0.27 → 0.26** in every bringup.
  **TODO(verify on car 1):** tape-measure both;
  `docs/hardware-reference.md#physical-dimensions-used-in-config` lists
  every file to change together.

Web dashboard:

- `src/web_dashboard` and `src/usb_cam_stream` are now the
  `src/web_dashboards` submodule (sfu-racerbot/web-dashboards); the old
  in-tree packages are gone.
- Car 1 is **`rb1`** on https://dashboard.sfuracerbot.ca. Its settings:
  `racerbot_launch/config/web_dashboard_rb1.yaml` (renamed from car 2's
  `_rb2`, camera switched to `device: /dev/video0`), checked by
  `racerbot_launch/test/test_web_dashboard_rb1_config.py`.

Known gaps:

- `racerbot_doctor`'s LiDAR and camera checks still describe car 2's
  hardware and will report false failures on car 1 (flagged in its README).
- `odom_calibration.yaml`'s fallbacks were set to car 1's values; any
  calibration from car 2's sessions does not apply to car 1.
- Racing lines and odom calibration from before this port were made under
  the old 0.25 m wheelbase and 0.27 m LiDAR offset — re-record/re-run.

## 2026-09-27 — The dashboard moves to sfu-racerbot/web-dashboards

`web_dashboard` and `usb_cam_stream` moved, with their git history
(`git subtree split` here, `git subtree add` there), into
**sfu-racerbot/web-dashboards** under `car/ros/`. That repo now holds the
site and everything a team needs on its car; this workspace consumes it as
the git submodule **`src/web_dashboards`** and keeps only car 2's settings.
Package names, `ros2 run` and `ros2 launch` commands are unchanged.

### Behaviour changes

- **Start the dashboard with `ros2 launch racerbot_launch dashboard_launch.py`.**
  The package now ships generic defaults, so a bare
  `ros2 launch web_dashboard web_dashboard_launch.py` allows **no** site
  (the site shows CAR OFFLINE), tunes and stops nothing, and lists no maps.
  Car 2's values are in the new **`racerbot_launch/config/web_dashboard_rb2.yaml`**,
  passed as `car_config:=`: `allowed_origins`, `laser_offset_x: 0.26`,
  `tuning_nodes`/`tuning_config_files`, `killable_nodes`, `map_roots`, and
  the RealSense stream's `image_topic`/`passthrough`. Values unchanged from
  before. `realsense_camera_launch.py`, `dashboard_test_launch.py` and
  `racerbot_sim`'s `dashboard:=true` use it.
- **The car serves no pages.** The old frontend (`web/`) and its tests were
  deleted — the site's `apps/simple` replaced them. `serve_static` defaults
  to false and is ignored (with a warning) if set; `http://<car-ip>:8080/`
  answers 404. Open https://dashboard.sfuracerbot.ca.
- **`drive_intent` is now optional for the dashboard** (it stays in this
  workspace): without it, nothing subscribes to `/drive_intent` and the
  node logs `drive intent: OFF` once.
- **`remote_check` takes `--site https://dashboard.sfuracerbot.ca --car rb2`.**
- **foxglove_bridge's config, launch and safety test moved into
  `web_dashboard`** (`ros2 launch web_dashboard foxglove_bridge_launch.py`);
  client publishing stays **off**. `racerbot_launch/launch/foxglove_bridge_launch.py`
  is now a **temporary forwarder**, kept with `tools/systemd/` only so the
  installed `foxglove-bridge` unit survives a reboot; both go once the unit is
  reinstalled from `src/web_dashboards/car/systemd/` (`docs/web-dashboard.md`).
- `usb_cam_stream`'s `realsense_stream_launch.py`/`realsense_stream.yaml`
  are gone (car-2 config, now in the rb2 YAML).
- `tools/web_dashboard/` moved to the submodule's `car/tools/`.
- Later the same day, after `foxglove-bridge.service` was reinstalled from
  the submodule and the site's `/rb2/check` passed every hop: the forwarder
  `racerbot_launch/launch/foxglove_bridge_launch.py` and `tools/systemd/`
  were **removed**. `ros2 launch web_dashboard foxglove_bridge_launch.py` is
  the bridge's launch. `racerbot_launch`'s test now fails if a bridge launch
  or config reappears in it.

### Tests

- New `racerbot_launch/test/test_web_dashboard_rb2_config.py`: every rb2 key
  is a parameter the node declares; `laser_offset_x` equals every bringup's
  `base_link`→`laser` x; the site origin equals the site's own
  `PUBLIC_ORIGIN`; no stoppable process or map folder would be silently
  dropped. Replaces `test_foxglove_bridge_config.py`, which moved with the
  bridge config.
- `gap_follow`/`pure_pursuit` `test_*_live_tuning.py`: the dashboard's
  `tuning.py` is imported from the submodule, and each node's **live**
  config now round-trips through its YAML writer — this workspace's half of
  the `live_tunable_spec` contract (the dashboard repo round-trips a snapshot).
- **Run ROS tests on an isolated domain** (`ROS_DOMAIN_ID=79
  ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST`, now in `CLAUDE.md`):
  `gap_follow`'s node tests published to the real `/drive`. Found the hard way
  while taking baseline counts for this move, with bringup up and the
  battery detached.
- **`gap_follow`'s node tests no longer publish to the real `/drive`.** Every
  `rclpy.init` in `src/gap_follow/test/` ends with `TEST_ONLY_DRIVE`
  (`-p drive_topic:=/test_only/drive`), as `pure_pursuit`'s already did.
  It must be **last**: measured on Jazzy, once any `-p` precedes
  `--params-file`, the YAML's node-keyed values beat every `-p`, so a
  remap placed first left `test_packaged_config_plus_mapping_overrides_actually_starts`
  on `/drive`. `test_no_test_here_builds_a_node_on_the_real_drive` checks
  every call (by AST), each fixture asserts its publisher's topic, and
  `test_test_only_drive_must_come_after_the_params_file` pins the ordering
  rule. The isolated domain stays: the tests still publish latched topics.

## 2026-09-27 (later) — Diagnosing the remote site from the car

The site could not connect although every service on the car was healthy.
Checked from the car: **rb2-bridge-origin.sfuracerbot.ca had no DNS record**
(NXDOMAIN on 1.1.1.1) although the tunnel routed it. Every hostname also
shows non-browser clients a Cloudflare bot challenge; this entry first
blamed that for the failure, which was **wrong** — the site's Worker got
HTTP 101 from the dashboard through the same zone. The site's check also
reports the bridge as 502 because it probes it with a plain request, which
foxglove_bridge hangs up on; a WebSocket upgrade with its subprotocol gets
101.

### web_dashboard

- **New `ros2 run web_dashboard remote_check`** (`remote_check.py`): local
  services, a relay handshake as the site makes it, tunnel routes from
  cloudflared's journal, public DNS, how the Cloudflare edge answers
  (Access vs tunnel down vs *unprotected*; a challenge is a warning), and the site
  connections that reached the dashboard. Read-only; prints a fix per
  failure. Verdicts tested in `test_remote_check.py` (mutation-checked).
- **The dashboard logs every connection open and close**, all roles, with
  user, address, duration and close code. Before, direct connections were
  not logged at all.
- Needs rebuilding: new entry point (`colcon build --packages-select
  web_dashboard`).

## 2026-09-27 — foxglove_bridge: client publishing switched off (safety fix)

**foxglove_bridge 3.5.0 does not enforce `client_topic_whitelist`.** The
2026-09-26 config relied on it to allow only `/initialpose`. Tested on an
isolated copy of the bridge (ROS domain 79, its own port, this YAML,
nothing connected to the car):

- with `clientPublish` on, a client advertised `/drive`, published one
  zero-speed message, and `ros2 topic echo /drive` **received it**;
- with `clientPublish` removed from `capabilities`, the bridge answered
  `Server does not support clientPublish capability` and nothing arrived.

A `/drive` published from a browser goes straight to `ackermann_mux` and
skips every driving node's LB deadman. So:

### racerbot_launch

- `config/foxglove_bridge.yaml`: **`clientPublish` removed from
  `capabilities`**. Nothing can be published through the bridge.
  `client_topic_whitelist` stays as a second layer for a future version that
  enforces it; it is not what protects the car.
- `test/test_foxglove_bridge_config.py`: the test that asserted
  `clientPublish` was **on** now asserts it is **off**, citing the
  measurement above. Seen to fail with `clientPublish` put back.
- Cost: Lichtblick can no longer send a "2D Pose Estimate"
  (`/initialpose`). Use RViz on the car's network for that.

### Checked live on the car (bringup + RealSense + dashboard + bridge, no control layer)

- Bridge listening on `127.0.0.1:8765` only; offers 34 topics, all
  compressed image topics, **no raw `Image`**; 83 services;
  `getParameters` returns values (391 across the graph); calling
  `/foxglove_bridge/list_parameters` returned 39 names.
- dashboard-rb2.sfuracerbot.ca is retired; mentions removed.

## 2026-09-27 — Particle-filter pose is the LiDAR's, now converted to the rear axle

**Bug fixed.** `particle_filter` ray-casts each scan from the particle's own
pose (`particle_filter.py`, `sensor_model`: `queries = proposal_dist`), so
`/pf/viz/inferred_pose` is the pose of the **LiDAR**, 0.26 m ahead of the
rear-axle `base_link` everything else assumes. Nothing converted it:

- `pure_pursuit_node` (saved-map racing) believed the car was 0.26 m ahead
  of itself, and its map ray caster added `laser_offset_x` on top, placing
  the expected scan 0.52 m forward of the rear axle.
- `auto_map_race_node` recorded the line from SLAM's real `base_link`, then
  at handover republished the filter's LiDAR pose on `/slam_pose` as if it
  were `base_link` (a 0.26 m jump), and seeded the filter with a
  `base_link` pose as if it were the LiDAR's.
- `waypoint_recorder_node` recorded the LiDAR's path.
- `web_dashboard` drew the car and scan 0.26 m forward in PF mode.

Changes:
- `racing_math`: new `laser_pose_to_base_link` / `base_link_pose_to_laser`.
- `pure_pursuit_node`, `waypoint_recorder_node`: **new parameter
  `pose_frame`** (`laser` default, matching the default
  `/pf/viz/inferred_pose`; or `base_link`); unknown values refuse to start.
  `waypoint_recorder.yaml` gains `laser_offset_x/y`.
- `auto_map_race_node`: converts the PF pose before republishing and the
  seed before sending; **new parameters `laser_offset_x/y`** in
  `auto_map_race.yaml`.
- `auto_map_race_launch.py`: sets `pose_frame: base_link` with
  `pose_topic: /slam_pose`.
- `web_dashboard`: **new parameter `laser_pose_topics`**
  (`[/pf/viz/inferred_pose]`).
- Docs: `localization.md#which-point-on-the-car-the-position-means`, param
  tables, the `hardware-reference.md` offset row.

Tests: 339 `pure_pursuit` (sourced), 607 `web_dashboard`, 53
`racerbot_launch`; every new test seen failing against 11 mutations. Two
existing tests changed, flagged in the commit: the auto_map_race handover
test asserted the unconverted pose (the bug), and the recorder status test
now declares its poses as `base_link`.

Old PF-recorded lines trace the LiDAR's path: on a closed loop the same line
shifted along itself, about 3 cm outside on a 1 m-radius corner
(0.26² / 2R), so still usable.

**Needs on-car validation:**
- [ ] `auto_map_race` handover: no forward jump in `/slam_pose` at the
  switch to `particle_filter` (plot `race_diagnostics`' pose around it).
- [ ] Saved-map `race_launch.py`: dashboard car and scan overlay line up
  with the map walls; map-mode opponent detection shows no phantom or
  missed opponents near walls.

Also: implementation specs for Stanley / LQR / linear MPC steering laws in
`docs/superpowers/specs/2026-09-27-tracking-*.md` (not implemented).

## 2026-09-26 — Car side of dashboard.sfuracerbot.ca, and foxglove_bridge

The dashboard frontend is moving to sfu-racerbot/web-dashboards, served at
https://dashboard.sfuracerbot.ca through the Cloudflare Tunnel. This is the
car's half of that contract. `web_dashboard` still creates **no ROS
publisher**. Verified: 603 `web_dashboard` tests, 53 bridge-config tests
and a mutation pass over every new test; a real `dashboard_node` driven
over real sockets by relay, control and direct clients on an isolated ROS
domain; `usb_cam_stream` fetched with the tunnel's headers.

**Needs on-car validation** (none of this has been through the real tunnel):
- [x] ~~dashboard-rb2.sfuracerbot.ca still connects~~ — retired on
  2026-09-27 (it was not working), so nothing to check.
- [ ] The remote site's relay and control sockets connect through
  `rb2-dash-origin`, get `hello` first, and the relay's writes are refused.
- [ ] foxglove_bridge: Lichtblick through `rb2-bridge-origin` lists topics,
  reads/sets a parameter and calls a service. (Publishing is now off
  entirely — see 2026-09-27.)
- [ ] Camera through `rb2-cam-origin`.
- [ ] A recorded run's bag contains `/parameter_events` entries for a
  change made from the dashboard and one made from Lichtblick.

### web_dashboard — who may connect, and as what

- **Behavior change: WebSocket origins are checked.** It used to accept
  every origin. Now: same-origin (every LAN/Tailscale/port-forward use),
  an exact match in the new **`allowed_origins`** parameter (ships
  `["https://dashboard.sfuracerbot.ca"]`), or no `Origin` header (scripts).
  Anything else is a 403. `origins.py`, tested in `test_origins.py`.
- **`hello` first on every connection**:
  `{"type":"hello","protocol_version":1}`. New `protocol.PROTOCOL_VERSION`;
  bump it on any incompatible wire change (rule in the package README).
- **Connection roles** from `X-Racerbot-Role`: `relay` (full telemetry,
  every write refused with a new `write_refused` message; unknown requests
  count as writes), `control` (write-panel state, stopwatch, and replies to
  its own actions only; no map/scan/batch), none (unchanged). Any other
  role value is a 400. Every write is logged with `X-Racerbot-User`, or
  `unknown (direct)`. `roles.py`, tested in `test_roles.py`.
- **New `serve_static`** (default `true`): `false` serves only `/ws` and
  404s every page.
- **`server.py`**: the Tornado handler and fan-out moved out of
  `dashboard_node.py`, so `test_server.py` runs them on a real socket
  without `rclpy`.
- **`web/` is deprecated**, a frozen fallback. New frontend work goes to
  sfu-racerbot/web-dashboards. Its tests stay until that repo ports them.

### racerbot_launch — foxglove_bridge

- New `config/foxglove_bridge.yaml` and `launch/foxglove_bridge_launch.py`:
  `127.0.0.1:8765`; topics, services and parameters (get and set) open;
  **client publishing limited to `^/initialpose$`** (**WRONG — superseded
  2026-09-27: 3.5.0 does not enforce that whitelist; publishing is now off
  entirely**), because a raw `/drive` publish would skip every driving
  node's LB deadman; raw camera/depth
  images hidden. Parameter names checked against foxglove_bridge 3.5.0.
- `exec_depend foxglove_bridge` (apt `ros-jazzy-foxglove-bridge`, **not
  installed yet**). First test in this package:
  `test/test_foxglove_bridge_config.py`.
- `tools/systemd/foxglove-bridge.service` + `foxglove-bridge.sh`, written
  but **not installed or enabled**. See `docs/foxglove-bridge.md`.

### race_diagnostics

- `/parameter_events` added to `record_run.py`'s default bag topics, so
  parameter changes from the dashboard, Lichtblick or a terminal land in
  each run's bag.

## 2026-08-24 — Measuring on the map, and three ways to clear one

Both features live entirely in `web_dashboard`. The package still creates
**no ROS publisher** — the SLAM reset is a service client, like the existing
live-tuning clients. Verified end to end against a running node: every
refusal path exercised over a real WebSocket, and one throwaway run
directory created and deleted for real. **Not yet exercised on the car with
`slam_toolbox` actually running** — the reset path was only observed
refusing when the service was absent.

### web_dashboard — a measuring tool on the map

- **Tap the map to measure.** Two taps give a point-to-point distance; more
  keep chaining, with each leg labelled and a running total. Dragging still
  pans and pinching still zooms — only a tap adds a point, judged on the
  *furthest* the pointer travelled rather than where it ended, so a drag
  that wanders and returns is not mistaken for a click.
- **The geometry is its own file.** `web/measure.js` touches no DOM, canvas
  or WebSocket, so `test/browser/measure_test.js` loads the real file under
  plain node and checks it against closed forms (79 checks).
- **`dashboard.js` gained `canvasToWorld` / `canvasToBody` /
  `canvasToActive`.** The inverse transform previously existed only inline
  inside `zoomAt`, in two copies; `zoomAt` now calls the extracted pair.
- **A measurement taken before localization is cleared when a pose
  arrives,** with a note saying why. Those points were relative to a car
  that has since moved, and redrawing them in map coordinates would put a
  confident-looking number in the wrong place.
- New sidebar section `measure`, a readout pinned over the map (the phone
  sheet starts closed), and <kbd>M</kbd> / <kbd>Esc</kbd> /
  <kbd>Backspace</kbd>. No new parameters.

### web_dashboard — clearing a map, three ways

- **clear view** — the browser forgets its copy and asks for a fresh
  keyframe. Touches nothing on the car. Both outcomes are diagnostic: the
  map returning at once means the car is still publishing it.
- **reset live SLAM** — calls `/slam_toolbox/reset`. **Refused while any
  driving node is running**, on the reasoning already recorded in
  `killable_nodes`: a controller with a frozen pose is more dangerous than
  one with no pose. `pause_new_measurements` is hard-coded `False` and
  deliberately not a parameter.
- **delete a saved run** — permanently removes a run directory under
  `map_roots`. Gated on typing the run's name exactly, plus a content
  digest that refuses a delete from a page listing that has gone stale.
- **The deletion unit is a whole run directory, never a file inside one.**
  `map.yaml` names its image relatively, the racing line was optimized
  against that grid, and the pose graph is the only route back to a map
  whose save raced. Deleting `map.pgm` while leaving `map.yaml` makes
  `map_server` fail to configure and `particle_filter` block in its
  constructor — so a partial delete is made impossible rather than
  discouraged.
- **`delete_run` does not `rmtree` the run.** It re-classifies every entry
  first, unlinks only what it recognised as run output, and finishes with
  `os.rmdir`, so an unexpected file aborts the delete instead of being
  swept up with it. `shutil` work runs on a worker thread, not the rclpy
  thread that serves telemetry.
- New `web_dashboard/mapstore.py` (ROS-free, 133 tests) and
  `proccontrol.DRIVING_CONTROLLERS`. `package.xml` gains
  `<exec_depend>slam_toolbox</exec_depend>`; the import is guarded so a
  machine without it still gets a working dashboard.
- **New parameters** in `config/web_dashboard.yaml`, all defaulting on:
  `enable_map_delete` (`true`), `map_roots`
  (`[~/.ros/racerbot_auto, ~/.ros/racerbot_sim/auto]`),
  `map_scan_interval_sec` (`10.0`), `enable_slam_reset` (`true`),
  `slam_reset_service` (`/slam_toolbox/reset`), `slam_reset_timeout_sec`
  (`10.0`).
- **Security posture is unchanged and now weaker in one direction:** this
  port has no authentication, and deleting a map is the first irreversible
  thing on it. `enable_map_delete: false` at a shared venue. The typed name
  guards against a mis-tap, not against someone hostile.

Tests: 232 → 400 in `web_dashboard`, still running with no ROS sourced.

## 2026-08-22 (later) — A racing line worth racing, and a filter to follow it with

Builds on the GPU work below: with the particle filter finally affordable,
the auto-map-race flow can hand localization over for the race, and the
optimizer that was always sitting in the repo can run inline. Validated in
`racerbot_sim`; **needs on-car validation**, and see the speed warning.

### pure_pursuit — raceline optimization is now part of the auto flow

- **`auto_map_race_node` optimizes the racing line before racing it.**
  `_write_profile` previously cleaned up the recorded lap and paced it, but
  never reshaped it — the car raced wherever `gap_follow` happened to drive.
  It now feeds that cleaned lap to `raceline_optimizer` as a *seed*,
  re-derives the minimum-curvature line inside the measured track width, and
  paces **that**. Curvature is re-measured from whichever line wins; pacing
  new geometry with old curvature would have thrown the gain away.
- **It only races the optimized line if that line is genuinely better.**
  Three gates, any failure falling back to the cleaned recording: wall
  clearance below `profile_wall_clearance` is a hard refusal; steering past
  the rack limit is refused only when *also* worse than the recording (which
  `prepare` itself merely warns about, so an absolute bar would have
  disabled the feature on exactly the tight courses it was tested on); and
  **estimated lap time must actually improve**.
- **That last gate matters more than it sounds.** Minimum curvature buys
  corner speed by using the full track width, which lengthens the path, so
  it only pays where curvature is the binding limit. Measured: a lumpy
  ~34m circuit went 13.70s → 12.69s, but this car's own 13.3m test course
  produced a 16.9m line a second per lap *slower* — correctly refused. A
  "not faster" log line is the feature working.
- New `optimize_*` parameters in `auto_map_race.yaml`, `optimize_raceline`
  defaulting **true**. Saves `raceline_optimized.csv` beside the raw and
  profiled files.

### pure_pursuit — the optimizer is 4x faster

- **`solve_lateral_offsets` forced `lsq_solver='lsmr'`.** Profiled on the
  Jetson: a 126m circuit spent 55s in `trf_linear`, of which 46s was 781
  `lsmr` calls and ~36 million Python-level matvec dispatches through
  scipy's `LinearOperator` — big-sparse machinery on a few hundred unknowns.
  Densifying and asking for the direct solve is **55.7s → 13.9s**, same line
  to within 0.9mm, identical mean curvature. New `DENSE_SOLVER_MAX_UNKNOWNS`
  (4000) keeps the old iterative path for anything genuinely large.
  This is what makes the step affordable inline, while the car is stopped.

### pure_pursuit + racerbot_launch — localization hands over for the race

- **The racing phase now uses the particle filter, not `slam_toolbox`.**
  Once the map is saved, `auto_map_race_node` spawns localization against
  it, seeds `/initialpose` from the pose SLAM already knows, waits for
  `pf_settle_poses` consecutive poses, then republishes *the filter's*
  estimate on `pose_topic`. `pure_pursuit_node` is not reconfigured — this
  node always owned that topic, so the handover changes the source, not the
  wiring. `slam_toolbox` measured 106 pose jumps >0.12m in a 136s lap.
- **Fails safe at every step**, each logging its reason and leaving the car
  on `slam_toolbox`: no saved map, a filter that will not start, one that
  never converges inside `pf_startup_timeout_sec`, or one that goes quiet
  later. Demotion is one-way for the rest of the run — flapping between two
  pose sources at speed is worse than either.
- **New `racerbot_launch/launch/localize_run_launch.py`.** `particle_filter`'s
  own `localize_launch.py` could not be used: it points `map_server` at the
  map packaged *inside the submodule*, and hardcodes `use_sim_time: True`,
  which on the real car waits on a `/clock` that never ticks. Being a
  submodule, neither is fixable in place.
- **The `/tf` remap in that file is load-bearing.** `particle_filter`
  publishes `map -> laser` unconditionally with no parameter to stop it,
  while `slam_toolbox` still publishes `map -> odom` and `laser` already
  descends from `odom`. Two parents for one frame is a broken TF tree. Its
  transforms go to a dead topic; only its PoseStamped output is consumed.
  The `/map_server/map` *service* is deliberately left unremapped — moving
  it silently breaks the pairing with `map_server`.
- **The spawned process now dies with its parent** (`PR_SET_PDEATHSIG`).
  Found by leaking: killing the sim validation run left `map_server` and
  the particle filter alive afterwards, holding the service name the next
  run's handover needs. `start_new_session=True` was the cause and is gone,
  so an ordinary Ctrl+C now reaches `ros2 launch` and shuts it down in order.

### pure_pursuit — profile speed caps raised

- **`profile_max_speed` 2.0 → 4.0, `profile_max_lateral_accel` 1.2 → 2.5,
  `profile_max_accel` 3.0 → 6.0**, matching what `pure_pursuit_node` already
  enforces online, so the profile is no longer the binding limit. Asked for
  deliberately, to race the optimized line as fast as the controller allows.
- **This contradicts a measured warning that is still in the file above it.**
  The 0.39-0.57m cross-track error recorded through a corner was measured at
  2.5-3.0 m/s — *inside* the new range — and on a 1.8m indoor corridor these
  values are expected to put the car into a wall. Use `supervisor_config:=`
  with a copy holding the old 2.0/1.2/3.0 for anywhere tight.

### Validation

- `racerbot_sim`, `indoor_wide`, full map-then-race: optimizer accepted the
  line (mean |curvature| 0.2454 → 0.1471, estimated lap **15.16s → 11.38s**,
  0.30m wall clearance) in 0.44s; handover completed after 20 poses; 48
  racing ticks at up to 4.00 m/s; **zero errors, zero collisions, the filter
  never demoted**.
- 274 `pure_pursuit` tests pass (10 new covering both features).

## 2026-08-22 — The GPU ray caster, which was never actually built

Came out of an audit of what the Jetson's GPU is worth to this workspace
(new `docs/gpu-acceleration.md`). Needs on-car validation — the library
under localization was replaced.

### range_libc (build change, not a submodule bump)

- **`range_libc` was installed without CUDA, while `particle_filter` asks
  for `range_method: 'rmgpu'`.** `PyRayMarchingGPU.__cinit__` prints a
  warning and then returns *without constructing anything*, leaving a null
  pointer; the config is accepted, the node starts, and the first scan
  kills the process with `Aborted (core dumped)`. `race_launch.py` includes
  `localize_launch.py`, so the documented race-day launch would have lost
  localization on its first scan. Latent only because the auto-map-then-race
  flow keeps `slam_toolbox` running through the racing phase instead.
- **Rebuilt with `WITH_CUDA=ON`** (`cd src/range_libc/pywrapper &&
  WITH_CUDA=ON python3 setup.py install --user`). `setup.py` already
  carried the correct `-arch=sm_87`. `range_libc.SHOULD_USE_CUDA` now
  reports `True`. No submodule source was modified; this is a build
  artifact, and `colcon build` does not touch it (no `package.xml`).
- **Measured: 4.8× on the particle filter's own sensor-update path** —
  28.86ms → 5.96ms at the shipped 4000 particles, against a 25ms scan
  period, so the CPU path did not fit. Raw ray casting is 10.7× (34.05ms →
  3.19ms for 240k rays), returning bit-identical distances to the CPU
  method (max difference exactly 0.0).
- **CPU range methods are unchanged by the rebuild** — verified identical
  output, so `pure_pursuit`'s map-subtraction opponent detection
  (`map_subtraction.py`, `PyRayMarching`) is unaffected.

### racerbot_launch

- **`race_launch.py` now refuses to launch on a GPU config that would
  fail**, via a new `_check_gpu_ray_caster()` run at launch-description
  generation time. It reads `particle_filter`'s `localize.yaml` the same
  way the file already reads `pure_pursuit.yaml`. Two checks, both only
  when `range_method` is `'rmgpu'`:
  - `range_libc` built without CUDA → raises with the rebuild command,
    instead of letting the node abort on its first scan.
  - `max_particles × rays > 262144` → raises with the computed limit.
    Above that threshold `range_libc`'s GPU ray caster returns **silently
    wrong ranges** rather than failing: measured, one particle over the
    limit made 100% of returned ranges wrong, with one line on stdout.
    Cause is two defects in `numpy_calc_range_angles` (RangeLib.h) — a
    `ceil` that oversizes the chunk past the `CHUNK_SIZE` device buffer,
    and an offset computed from `num_in_chunk` where it means
    `particles_per_iter`. Both upstream, both documented in
    `docs/gpu-acceleration.md`.
  - New module constants `LIDAR_BEAMS` (1081, matching
    `racerbot_sim/sim_bridge.py`) and `RANGE_LIBC_CHUNK_SIZE` (262144).
    No new ROS parameters.
- With the shipped `max_particles: 4000` and `angle_step: 18` (61 rays),
  the limit computes to 4297 particles — the current config passes with
  about 7% headroom.

### docs

- **New `docs/gpu-acceleration.md`** — the full audit: what is and isn't in
  this Jetson (no DLA, no PVA, no NVENC, no CUDA in OpenCV, all verified on
  the board), why the driving loops stay on the CPU (`gap_follow` 2.8% and
  `pure_pursuit` 4.3% of their 25ms budget, against a 36–61µs GPU round
  trip), and what the idle tensor cores would need to be worth using.
- **`docs/racing-autonomy.md` corrected.** It described `range_libc` as
  doing "fast GPU-accelerated ray casting", which was not true at the time
  it was written. It is true now, with the two conditions stated.

## 2026-08-19 — Making a mapping run finish, and finish quicker

Everything here came out of one run's logs (`~/.ros/log`, 2026-08-19
18:46). Needs on-car validation.

### gap_follow

- **`gap_follow_node` would not start under any mapping launch file.** The
  previous commit added `corner_speed_wide` and a startup check enforcing
  `corner_speed <= corner_speed_wide <= max_speed`. Every mapping launch
  file overrode `max_speed` to `1.0` and nothing else, leaving the
  packaged `corner_speed: 1.1` / `corner_speed_wide: 1.4` above it, so the
  node exited with `ValueError` 1.8s after launch. Nothing then published
  `/auto_map/drive`, the supervisor recorded no lap, and
  `pure_pursuit_node` sat in `waiting_for_profile` with the car
  motionless — three symptoms, one dead node.
- **New `gap_follow/speed_overrides.py`.** Pure Python, no rclpy. Given a
  requested speed cap it scales every parameter coupled to `max_speed` by
  the same factor and clamps the result into `[min_speed, max_speed]`,
  preserving the ordering the node validates.
- **The mapping speed cap is gone by default.** `mapping_max_speed` /
  `mapping_min_speed` now default to empty, meaning "no cap": the car maps
  at `gap_follow.yaml`'s tuned speeds and the sensed curvature/clearance
  caps do the limiting. On the 2026-08-19 run the forced 1.0m/s cap was
  the binding limit on **154 of 191** logged driving ticks — 81% of the
  run was the car obeying an override rather than anything it could see.
  Pass a number to cap it for an unfamiliar course; the coupled corner
  caps scale with it automatically.

### pure_pursuit

- **Lap turning is counted in the `odom` frame.** Absorbing a SLAM
  correction also discarded the car's real turning during that tick. The
  run absorbed **106 corrections in one 136s lap** and measured 335° for a
  genuine revolution, against a 300° gate. Odometry is never
  re-optimised, so the gate no longer depends on how busy the pose graph
  was. Falls back to map yaw when no `odom` transform exists. New
  parameter: `odom_frame` (default `odom`).
- **A lap that will not close now widens rather than running forever.**
  Past `closure_widen_after_revolutions` (new, 1.25) the proximity gate
  opens in proportion to the extra turning, up to `max_closure_distance`
  (new, 4.0m). A reactive controller does not repeat its line, and on the
  126m course this car maps each missed closure costs 2.3 minutes.
- **`LapRecorder.lap_points()` trims a recording to its final
  revolution**, so a closure that needed two laps still produces a
  one-lap racing line instead of two overlapping ones.
- **Lap progress is reported in plain terms.** The decision log now leads
  with `~34% round, ~83m to go (~90s at last lap's pace)`, and the
  supervisor prints an estimate of what lap 2 will cost when lap 1 closes.
  The operator on 2026-08-19 stopped a working run 47s into lap 2; the
  raw gate numbers gave no way to tell progress from a stall.
- **Stray-return speckle is cleaned out of the saved map and the copy the
  racing line is checked against.** New `occupancy_map.despeckle_grid()`
  removes small occupied blobs *only* where nothing unknown sits anywhere
  in their neighbourhood — a real object occludes and so keeps an unknown
  shadow behind it, while a stray beam is a direction the LiDAR swept
  clear on every other pass. Measured on this car's own saved map: 12
  phantom blobs in clear track removed, the 34 small ones against walls
  and the map edge deliberately kept. **Not** applied to the live `/map`
  used for opponent detection. New parameter:
  `map_despeckle_max_cells` (default 4).
- **New latched `/auto_map_race/controller` topic** naming the controller
  currently selected, for the dashboard. Read-only, published after the
  tick's drive command, disables itself rather than the node on error.
- **`pure_pursuit_node` broadcasts its active racing line** on a latched
  `/racing_line` topic, once per loaded profile and never from the
  control loop. Read-only; disables itself rather than the node on error.

### web_dashboard

- **The racing line is drawn on the map**, coloured by its own target
  speed (green fast, amber slow), from a new latched `/racing_line`
  topic that `pure_pursuit_node` publishes once per loaded profile.
  Its presence is the visual answer to "is pure pursuit racing yet" --
  it cannot appear until a profile is accepted. New parameters:
  `racing_line_topic` (both nodes) and `racing_line_max_points`.
- **The tuning panel says which node is driving.** During an
  `auto_map_race` run both controllers are online and tunable while only
  one drives. The driving one is sorted to the top and badged in green;
  the other is dimmed and badged "not driving". Every live-tune write of
  the 2026-08-19 run went to `pure_pursuit_node` while `gap_follow_node`
  drove the entire run. New parameter: `controller_topic`.

### racerbot_launch

- **New `config/slam_tracking.yaml`**, layered over the vendored
  `f1tenth_online_async.yaml` by `slam_launch.py` so the vendored file
  stays clean and an upstream sync cannot take our tuning with it.
  `minimum_time_interval` 0.5 → 0.2, `minimum_travel_distance` 0.5 →
  0.25, `minimum_travel_heading` 0.5 → 0.25, `throttle_scans` 1 → 2,
  `loop_search_maximum_distance` 3.0 → 8.0,
  `loop_match_minimum_chain_size` 10 → 20, `ceres_loss_function` None →
  HuberLoss. The loop-search radius is the likely reason the map was not
  closing: the course is 126m round and stock SLAM only looked 3m for a
  candidate. New launch argument: `slam_tracking_file`.
- **`auto_map_race_launch.py` starts `race_diagnostics` by default**
  (`diagnostics:=true`, `record_bag:=false`), so a run leaves pose-lag and
  watchdog numbers instead of only terminal scrollback.

### Hardware findings (no code change)

- **The VESC's onboard IMU reports all zeros.** Measured directly:
  `/sensors/imu/raw` publishes at a steady 50Hz with every gyro and
  accelerometer axis exactly `0.0`, and no gravity vector on any axis.
  Either the board has no IMU fitted or it is disabled in firmware
  (VESC Tool -> App Settings -> IMU). This matters because `/odom`'s
  heading is integrated from the *commanded* steering angle through a
  bicycle model, with nothing measuring actual rotation — a working gyro
  is the single biggest available improvement to it. Recorded in
  [hardware-reference.md](docs/hardware-reference.md) with a re-check
  procedure.

### docs

- **New [localization.md](docs/localization.md)** — where the position
  estimate comes from, why it arrived late, what was tuned, and a ranked
  plan for what would improve it next. Records that `vesc_to_odom`
  integrates *commanded* steering angle through a bicycle model, that the
  VESC IMU is dead, and why "fuse odom and LiDAR with an EKF" is not a
  change: SLAM already fuses them, and an EKF between them would
  double-count the odometry.

## 2026-08-08 — A dashboard the car can afford, and a camera worth watching

### web_dashboard

- **The map is sent as changes, not as a map.** `slam_toolbox` republishes
  its entire grid every `map_update_interval` for as long as it is mapping
  — which is exactly while somebody is driving — and at the levine map's
  2048×2048 that is 4MB a message, 819 kB/s, per open browser tab. New
  `mapstream.py` answers each grid with a *keyframe* (first sight, a
  resize, a new tab, or every `map_keyframe_sec`), a *patch* covering only
  the rectangle that changed, or nothing at all when the grid is identical
  to the last one. Measured: ~200 bytes where it used to be 4MB. Every
  frame carries a sequence number, and the browser applies a patch only if
  it is the exact successor of the last one — on a gap it waits for a
  keyframe rather than painting a map that is quietly wrong.
- **~155 WebSocket frames a second became ~40.** Pose, command, speed,
  intent, stopwatch and stats are collected into one `batch` frame at
  `telemetry_rate_hz`. A frame costs about the same however small it is, so
  the framing was the cost. Latest-wins per type — except `/drive_intent`,
  whose *state transitions* the browser builds its decision log from, so
  those are queued in order and every one survives (`batching.py`).
- Scans are uint16 millimetres rather than float32: half the bytes, for a
  difference below one screen pixel and below the LIDAR's own accuracy.
  Intent messages drop their commanded path while it is indistinguishable
  from the desired one.
- `protocol.map_cells`/`scan_ranges` now hand rclpy's `array.array`
  straight to the wire instead of unpacking 4.2 million ints into
  `struct.pack`: 178ms → 2.2ms per map message, byte-for-byte identical
  (the existing round-trip tests pass unedited, which is the proof).
- **Nothing happens at all when no browser is connected.** Every
  broadcasting callback checks first; a newly connected tab is caught up by
  `send_initial_state()` as before. Stats still sample on their timer and
  intent messages are still validated, since both are useful with no tab
  open.
- Measured over a live 60s mapping run: **914 kB/s → 61 kB/s** (7.1 →
  0.48 Mbit/s), zero dropped frames. Re-runnable:
  `tools/web_dashboard/bench_protocol.py`.
- **The sidebar can be used now.** The decision log had `overflow-y: auto`
  and was impossible to scroll, because `#overlay` was
  `pointer-events: none` so the wheel went past it to the canvas and
  zoomed the map. And the sidebar had no height bound while the page could
  not scroll, so on a laptop or phone its bottom — the decision log, the
  tuning button, "reset view" — was rendered off-screen and unreachable.
  It is now bounded and scrolls, with the mode banner and view controls
  pinned outside the scroll region.
- Sections are collapsible `<details>` that remember their state per
  browser, and a collapsed one still shows its headline value in its
  header. Feeds, vehicle and system moved to two compact columns with the
  long form in each row's tooltip. Scrollbars are styled, since the
  defaults are invisible on this theme.
- The browser coalesces repaints through `requestAnimationFrame` (pose
  alone used to force 40 full canvas repaints a second) and paints map
  cells through a 256-entry palette. A hidden tab now draws nothing.
- **New parameters:** `telemetry_rate_hz` (20.0), `map_compression`
  (true), `map_patching` (true), `map_keyframe_sec` (30.0),
  `scan_encoding` (`u16mm`), `scan_decimation` (1).
  **Changed default:** `stopwatch_update_rate_hz` 10.0 → 4.0, since the
  browser runs the clock between updates.

### usb_cam_stream

- **Two tiers.** `/stream` is a small preview (`preview_width`, default
  480) for the dashboard's camera inset; `/stream?tier=full` is the
  camera's own resolution for the recording view. The inset is at most 220
  CSS pixels wide and was being fed 1280×720 at 12–18 Mbit/s — about 34×
  more picture than it could show, competing with the dashboard's own
  telemetry for the same link. Each tier is encoded once and shared, and a
  tier nobody is watching is never encoded at all.
- **The blur was a second JPEG generation.** The camera is asked for
  MJPEG, OpenCV silently decodes it to BGR, and this node re-encoded it.
  With `passthrough` (default true) the camera's own JPEG is served
  untouched — sharper, and it removes a decode and an encode per frame.
  Probed at startup, falls back cleanly, logs which mode is active.
- Frames are pushed as soon as they exist instead of polled for on a
  `1/stream_fps` sleep, which used to add up to 66ms to every frame.
  Encoding moved to its own thread and always works on the newest frame,
  dropping any backlog rather than letting latency accumulate — in
  `image_topic` mode it used to run on the rclpy executor thread, stalling
  every other ROS callback behind a 720p encode.
- `image_topic` mode subscribes with sensor QoS at depth 1, not the default
  10: a ten-frame backlog is a third of a second of stale frames.
- Downscaling uses `INTER_AREA`, so the preview is legible rather than
  aliased.
- **New parameters:** `preview_width` (480), `preview_quality` (65),
  `full_width` (0), `full_quality` (90), `passthrough` (true).
  **Changed default:** `stream_fps` 15.0 → 30.0 (now a cap, not a poll
  rate). **Deprecated:** `jpeg_quality` — still honoured, applied to both
  tiers, warns.

### tools

- `tools/web_dashboard/bench_protocol.py` — packing speed, bytes on the
  wire, and WebSocket framing cost at real dimensions (2048² map, 1081
  beams), with thresholds so it fails on a regression.
- `tools/web_dashboard/check_wire_format.py` — drives `dashboard_node`'s
  real callbacks and checks what it puts on the wire.
- `tools/racerbot_sim/capture_dashboard.py` speaks the new protocol and
  reports kB/s per message type, keyframe/patch counts, and any patch it
  had to ignore.

## 2026-08-08 — The automatic map-to-race path, and a simulator that can see it

### racerbot_sim (new package)

- F1TENTH Gym behind the car's real topics. `gym_bridge_node` replaces
  `urg_node` and the whole VESC chain: it consumes `/ackermann_cmd` and
  publishes `/scan` (1081 beams over 270°, matching the Hokuyo UST-10LX),
  `/odom`, and the `odom->base_link` transform. `sim_joy_node` replaces the
  physical F710 with a synthetic LB hold. `sim_bringup_launch.py` mirrors
  `bringup_launch.py`, keeping the real `ackermann_mux` and the real static
  `base_link->laser` transform, and `sim_auto_map_race_launch.py` *includes*
  `racerbot_launch`'s own `auto_map_race_launch.py` rather than copying it,
  so what is validated is the launch file people run.
- Odometry is dead-reckoned from wheel speed and the *commanded* servo angle,
  exactly as `vesc_to_odom` does, so it drifts the way the car's does.
  Ground truth is published separately on `/sim/ground_truth_pose` in an
  unconnected frame, for scoring only.
- **Hard interlock against real hardware.** Neither node publishes anything
  while `vesc_driver_node`, `ackermann_to_vesc_node`, `vesc_to_odom_node`,
  `urg_node` or `joy` is on the ROS graph, re-checked continuously so
  bringing the car up after the simulator silences the simulator too. A
  synthetic `/joy` holding LB defeats the workspace safety policy by design,
  and a second `/scan` publisher is its own hazard.
- Room-sized generated tracks (`indoor_oval`, `indoor_tight`, `indoor_wide`),
  because the official 300m+ circuits make one automatic-mode run over twenty
  minutes long, and a validation nobody runs is how the automatic mode got
  into the state it was in.
- `tools/racerbot_sim/run_auto_map_validation.py` runs the whole composition
  solo, with a parked car, and in traffic, and exits non-zero if any scenario
  fails to reach racing or touches anything. All three pass
  (`docs/auto-map-sim-results.json`, seed 12345): 138.7m, 29.7m and 83.1m
  raced in ~80s each, zero wall contact and zero car-to-car contact.
  `tools/racerbot_sim/capture_dashboard.py` renders what the web dashboard is
  drawing as a PNG, from the terminal.
- Found along the way: in the pinned Gym revision, **wall collisions never
  fire** with this workspace's vehicle parameters, because `side_distances`
  computes to all zeros and the test reduces to "did a beam return under
  5mm" against a 0.05m `range_min`. `tools/f1tenth_sim/run_validation.py`'s
  "no collision" column has therefore always meant "not detected".
  `racerbot_sim` samples the padded body against the occupancy grid instead.

### web_dashboard

- **The map was not glitchy; the camera was.** The view auto-framed the map
  by re-deriving centre and zoom from *every* `/map` message, and
  slam_toolbox resizes and re-origins its grid constantly as the map grows,
  shrinking as often as growing. Measured over 130s of mapping: 27 map
  messages, **18 view disturbances, the picture sliding up to 3.6m and
  rescaling by up to 36%** while the map itself was fine. It now frames the
  map once and re-fits only when the map no longer fits on screen — the
  same run gives **2**, both of them the map genuinely growing.
- Map and scan headers now carry `bytes`, and the browser drops any binary
  frame whose length disagrees rather than painting it. The browser holds
  one "what does the next binary mean" slot, so a header that never got its
  binary made every later payload decode as the wrong type — a 1081-beam
  scan read as occupancy cells is 4324 bytes against an 80000-cell header,
  every read past the end undefined, every colour NaN, and the map paints
  as garbage rather than failing. `applyMap` also refuses a short payload
  outright, dropped frames are counted in the mode banner, and
  `_send_to_all` now drops a client whose pair it could not complete (it
  caught only `WebSocketClosedError` before) so that browser reconnects and
  resynchronises instead of decoding everything wrongly from then on.
  Across ~7,500 binary frames of validation **zero** failed the check, so
  this is a guard against an unobserved failure, not a fix for a seen one.
- `tools/racerbot_sim/capture_dashboard.py` renders what the dashboard is
  drawing as a PNG from the terminal, and doubles as its test instrument:
  `--seconds`/`--interval` watches a whole run, validates every frame, and
  exits non-zero if any failed. It also replays both view-fitting policies
  over the recorded map sequence, which is where the numbers above come
  from.

### pure_pursuit — the recorded racing line

- New `recorded_path.py`: trims a recording to one revolution, resamples it
  to uniform spacing, and low-passes the closed loop in space, discarding
  features shorter than the car's own 1.22m turning circle. Reports peak
  curvature against the steering rack, the seam heading error, and how far
  the cleanup moved the line off the one actually driven.
- `auto_map_race_node` now **refuses** to hand pure pursuit a line needing
  more than `profile_reject_ratio` (1.5) times the rack limit, or needing
  more than the rack has over more than `profile_reject_fraction` (0.25) of
  the lap, and says so with numbers. Every racing line this car had ever
  generated demanded more steering than the rack has on a third of its
  waypoints, peaking at 47° against a 14.9° limit.
- The supervisor now subscribes to `/map` and checks the finished line
  against SLAM's own occupancy grid, because filtering a recorded lap
  rounds its corners *inward*, toward the wall, and on a course whose
  corners are near the car's 1.22m turning circle that is the direction
  that hurts: a measured run finished with the line 0.05m from a wall --
  under the car's own 0.155m half-width -- while curvature, seam error and
  deviation all read healthy. Clearance outranks curvature when choosing
  the filter cutoff. The requirement is capped by the driven line's own
  clearance, because mapping with traffic paints the other cars into the
  grid -- the two-car scenario produced a recorded line measuring 0.00m of
  clearance on a lap the ego had just driven twice without touching
  anything, and refusing there would be refusing to believe the lap that
  happened. `OccupancyMap.from_grid_message` is new, and stays ROS-free by
  taking the message's fields rather than the message.
- **New parameters** in `auto_map_race.yaml`: `minimum_lap_turn_deg` (300),
  `max_pose_jump_m` (0.12), `profile_max_steering_angle`, `profile_wheelbase`,
  `map_save_retries`, `map_save_retry_delay_sec`,
  `profile_min_feature_wavelength`, `profile_curvature_margin`,
  `profile_max_deviation`, `profile_reject_ratio`, `profile_reject_fraction`,
  `map_topic`, `profile_wall_clearance` (0.30), and
  `profile_map_occupied_threshold`.
  **Removed**: `profile_smoothing_window` (replaced by the above).
- **Changed defaults**: `minimum_lap_distance` 20.0 → 5.0 (it was longer than
  the loop this car is driven on, so closure could not fire until the car had
  been round *twice*, and every recorded line was two overlapping laps);
  `profile_max_brake` 8.0 → 3.0 (it is a braking-authority assumption in the
  velocity profile, not a slew rate, and 8.0 was 2.7× what `gap_follow.yaml`
  will assume for the same car); `profile_max_speed` 4.0 → 2.0 and
  `profile_max_lateral_accel` 2.5 → 1.2 (that was the surveyed-track profile,
  applied to a course discovered thirty seconds earlier at 1 m/s). What sets
  that ceiling is width, not grip: the line comes from `gap_follow`, which
  drives 0.25-0.35m from a corner's wall, and pure pursuit's cross-track
  error through a corner near this car's turning circle measured 0.39-0.57m
  at 2.5-3.0 m/s. On a 1.8m indoor corridor those do not both fit, at any
  speed where the error exceeds the room.
- `closure_distance` 0.75 → 1.5. That gate existed to keep the start/finish
  seam short, because the seam used to be a naked chord from the last
  recorded point to the first; `recorded_path` now trims and resamples it
  instead, so the gate can be what it should always have been -- "did the
  car come back past its start". 0.75m was also simply unachievable for a
  reactive controller weaving around traffic: the two-car scenario drove
  413m and 3726 degrees of turning -- ten laps -- passing 6.5m wide of its
  start every time, without ever closing. The progress log now warns
  explicitly once two laps of turning have gone by with no closure, instead
  of leaving that to be inferred from two numbers.
- `LapRecorder` now absorbs SLAM pose corrections into the already-recorded
  path instead of recording them as geometry, and counts them in the progress
  log. Closure is gated on accumulated yaw, which does not need to know how
  big the course is.

### pure_pursuit — saving the map

- The occupancy-map save is retried (`map_save_retries`, 3, spaced
  `map_save_retry_delay_sec`). slam_toolbox runs nav2's `map_saver` inline
  and `map_saver` gives up after ~2s if no `/map` arrives, while `/map` is
  only republished every `map_update_interval` (5s) — so whether the save
  works is a race against when the request lands, and the same run fails or
  succeeds with nothing else different. A retry lands in a different part of
  the window; if all attempts fail the run still continues and says the pose
  graph can be turned back into a map with `deserialize_map`. The handover
  gate deliberately does not treat a save as settled while a retry is due.

### pure_pursuit — the reactive safety net

- The `emergency_obstacle` hard stop is no longer a latch. A stopped car
  cannot clear its own safety cone, so the stop, on its own, ended the run
  wherever it fired. It now crawls toward a genuine opening at
  `emergency_escape_speed` (0.25 m/s) when the whole body still has
  `emergency_escape_clearance` (0.10m) of room and a gap deeper than
  `emergency_escape_min_gap` (0.8m) exists. The contact and stale-scan stops
  still win outright; `emergency_escape_speed: 0.0` restores the old
  behaviour. Same reasoning as `gap_follow`'s `escape_creep_speed`.

### racerbot_launch

- `auto_map_race_launch.py` takes `supervisor_config:=`, so a course can have
  its own racing profile without editing the packaged config.

### Tests

- `test_overtakes_toward_the_*` asserted the *sign* of a steering command
  that back-to-back `control_loop()` calls left pinned within a thousandth
  of a radian of zero -- `max_steering_rate` permits about 0.0001 rad per
  microsecond-long tick, so the sign was scheduler noise, and a few extra
  microseconds of work per tick flipped it. They now give the slew limiter a
  realistic time step (the idiom already used by
  `test_shaped_speed_ramps_up_to_the_profiled_speed`) and assert the pass
  side as a comparison between passing left and passing right, which is what
  the claim actually is: the 0.35m offset applied 4m ahead is about five
  degrees of bearing, a nudge on top of the racing line's own curvature
  rather than a replacement for it, so on that fixture's track both passes
  come out positive.

## 2026-07-25 — Runtime autonomy decision logging

### gap_follow and pure_pursuit

- Both local autonomy nodes now print immediate `STOP [reason]` /
  `DRIVE [reason]` state transitions and one-second steady-state summaries in
  their launch terminals. The diagnostics include the measurements,
  thresholds, algorithm choice, and final steering/speed command that explain
  each decision.
- Pure pursuit reports deadman/profile/localization/cross-track/LIDAR stop
  gates; path target/lookahead/curvature/profile-speed choices; reactive
  overrides; and opponent/overtake gating. Gap follow reports deadman and scan
  failures, emergency/no-gap stops, chosen gap bearings, steering clipping,
  and steering-based speed scaling.
- New `decision_log_period_sec` parameter in both packages controls periodic
  summaries (`1.0` s default, `0.0` for transitions only). Gap follow also has
  a `scan_timeout_sec` diagnostic watchdog (`0.5` s) so a dead scan stream no
  longer causes an unexplained mux timeout. Driving and deadman behavior are
  unchanged.

### Automatic workflow, waypoint recorder, and camera stream

- `auto_map_race_node` now reports its final forwarded/stopped command and why:
  deadman state, missing/stale child commands, selected controller, lap number
  and closure measurements, profile loading, and transition hold time. Its new
  `decision_log_period_sec` defaults to `1.0` s.
- `waypoint_recorder_node` now reports missing/stale pose input and live
  recording progress (waypoint count, path length, sample spacing, and output
  file). New defaults are `pose_timeout_sec: 1.0` and
  `status_log_period_sec: 2.0`.
- `usb_cam_stream_node` now reports device/topic wait states, negotiated camera
  mode, frame health, loss/recovery, stale frames, and conversion/JPEG errors.
  New defaults are `frame_timeout_sec: 2.0` and
  `status_log_period_sec: 5.0`.

## 2026-07-21 — F1TENTH Gym validation and automatic map-to-race launch

**Simulator validation complete; physical validation still required.** The
workspace now has a pinned, local F1TENTH Gym setup and deterministic headless
runner. Gap follow and pure pursuit completed Spielberg, Silverstone, and
Brands Hatch without collisions; a two-car Spielberg run completed one pass
and a full independently measured lap with neither car colliding. See
`docs/simulator.md` and `docs/f1tenth-sim-results.json`.

### pure_pursuit

- Simulator-tuned lookahead is now `0.6 + 0.15*v`, capped at `1.5m`; the old
  2.0m lookahead at 4m/s cut corners and collided in the dynamics model.
- Velocity-profile defaults are now `v_max=4.0m/s`, `a_lat_max=2.5m/s²`, and
  five smoothing passes.
- Map subtraction is the default opponent detector and now gates general
  reactive avoidance too. Added `avoidance_fallback_trigger_distance: 0.7m`
  for operation before a map arrives; the map-aware trigger remains `1.5m`.
- Active overtakes no longer get overwritten by the generic 1m/s avoidance
  command. Emergency stopping and stale-scan stopping still always win.
- Opponent progress-rate tracking now wraps correctly at start/finish, and the
  simulator-validated lateral pass offset is `0.35m`.
- `pure_pursuit_node` can opt into a stopped waiting state and atomically load a
  generated `waypoints_file` at runtime. Normal launches retain fail-fast
  behavior for a missing profile.
- New `auto_map_race_node`, config, and top-level
  `auto_map_race_launch.py`: one command starts cautious autonomous mapping,
  detects/records closed laps, generates and loads the profile, saves the map
  and pose graph, then transitions to pure-pursuit racing while SLAM remains
  online. Existing mapping, recorder, profiler, and saved-map race modes remain.

### gap_follow and tooling

- Gap follow's disparity-extender pipeline is now documented explicitly and
  validated for collision-free laps on all three simulator tracks.
- Added `tools/f1tenth_sim/setup.sh`, the deterministic validation runner,
  pinned dependencies, simulator documentation, and a checked-in JSON report.
- The LB deadman requirement is unchanged and is enforced again by the new
  command-selector supervisor.

## 2026-07-09 — Algorithm review follow-up: safety fixes, profile quality, map-based opponent detection

Full review + implementation session over the driving algorithms
(`gap_follow`, `pure_pursuit`). 86 tests pass (73 plain-pytest unit
tests, 13 rclpy integration tests); both packages rebuilt with
`colcon build --symlink-install --packages-select pure_pursuit gap_follow`.

**⚠ Not yet validated on-car.** Everything below passed the test suites
only. Before racing it, run the standard ladder from
`docs/writing-your-own-node.md`: static topic check → wheels off the
ground with LB held → low speed on open floor. The deadman policy is
untouched: `enable_deadman` stays `true` everywhere.

### pure_pursuit — bug fixes

- **Recovers after a localization jump** (`pure_pursuit_node.py`).
  Previously, if the particle filter re-converged somewhere outside the
  ±40-waypoint nearest-search window (pose jump, re-seed, car
  repositioned), the cross-track watchdog stopped the car *permanently*
  until a node restart. Now the watchdog retries once with a full-line
  search and only stops if that also misses; it stays un-anchored while
  lost so a recovered pose re-locks cleanly.
- **Overtakes complete on ego progress, not detection freshness**
  (`pure_pursuit_node.py`, `OpponentTracker`). Previously an active pass
  was cancelled 1.0s (`opponent_lost_timeout_sec`) after the opponent
  left the forward detection cone — which it always does when you pull
  alongside — snapping the steering target back onto the racing line the
  opponent might still occupy. Now, mid-pass, the opponent's position is
  dead-reckoned forward at its tracked progress rate and the pass ends
  only once the ego car is `overtake_clear_margin` past that predicted
  position. New parameter: `overtake_max_blind_sec` (3.0) — the hard cap
  after which a pass with no re-detection is abandoned instead.
- **Sub-`range_min` LIDAR readings no longer count as obstacles** in
  `_closest_in_cone` (the hard-stop / avoidance-trigger check). They are
  the sensor's "invalid" encoding, not a real 4cm object.

### pure_pursuit — map-subtraction opponent detection (new, opt-in)

- New detection mode: ray-cast the scan the LIDAR *should* see from the
  current pose using the saved map (`range_libc`, the same library the
  particle filter uses — new module `pure_pursuit/map_subtraction.py`),
  and flag whatever is meaningfully shorter than the map predicts.
  Unlike the shape heuristic, this cannot be fooled by wall corners and
  works with an opponent right in front of a wall. Comparison/clustering
  logic is in `racing_math.py` (`dynamic_beam_mask`,
  `detect_dynamic_cluster`) so it stays unit-testable without range_libc.
- New parameters (`config/pure_pursuit.yaml`): `opponent_detection_mode`
  (**ships as `heuristic`** — flip to `map` only after on-car
  validation), `map_topic`, `map_beam_step`, `map_subtraction_margin`.
  With no map received yet, `map` mode falls back to the heuristic with
  a warning rather than racing blind.
- `package.xml` gains `<depend>nav_msgs</depend>` (OccupancyGrid
  subscription, transient-local QoS).

### pure_pursuit — velocity-profile quality

- **Waypoint smoothing before profiling** (`racing_math.smooth_path`,
  wired into `generate_velocity_profile` as `--smoothing-window`,
  default 3, `0` disables). Localization jitter on the recorded line
  reads as curvature and produced phantom braking zones — on realistic
  recording geometry the raw jittered line measures >2× the true
  curvature; smoothed recovers it within 10%. The smoothed line is what
  gets written to the output CSV.
- **Friction-ellipse coupling** in `compute_velocity_profile` (default
  on; `--no-friction-ellipse` restores the old behavior for
  comparison). Accel/brake budget is scaled by
  `sqrt(1 − (v²κ/a_lat_max)²)` so corner-entry/exit speeds stop
  assuming the tires can brake at full force mid-corner. Strictly more
  conservative than the old profile.
- **Regenerate any profiled racing lines** you care about — existing
  CSVs still load fine, but they were paced with the old math.

### gap_follow — invalid-beam handling + physical clearance model

- Scan-processing logic split out of the node into importable
  `gap_follow/gap_logic.py` with its own plain-pytest test dir
  (`src/gap_follow/test/`), mirroring pure_pursuit's `racing_math.py`
  pattern.
- **NaN/invalid beams are no longer 0.0m obstacles.** Previously a
  single NaN dropout became the "closest obstacle": spurious emergency
  stops on scan noise, and the safety bubble carved around a beam with
  nothing in it. Invalid beams are now excluded from the e-stop check
  but stay non-free for gap selection (never steer into a blind spot);
  `+inf` correctly counts as free space at `max_range`.
- **Disparity extender**: every sharp range jump (obstacle edge) is
  extended by half a car width at that edge's distance, so gap selection
  is clearance-aware at *every* edge, not just around the single closest
  point.
- **Width-based safety bubble**: the fixed 20° bubble
  (`bubble_angle_deg`, **parameter removed**) is replaced by
  `atan2(car_width/2 + safety_margin, closest_dist)` — a fixed angle was
  far too little clearance up close and wastefully much far away.
- **Gaps narrower than the car are discarded** outright instead of being
  eligible to win as the least-bad option.
- New parameters (`config/gap_follow.yaml`): `car_width` (0.30),
  `safety_margin` (0.10), `disparity_threshold` (0.4).

### Machine setup (not a repo change)

- The `range_libc` **Python** module was never installed on this Jetson
  — `colcon build` only builds the C++ lib, so even `particle_filter`
  could not import it. Installed user-level:
  `pip3 install --user --break-system-packages cython`, then
  `python3 setup.py install --user` in `src/range_libc/pywrapper`.
  A fresh OS/user setup must repeat this (it survives
  `rm -rf build install log`, but lives in `~/.local`, not the repo).
