# Documentation index

> **Who this is for:** everyone. Start here if you don't know which doc you need.
> **Read first:** nothing.
> **What's in it:** a reading order for newcomers, then every doc grouped by what you're trying to do.

This workspace has a lot of documentation. That's deliberate — most of it exists because somebody lost an afternoon to something and wrote it down. But it does mean "just read the docs" is unhelpful advice, so this page tells you which ones, in what order.

---

## Brand new? Read these in order.

Roughly a day's reading and doing, spread over your first week. Don't skip ahead to autonomy — the ladder exists because the car is a physical machine that can hurt someone.

1. **[glossary.md](glossary.md)** — the vocabulary. Skim it now; come back whenever a word bites. Everything else assumes these terms.

2. **[concepts.md](concepts.md)** — what ROS2, a node, a topic, a launch file, and `colcon build` actually are, and why you have to `source` things in every terminal. Skip only if you've used ROS2 before.

3. **[operations.md](operations.md#manual-driving-teleop)** — drive the car by hand. Do this before anything autonomous. It's also the fastest way to make the concepts above concrete.

4. **[architecture.md](architecture.md)** — what talks to what, and the safety model. **Required reading before you write any code that can move the car.**

5. **[adding-your-own-code.md](adding-your-own-code.md)** — where new code goes, and what it must have. Start here when you're ready to build something.

6. **[writing-your-own-node.md](writing-your-own-node.md)** — the full contract for driving code specifically, worked through `gap_follow` as a template.

After that, follow whichever branch below matches what you're doing.

---

## Learn how it works

| Doc | What's in it, and who it's for |
|---|---|
| [glossary.md](glossary.md) | Short definitions of every term the docs use. For anyone who hits an unfamiliar word. |
| [concepts.md](concepts.md) | ROS2, colcon, sourcing, and what each top-level folder is for. For anyone new to ROS2. |
| [car-profiles.md](car-profiles.md) | How the workspace identifies rb1 or rb2, where calibration lives and how tuning layers combine. Read before changing a car's values or adding another car. |
| [architecture.md](architecture.md) | The node/topic graph, the two-layer launch pattern, and the safety model. For anyone about to write or run driving code. |

## Do a thing

| Doc | What's in it, and who it's for |
|---|---|
| [neural-racer-real-runs.md](neural-racer-real-runs.md) | Score the simulated driver on recorded commands and compare a speed-dependent correction without driving either car. |
| [launchstart.md](launchstart.md) | The daily cheat sheet: one copy-paste command per mode (drive, gap_follow, map a course in 3 laps, race on the saved map, dashboard, record, simulator, stop), with what you see when it works. For anyone running the car today. |
| [console.md](console.md) | The `racerbot` terminal menu: one screen for the car's state (hardware, what's driving, LB, battery, sensors, Jetson load), the hardware check and the run list. Watch only for now. Install once per car. |
| [operations.md](operations.md) | Step-by-step procedures: driving, mapping, localizing, running autonomy, racing, shutting down. For anyone actually using the car. |
| [sim-validation.md](sim-validation.md) | Test your driving code against simulated physics without the car, and watch it on the dashboard from your laptop. For anyone who changed driving code and wants to know if it works. |
| [run-diagnostics.md](run-diagnostics.md) | Recording a run so it can be diagnosed afterwards, plus the AI-agent prompt template. For anyone debugging a run that went wrong. |
| [dataset-examples.md](dataset-examples.md) | One worked offline analysis per dataset use (localization, velocity, steering, lateral acceleration, algorithm accuracy): the maths, the topics, results on real runs, limits, and what they mean for state estimation and pure pursuit. For the software team. |
| [run-analysis.md](run-analysis.md) | Turning a recorded run into a report: why every stop happened, how the car really responded to its commands, a replay through the simulator, fitting the simulator to the car, and adding a SLAM map as a simulator track. For anyone who has just recorded a run. |
| [wiimote.md](wiimote.md) | Drive the car with a Nintendo Wiimote: one launch command that pairs or reconnects it and says what to press, the controls, and building the Jetson kernel driver. For anyone who wants a second manual controller. |
| [venue-tuner.md](venue-tuner.md) | The venue tuner: at each venue the car finds that floor's cornering and braking limits in small steps, and drafts gap follow's and pure pursuit's settings from them for a person to approve for the day. What it needs, how well it measures, the floor test, and going back. For whoever sets up a car at a venue. |
| [neural-racer-driver.md](neural-racer-driver.md) | Neural Racer driving the car by itself, with the map racer's map: the Jetson check, the full training on Fir, practising on a course, saving what it learnt, racing on it, its first floor test, and what the simulator gets wrong. Not trained yet. For whoever trains it or takes it to a course. |
| [autotester.md](autotester.md) | The staged autotester: the car drives straights, steady circles, speed steps, hard stops and steering steps itself, each only after checking the room, for the simulator's turning fit. Simulator run, stand check and floor session. For anyone collecting simulator data. |
| [explorer.md](explorer.md) | The explorer: gap follow steps its own speed and cornering up until the car shows its limit, then backs off, so the runs cover what the simulator fit needs. Simulator run, car 2 session and the fit. For anyone collecting simulator data or retuning on a new floor. |
| [odom-calibration.md](odom-calibration.md) | A browser wizard for tape-measure calibration of wheel odometry and steering. For anyone whose distances read wrong or whose car pulls to one side. |
| [rb1-lap-gap-2026-10-30.md](rb1-lap-gap-2026-10-30.md) | Why car 1 lapped slower than car 2 on 2026-10-30, measured against car 2's map: a motor command gain that delivered 0.79 of every commanded speed. Also the procedure for car 1's first run after the fix. For anyone driving car 1 after 2026-11-02. |
| [car1-vs-car2.md](car1-vs-car2.md) | A hardware comparison linked to each car's profile, plus IMU calibration caveats and the course settings now shared by both cars. |
| [git-setup.md](git-setup.md) | Which `src/` packages are real submodules vs. vendored code, and how to update them safely. Read before pulling upstream changes into `f1tenth_system`. |

## Write code

| Doc | What's in it, and who it's for |
|---|---|
| [adding-your-own-code.md](adding-your-own-code.md) | Where new packages go and what they're required to have. **Start here for any new code.** |
| [writing-your-own-node.md](writing-your-own-node.md) | The full contract for code that can move the car, including the mandatory deadman pattern. |
| [drive-intent.md](drive-intent.md) | The `/drive_intent` schema — publishing what your algorithm is trying to do and why, without risking the control path. |

## Go deep on a subsystem

| Doc | What's in it, and who it's for |
|---|---|
| [opponent-perception.md](opponent-perception.md) | Offline AprilTag detection, opponent pose tracking, synthetic image replay and the preparation steps for ROS/camera validation. |
| [racing-autonomy.md](racing-autonomy.md) | The map-based race stack end to end: SLAM, localization, racing line, velocity profile, pure pursuit, overtaking. The biggest doc here; it opens with a plain-language summary. |
| [steering-laws.md](steering-laws.md) | The four ways the race controller can steer along the racing line (pure pursuit, Stanley, LQR, MPC): how each works, how to pick one at launch, and how to tune and judge one in the simulator. For anyone who wants to try something other than the default. |
| [gap-follow.md](gap-follow.md) | What changed in `gap_follow` in October 2026 (swept-path clearance, arc guard, corner setup): what each does, how to turn it off, the simulator results, and the order to bring it up on the car. Read before running `gap_follow`. |
| [localization.md](localization.md) | Where the car's position estimate comes from, why it used to arrive late, what was tuned, and what would improve it next. For anyone whose car is slow to know where it is, or whose map will not close. |
| [web-dashboard.md](web-dashboard.md) | The browser dashboard on car 1 (`rb1`): starting it, opening it at dashboard.sfuracerbot.ca, car 1's settings file, the live-tuning contract with the driving nodes, and reinstalling the bridge's boot service. The full manual moved to the `src/web_dashboards` submodule; this page links it. Safe to run alongside anything. |
| [foxglove-bridge.md](foxglove-bridge.md) | foxglove_bridge for Lichtblick (moved to the `src/web_dashboards` submodule; this page links it): what a remote user can see, and why Lichtblick is **view only**. For anyone opening Lichtblick, or changing what it may do. |
| [ramps.md](ramps.md) | What a ramp does to the car, how to drive a course with ramps, its floor test, how the simulators drive one, and what is still a guess. For anyone racing or training on a course with ramps. |
| [simulator.md](simulator.md) | The no-ROS simulator that tests controller *math* directly. |
| [ros-simulator.md](ros-simulator.md) | The same physics behind the real ROS topics, so whole launch files can be validated without the car. Includes the interlock that stops it running beside real hardware. For the step-by-step workflow, see [sim-validation.md](sim-validation.md). |
| [sim-fidelity-audit.md](sim-fidelity-audit.md) | How closely the simulator matches this physical car, and where it doesn't. Read before trusting a simulator result. |
| [gpu-acceleration.md](gpu-acceleration.md) | What the Jetson's GPU and tensor cores are worth to this workspace, measured on the car. Read before changing the particle filter's settings, or before planning anything that needs CUDA. |
| [../tools/f1tenth_sim/README.md](../tools/f1tenth_sim/README.md) | Our fidelity layer over stock F1TENTH Gym — this car's real parameters, a friction circle, the real servo, and collision detection that actually fires. What it changed, and what it then found. |

## Look something up

| Doc | What's in it, and who it's for |
|---|---|
| [hardware-reference.md](hardware-reference.md) | Shared geometry followed by each car's VESC, LiDAR, camera, joystick and network values, with profile sources. |
| [troubleshooting.md](troubleshooting.md) | Real problems hit during bring-up and how they were diagnosed. Check here when something doesn't work. |
| [known-issues.md](known-issues.md) | Discrepancies, stale docs and loose ends found but not yet fixed, each with its evidence and a suggested fix. For anyone with time to fix things. |

## Cameras and sensors

| Doc | What's in it, and who it's for |
|---|---|
| [usb-camera-livestream.md](usb-camera-livestream.md) | Live MJPEG video of car 1's USB webcam, for the dashboard's camera inset or any browser (moved to the `src/web_dashboards` submodule; this page links it). |
| [realsense-lidar-perception-research-report.md](realsense-lidar-perception-research-report.md) | Design/research report (written on car 2, which has a RealSense D435i; car 1 has only a webcam) on combining camera and LiDAR perception. Background reading — it changes no driving behavior. |

---

## Documentation that lives elsewhere

- **`src/<package>/README.md`** — code-level docs for each package: module layout, the algorithm as implemented, parameters, and how to test it. Read the `docs/` topic doc for the workflow, the package README for the code.
- **[CLAUDE.md](../CLAUDE.md)** — instructions for AI coding agents working in this repo. Written for an agent, not a person, but a useful summary of the invariants.
- **[CHANGELOG.md](../CHANGELOG.md)** — what changed in the team's own packages, and whether it still needs on-car validation.

## Writing or improving docs

There's a house standard for documentation in this workspace, aimed at readers new to robotics: `.claude/skills/novice-docs/`. It covers the writing standard, a rewrite playbook, and a checker script:

```bash
python3 .claude/skills/novice-docs/scripts/check_docs.py
```

**Working when:** it prints a list of findings grouped by category. Those are a to-do list, not a score — some will be wrong for a given file.
