# Simulator calibration: making the simulated car drive like the real one

> **Who this is for:** anyone about to trust a simulator result for this car, or about to measure the car again on a new floor.
> **Read first:** [course-analysis.md](course-analysis.md), for how a recorded run is located against a map. [simulator.md](simulator.md) for what the simulator is.
> **You'll be able to:** select a measured floor, check it against the real car, and measure a new floor the same way.
> **Time:** 15 minutes to read. Re-running the validation takes about 10 minutes.

The simulator has measured **floor profiles**: named sets of numbers taken from real runs on one floor with one set of tyres. The 2026-10-30 profile laps within 1% of its validation run.

**2026-12-24:** car 2's default [steers, grips and rotates like the real car much more closely](#steering-that-answers-sooner-car-2-2026-12-24), checked on 43 kept-aside drives from four days.

**2026-11-06:** the [new car 2 profile](#car-2-floor-of-2026-11-06) improves held-out steering and speed replay, but still wedges on course 06a in five of six seeds. The highlights and tables below describe 2026-10-30 unless labelled otherwise.

## Highlights

- **Laps within 1% on a run it never saw.** Real run `20261030-184826` lapped in 20.70 s. The simulator, driving that run's own launched settings, lapped in 20.56 s median over 24 laps (20.30-20.72). Before calibration it wedged at the bottom-right bend in 6 of 6 seeds.
- **Speed within 0.24 m/s, section by section.** Over 21 sections of 2.5 m, the RMS speed difference is 0.24 m/s, the worst 0.40 m/s.
- **The real stop, to 1 cm.** The real car stopped from 5.41 m/s (on its wheels) in 3.39 m, measured by the wall ahead. The simulator takes 3.38 m. It took 3.67 m before.
- **Grip as a curve, not one number.** The real car follows the request to about 2.5 m/s², then rolls off gradually. A [progressive grip model](#grip) reproduces that curve to 0.17 m/s² RMS, against 0.31 before.
- **Wall fragments that look like cars.** Real scans break walls into pieces that the opponent tracker (the part of `gap_follow` that spots other cars, [gap-follow.md](gap-follow.md)) mistakes for moving cars, 22.5 times per 100 s. The old simulator produced none. Now it produces 17.2.
- **Fit on some runs, judged on others.** Six runs were used to fit, six were held back, and the table below is scored on held-back runs.

**Limits:** one floor, one day, one car. Nothing here is proven until it is driven on the floor. What it still gets wrong is listed in [What it cannot reproduce](#what-it-cannot-reproduce).

### Why it exists

On 2026-10-30 the simulator said settings were fast and safe that the real car could not use, and wedged the car at a bend the real car drove every lap. Tuning against a simulator that disagrees with the floor tunes the simulator, not the car.

## Using it

**Any terminal, drivers not needed:**

```bash
source /opt/ros/jazzy/setup.bash && source ~/racerbot-ws/install/setup.bash
cd ~/racerbot-ws
python3 tools/f1tenth_sim/eval_gap.py --track course_2026_10_30_scans --floor sfu_course_2026_10_30 --seeds 6
```

**Working when:** each seed prints a line with a lap time near 20 s and no contact.

`--floor` works on `eval_gap.py`, `eval_gap_multi.py`, `sweep_gap.py`, `sweep2.py` and `trace_gap.py`. Without it you get the selected car's default calibration. Car 2's default includes its measured speed scales (November) and its [replay fit](#steering-that-answers-sooner-car-2-2026-12-24) (December); car 1's has neither.

Use the floor profile with the track it was measured on, `course_2026_10_30_scans`. Its grip belongs to that floor. On another track it describes a car on the wrong floor.

## What was measured

Every item below came from the runs of 2026-10-30. They use the [LiDAR](glossary.md#lidar) (the spinning laser that measures distance to walls) and [odometry](glossary.md#odometry--odom) (the car's own estimate of its speed and turning). Each run was located against `data/racerbot_auto/20261030-185036-fixed` with `loc.py`.

**The split.** Fit runs: `185036`, `184556`, `175728`, `180355`, `181616`, `183607`. Held-out runs: `184826`, `183134`, `181003`, `181819`, `184316`, `175124`. Both lists are in `sim_fidelity/calibration.py`, and a test checks they do not overlap.

| # | Item | Real car | Before | After |
|---|---|---|---|---|
| 1 | Grip: lateral achieved for 3.0-3.5 asked | 2.61 m/s² | 2.93 (sharp limit at 5.4) | 2.65 |
| 1 | Grip: whole curve, RMS against real | | 0.31 m/s² | 0.17 m/s² |
| 2 | Steering: yaw rate error, real commands replayed, held-out runs | | 0.233 rad/s | 0.166 rad/s |
| 2 | Steering: same, fit runs | | 0.198 rad/s | 0.141 rad/s |
| 2 | Steering trim (rack left of command) | 0.0105 rad | 0 | 0.0105 rad |
| 2 | Full stick 0.436 rad turns | 0.423 rad both sides | 0.436 | 0.423 |
| 3 | Command to speed: delay | 75 ms | 50 ms | 75 ms |
| 3 | Top speed, on the wheels | 5.39-5.44 m/s peaks | 5.04 | 5.23 |
| 3 | Speed, real commands replayed, held-out runs, RMS | | 0.73 m/s | 0.82 m/s (worse) |
| 4 | Stop from 5.41 m/s (wheels), by the wall | 3.39 m, 1.40 s | 3.67 m, 1.40 s | 3.38 m, 1.20 s |
| 4 | Stop from 3.10 m/s (wheels), by the wall | 1.31 m, 0.93 s | | 1.23 m, 0.72 s |
| 5 | Wheel speed over true speed | 1.033 | 1.000 | 1.033 |
| 5 | `/odom` yaw rate over gyro | 1.282 | 1.189 | 1.290 |
| 5 | `/odom` yaw leads the gyro by | 0.112 s | 0.162 s | 0.137 s |
| 6 | LiDAR noise, parked | 3 mm near, 10 mm past 4 m | 10 mm flat | 3 mm + 1.5 mm per m |
| 6 | Beams with no echo | 4 in 10 million | 0.2% | 0 |
| 6 | Beams hitting the car itself | 23, at -135 to -130° | none | the same 23 |
| 6 | Range jumps over 0.3 m, per scan | 7.8 | 3.3 | 10.6 |
| 6 | Lone returns, per scan | 12.0 | 2.7 | 6.1 |
| 8 | Map walls against real scans, held out | | +6.4 cm too close | +1.0 cm (contact walls), +2.4 cm (beam walls) |

"Before" is the plain calibration on the saved map `course_2026_10_30`. Rows 2 and 3 replay real `/drive` commands through the plant on an empty floor; the rest drive the held-out run's settings on the course.

Item 7, geometry and mass, has no error to measure. See [Measured and assumed](#measured-and-assumed).

## Did it drive like the car?

Scored on held-out run `20261030-184826`, a `gap_follow` lap at the 3.5 m/s cap. The simulator drove that run's own launched parameters, read from its `metadata/params`, with the code paths of that day (the four parameters in `OLD_CODE` set to what the code then did). Six seeds, 115 s each.

| Measure | Real | Before | After |
|---|---|---|---|
| Flying lap, median | 20.70 s | no lap | 20.56 s (24 laps) |
| Flying lap, range | 20.65-20.74 | | 20.30-20.72 |
| Seeds with wall contact | 0 | 0 of 6 | 0 of 6 |
| Seeds wedged at the bottom-right bend | 0 | 6 of 6 | 0 of 6 |
| Bend: share of time in `corner_fallback` | 0.31 | 0.08 | 0.48 |
| Bend: mode changes per pass | 2.7 | 1.0 | 3.5 |
| False moving cars per 100 s | 22.5 | 0.0 | 17.2 |
| Section speed, RMS against real | | | 0.24 m/s |
| Section speed, worst / bias | | | 0.40 / -0.05 m/s |
| Stop from 5.41 m/s | 3.39 m | 3.67 m | 3.38 m |

The fit runs score the same way: real laps 20.59-20.75 s.

**To check it yourself, any terminal:**

```bash
R=data/racerbot_runs/20261030; M=data/racerbot_auto/20261030-185036-fixed
python3 tools/run_analysis/loc.py $R-184826 --map $M
python3 tools/run_analysis/car_measure.py $R-184826 $R-183134 $R-181003 $R-181819 $R-184316 $R-175124 --json /tmp/held.json
python3 tools/f1tenth_sim/validate_calibration.py real $R-184826 --line $M/raceline_raw.csv \
    --measured /tmp/held.json --stop-m 3.39 --stop-s 1.40 --out /tmp/real.json
python3 tools/f1tenth_sim/validate_calibration.py sim --params-from $R-184826 --line $M/raceline_raw.csv \
    --out /tmp/before.json
python3 tools/f1tenth_sim/validate_calibration.py sim --params-from $R-184826 --line $M/raceline_raw.csv \
    --floor sfu_course_2026_10_30 --out /tmp/after.json
python3 tools/f1tenth_sim/validate_calibration.py table real=/tmp/real.json before=/tmp/before.json after=/tmp/after.json
```

`loc.py` needs each of the six held-out runs located before `car_measure.py` reads them; pass them all to `loc.py` the first time.

**Working when:** the last command prints the table above, give or take a few hundredths. The simulator side varies with the seed.

## What changed in the simulator

The October changes live in the floor profile `sfu_course_2026_10_30` in `tools/f1tenth_sim/sim_fidelity/calibration.py`, with a source for every number. They do not change the default tyres. The later November speed-scale change is described below.

### Grip

The old model was a sharp friction circle: the car turned exactly as asked up to 0.55 × 9.81 = 5.4 m/s², then not at all harder. The real car has no edge like that. It follows the request, then each extra unit asked buys less:

| Asked, m/s² | 2.25 | 3.25 | 4.5 | 5.5 | 7 | 10 |
|---|---|---|---|---|---|---|
| Real, achieved | 2.15 | 2.62 | 3.00 | 3.34 | 3.70 | 4.10 |

`ProgressiveGrip` in `sim_fidelity/grip.py` takes that table. It never delivers more than was asked, and a test checks that for the shipped profile.

The table in the profile is the real one times 1.15, because the simulator's tyres, which are stock F1TENTH ones, understeer by themselves on top of it. The 1.15 was fitted by replaying real commands against the gyro (1.15-1.2 equally good).

Braking does not cost cornering in this model. The real car showed almost none: asked 3-5 m/s², it achieved 2.73 while braking harder than 3 m/s² and 2.71 at steady speed.

### Steering

The trim and the full-stick angles above, with straight lines between. The command reaches the rack after two control ticks, 50 ms, then the servo closes on it at 15 per second.

<details>
<summary>Why not the measured linkage table (safe to skip)</summary>

Binning the rack angle (from yaw at low lateral acceleration) by the command gave a table that read 30% less rack at 0.1-0.2 rad. Replaying real commands through the plant rejected it: yaw rate error 0.24-0.31 rad/s with the table against 0.14 without.

Binning by a command that is lagged and noisy flattens the slope. Statisticians call it regression dilution.

The replay compares whole time series and does not suffer from it. That is why every steering and grip number here was chosen by replay.

`car_measure.py` still prints the table, because it is how anyone will first look at the linkage. Don't fit to it.

</details>

### Speed and braking

The VESC's speed loop is modelled as proportional each way, with a ceiling. Accelerating: gain 7 per second, at most 4 m/s². Braking: gain 7 per second, at most 4.5 m/s². Commands act after 75 ms.

The braking ceiling comes from a fit-run stop (run `180355`, 3.10 m/s, 1.31 m by the wall). It predicts the held-out 5.41 m/s stop of run `175124` at 3.44 m, against 3.39 measured.

### Car 2: testing how long a stop takes

For tests that depend on **when the car slows down after a zero-speed command**, use `--car rb2 --floor sfu_course_2026_10_30_stops`.

This variant changes only a forward stop with an exact zero-speed target. It brakes at up to 4.5 m/s² as before, but the braking force falls off sooner as the wheels slow. Nonzero targets, other floors and the real car are unchanged.

The [October 30 recordings](https://github.com/sfu-racerbot/Racerbot-Car-2-Workspace/tree/9c2c2ed7bbf675674f30ca5937432a62b0eab3a3/data/racerbot_runs) contain the final speed command (`/ackermann_cmd`) and wheel speed (`/odom`). Eight fit stops gave a median decay rate of 3.107 per second between 1.0 and 0.3 m/s; the variant uses 3.0.

Each replay starts at the recorded wheel speed, loads the preceding three speed commands for the 75 ms delay, then commands zero without using any more recorded speeds.

Each cell is **original → stop variant** root mean square error (RMSE; smaller is better). Stop time runs from the zero command to 0.3 m/s, not to absolute rest. Tail time covers only 1.0 to 0.3 m/s.

| Recordings | Stops | Stop time (s) | Tail time (s) | Wheel travel (m) |
|---|---:|---:|---:|---:|
| Fit | 8 | 0.255 → 0.054 | 0.216 → 0.026 | 0.268 → 0.159 |
| Held out of the fit | 6 | 0.242 → 0.056 | 0.205 → 0.047 | 0.293 → 0.190 |
| Outside the original floor split | 4 | 0.263 → 0.050 | 0.236 → 0.034 | 0.342 → 0.229 |

**Which floor for distance?** Wheel travel does not measure wall clearance. On the existing wall-distance check from 5.41 m/s, the real car took 1.40 s and travelled 3.39 m. The variant predicts 1.425 s and 3.515 m; the original predicts 1.200 s and 3.379 m.

Keep the original floor for that distance check. These runs do not establish how either model stops on other surfaces or in reverse.

**Terminal, workspace root:** after the [simulator setup](simulator.md), replay the included measurements (no ROS or original bags needed):

```bash
python3 tools/run_analysis/validate_stop_tail.py
```

You should see `fit`, `held-out` and `additional` rows matching the table. Add `--runs /path/to/Racerbot-Car-2-Workspace/data/racerbot_runs` to extract them again from the linked revision (requires Python package `rosbags==0.10.11`).

A stop must start above 2 m/s, sustain zero through the 0.3 m/s crossing, last 0.6–3 s and have no gap above 0.1 s in either signal.

### Odometry

`/odom` speed reads 1.033 times true speed, so the simulated `/odom` does too. The speed command is scaled by 4614 / 4447.98 / 1.033 = 1.004. That follows from `vesc.yaml` commanding at 4614 eRPM per m/s while `/odom` reads at 4447.98.

### LiDAR

Noise grows with range, no beam goes missing, and the 23 beams that see the car's own rear right corner read what they read on the real car.

### The map

The saved map's walls are three cells thick at the median, one to six, and stand about 6 cm proud of where the real scans land. `tools/run_analysis/scan_map.py` rebuilds them from the fit runs' scans into two layers:

- `course_2026_10_30_scans.png` is **what beams see.** It holds the cells beams end in, with the gaps the real walls have. The gaps make the fragments the tracker mistakes for cars.
- `course_2026_10_30_scans_contact.png` is **what the car hits.** The saved walls are peeled back to where beams end, never opened, so a car cannot drive through a gap a beam slipped through.

The plant judges contact on the second layer when a track has one.

## Measured and assumed

| Value | Status |
|---|---|
| Wheelbase, width, LiDAR position | measured with a tape: [car 2](#car-2s-weight-and-body-2026-11-23) on 2026-11-23, [car 1](#car-1s-weight-and-body-2026-12-21) roughly on 2026-12-21. Steering commands still refer to 0.36 m |
| Steering limits, trim, full stick | measured: circles 2026-10-16, yaw on 2026-10-30 |
| Grip curve, steering delay, speed loop, braking, LiDAR | measured for the named floors, not universal car properties |
| Wheel/ground speed ratio | measured from November [SLAM](glossary.md#slam) tracks: rb1 1.074658, rb2 1.026149; only rb2's derived speed scales passed the November rollout rule |
| Overall length | car 2 measured, 0.495 m; car 1 **assumed** the same |
| Mass, front/rear balance | weighed per axle on both cars |
| Yaw inertia, centre of gravity height | **assumed**: F1TENTH Gym defaults (inertia scaled with the mass), never measured |
| Cornering stiffness and tyre saturation | **assumed in defaults**: Gym stiffness remains unchanged. November per-car saturating tyre fits were rejected on held-out drives; the older grip curve is floor-specific |

`python3 tools/f1tenth_sim/sim_fidelity/calibration.py --car rb2` prints the current values and their sources, including which are still Gym defaults.

## Measuring the real car from SLAM localization (November 2026)

**The short version:** match recorded laser scans to a saved map, measure how the car moved between those matches, then ask the simulator to replay the same commands. This is an offline check: it does not drive a physical car. A good match does not mean every derived speed or slip measurement is exact.

### Run the three stages

[SLAM localization](glossary.md#slam) estimates where the car was on the map. Here `loc.py` saves poses, `slam_motion.py` turns them into motion measurements, and `slam_rollout.py` compares short simulated drives with those measurements.

**One analysis terminal, from the workspace root; no drivers needed.** Use the analysis Python environment with `rosbags==0.10.11` installed and the Gym setup from [simulator.md](simulator.md).

`bagread.py` uses ROS readers when available. Otherwise it reads the bag directory with `rosbags.highlevel.AnyReader`, so the analysis can run without loading ROS into the terminal.

```bash
PY="$HOME/.local/racerbot-analysis-venv/bin/python"
OUT="$HOME/.cache/racerbot"
mkdir -p "$OUT/loc" "$OUT/slam_motion" "$OUT/slam_rollout"
RUN=data/rb2/racerbot_runs/20261111-152132
MAP=data/rb2/racerbot_auto/20261111-151026-rebuilt
"$PY" tools/run_analysis/loc.py "$RUN" --map "$MAP" --workers 1 --out "$OUT/loc"
"$PY" tools/run_analysis/slam_motion.py "$OUT/loc/20261111-152132.npz" \
  --car rb2 --json "$OUT/slam_motion/example.json" --samples
export PYTHONPATH=.sim/python:.sim/f1tenth_gym:src/gap_follow:src/pure_pursuit:tools/f1tenth_sim:tools
export NUMBA_CACHE_DIR=.sim/numba-cache
"$PY" tools/f1tenth_sim/slam_rollout.py "$RUN" --car rb2 \
  --loc "$OUT/loc" --json "$OUT/slam_rollout/example.json"
```

**Working when:** localization prints scans and beams within 10 cm; both later commands write JSON reports. A missing `rosbags` import means the analysis environment needs that pinned dependency. Missing Gym means the simulator setup is incomplete. Keep outputs in the cache, never in `data/`.

The motion tool trusts scans with at least 75% of beams within 10 cm, removes pose jumps and nearby samples, and smooths only within uninterrupted trusted stretches.

Rollouts start at least one second apart, at speeds of at least 1 m/s, and last 1, 2 or 4 seconds inside one trusted stretch. Each window gets a fresh seeded simulator and the recorded delayed commands.

### Which drives were used?

Development drives supply measurements and fitting; evaluation drives judge the frozen candidate afterward. Dates below are directory prefixes; append each listed time with a hyphen.

| Car/date | Development | Evaluation |
|---|---|---|
| rb1 20261111 / 20261116 | 153436, 153721, 155542 (November 11) | 095242 (November 16) |
| rb2 20261111 | 135934, 142254, 152132 | 135453, 140322, 141227, 142036, 142604, 152844, 154204 |
| rb2 20261030 | Not used in these fits | 184826, 183134, 181003, 181819, 184316: independent floor check |

November 11 uses the shared rb2 map in the command above. rb1 November 16 uses `data/rb2/racerbot_auto/20261116-105215-line`; October uses `data/rb2/racerbot_auto/20261030-185036-fixed`.

rb1 `153409` has no moving samples; `095058` and `095652` have no eligible rollout windows. Earlier evaluation analyses already existed, so these are not historically untouched drives.

### What did SLAM measure?

Yaw rate is how quickly the car turns. Sideslip is the angle between its heading and its direction of travel. The table uses absolute sideslip at the centre of gravity (CG), in degrees. Lateral acceleration `a_y = speed × yaw rate` is a turning-force proxy, in m/s².

| November split | Wheel/ground median | Gyro scale, bias rad/s | Gyro–SLAM RMS rad/s | CG slip at \|a_y\| 1–2 / 2–3 / 3–4 / ≥4 |
|---|---:|---|---:|---|
| rb1 dev | 1.075 | .994, +.013 | .181 | 2.1 / 2.8 / 3.1 / 3.4° |
| rb1 eval | 1.066 | .968, +.026 | .162 | 2.9 / 3.8 / 4.3 / 6.7° |
| rb2 dev | 1.026 | .983, +.007 | .156 | 1.6 / 3.2 / 2.8 / 2.1° |
| rb2 eval | 1.026 | .963, +.020 | .201 | 2.6 / 5.0 / 5.3 / 3.7° |

These are sample-weighted pooled results. Gyro agreement fits `gyro = scale × SLAM yaw rate + bias`; the RMS is the uncorrected difference. Motion summaries include sparse rb1 evaluation samples; rollout evaluation below uses only `095242`.

### How far off was the simulator?

An open-loop rollout follows recorded commands without correcting toward the measured path. RMS means root-mean-square error over a window; position error is the distance apart at its end.

These are mean window errors of the **pre-speed-change defaults**, with default tyres.

| Evaluation | Horizon | Windows | Speed m/s | Yaw rad/s | CG slip ° | Position m |
|---|---:|---:|---:|---:|---:|---:|
| rb1 November | 2 s | 44 | .361 | .335 | 7.969 | .613 |
| rb1 November | 4 s | 24 | .373 | .349 | 7.862 | 1.323 |
| rb2 November | 2 s | 450 | .314 | .315 | 4.997 | .445 |
| rb2 November | 4 s | 307 | .311 | .322 | 5.104 | .950 |
| rb2 October | 2 s | 126 | .245 | .252 | 3.194 | .449 |
| rb2 October | 4 s | 113 | .242 | .244 | 3.165 | .962 |

At high turning acceleration (\|a_y\| ≥3), the 4-second November defaults turn less than measured: yaw bias −.249 rad/s for rb1 and −.211 for rb2. Slip magnitude is lower by 4.77° and 3.72°. These gaps do not prove tyres alone caused the error.

### Tyre fit: both rejected

The existing saturating tyre model was fitted separately per car, inspired by [On-Track SysID](https://arxiv.org/abs/2411.17508). Its stiffness controls small-slip response; peak and shape control saturation. Mass, CG and inertia stayed fixed. The 2-second development objective equally weights yaw RMS/.30, CG slip RMS/.10 and position/.50 (radians, seconds and metres).

| Car | Front/rear stiffness | Front/rear peak | Shape | Held-out result |
|---|---|---|---:|---|
| rb1 | 5.153505 / 4.713262 | .398151 / .689094 | 1.537130 | 4 s position mean improves 1.323→1.276 m, but median worsens .900→1.156 m: rejected |
| rb2 | 4.333613 / 5.882537 | .529682 / .583683 | 1.672428 | November 4 s yaw .322→.325, slip 5.104→5.393°, position .950→1.228 m: rejected |

Acceptance required improved yaw, slip and position means at both 2 and 4 seconds, no worse medians, and speed no more than .02 m/s worse. Adding the external grip clamp or ProgressiveGrip worsened development loss for both cars. Neither fitted tyre model became a default. In December the same kind of tyre passed once the steering lag was fitted with it: [Do the tyres need to slide?](#do-the-tyres-need-to-slide). Full results: [tyre report](../tools/f1tenth_sim/SLAM_TYRE_FIT.md).

### Speed scale: rb2 accepted, rb1 rejected

The frozen development wheel/ground ratios are **rb1 1.0746581411238885** and **rb2 1.0261486728316354**. Wheel odometry multiplies true speed by this ratio. Command scaling is separate: recorded command eRPM gain / absolute odometry gain / ratio. That gives **1.059513 rb1** (4600/4040) and **1.010890 rb2** (4614/4447.983786), not simply the inverse wheel ratio.

Acceptance required both speed RMS mean and median to improve at 2 and 4 seconds, while yaw, slip and position means stayed within 2% of baseline.

rb2 passed November: 4 s speed mean/median .311/.289→.306/.284 m/s; signed speed bias −.066→−.042 m/s. October speed slightly worsened (.242→.243 m/s mean); it was a reported check, not an acceptance gate.

rb1 failed: 4 s speed mean/median .373/.361→.424/.415 m/s; bias +.098→+.247 m/s. Its default remains unchanged. rb2's two accepted speed scales are now its default; tyres stay unchanged. Select the old rb2 scales with `--floor pre_slam_speed_2026_11_rb2`. Full tables: [speed report](../tools/f1tenth_sim/SLAM_SPEED_FIT.md) and its linked fitting JSON.

### Car 2's weight and body (2026-11-23)

Car 2 was weighed and tape-measured on **November 23, 2026**. These values are now car 2's default in the simulator (`RB2_MEASURED` in `sim_fidelity/calibration.py`):

| What | Value | Field |
|---|---|---|
| Mass | **3.955 kg** (front axle 1.673 kg, rear axle 2.283 kg, one scale, one axle at a time) | `mass` |
| Weight split | **42% front / 58% rear**: 2.283 / 3.955 = 0.577 | `cog_front_fraction` |
| Wheelbase, hub centre to hub centre | **0.325 m** (Traxxas publishes 0.324) | `physical_wheelbase` |
| Rear hub centre to LiDAR centre | **0.265 m** | `lidar_offset_x` |
| Width, outer tyre edge to outer tyre edge | **0.27 m** | `body_width` |
| Length, bumper to bumper | **0.495 m** | `body_length` |

Yaw inertia was never measured. It is scaled with the measured mass. The padded safety envelope (`width` 0.31, `length` 0.58) is unchanged.

**How steering works with the real wheelbase.** Car 2's steering map and full-lock angles were fitted on 2026-10-16 from driven circles, using `angle = atan(0.36 / radius)`. So a command of angle `a` really means "drive a circle of radius 0.36 / tan(a)". Every controller config still uses 0.36 m (`wheelbase`), and the real car is unchanged. The simulator now turns each command into the real wheel angle that drives that same circle on 0.325 m axles, `atan(tan(a) × 0.325 / 0.36)` (`physical_steering`). It then runs the physics (CG position, tyres, grip limit) on the real axles. Car 1 has worked the same way since its [own measurements](#car-1s-weight-and-body-2026-12-21).

**What it did to the scores.** `slam_rollout.py` on the ten November 11 rb2 drives in the table above:

| Candidate | Eval 2 s yaw RMS rad/s | Eval 4 s position m | Eval high-a_y yaw bias rad/s (4 s) |
|---|---:|---:|---:|
| Before (2026-11-22 default) | .3159 | .9338 | −.2057 |
| Mass 3.955 kg only, inertia scaled with it | .3159 | .9338 | −.2057 |
| CG at 42/58 only | .3157 | .9403 | −.2069 |
| Real wheelbase only | .3248 | .9563 | −.2154 |
| **All measured values (new default)** | **.3248** | **.9631** | **−.2170** |

The fit got about 3% worse on these drives. The measurements were adopted anyway, because they are what the car is. The numbers fitted against the old geometry (tyre stiffness, friction 0.55, the grip curves) were tuned to make up for the old geometry, and they should be re-fitted on the real geometry rather than kept for being slightly closer. Mass alone changes nothing, because Gym's single-track model scales tyre force with mass.

The remaining gap is the same as before. In hard corners (|a_y| ≥ 3 m/s²) the simulator turns about **0.21 rad/s less** than measured on the evaluation drives. That points to grip at the limit, which the next fit has to address on top of these values. December 2026: that gap is on drives by other teams' code, where the car slid; on the club's own drives it is under 0.04 rad/s. See [Turning at speed](#turning-at-speed-december-2026).

### Car 1's weight and body (2026-12-21)

Car 1 was weighed with its battery in and tape-measured on **December 21, 2026**. Until then the simulator gave it car 2's old tape values and Gym's 3.74 kg. Car 1 is an older chassis, so nothing here is copied from car 2 except the length. The values are car 1's default (`RB1_MEASURED` in `sim_fidelity/calibration.py`):

| What | Value | How good |
|---|---|---|
| Mass | **4.419 kg** (it was 3.74) | scale; the two axles alone read 4.397 kg |
| Weight split | **46% front / 54% rear** (2.037 and 2.360 kg) | scale, one axle at a time |
| Wheelbase, hub to hub | **0.315 m** (it was 0.36) | rough: 43 cm over both tyres minus one 11.5 cm tyre, about ±1 cm. It may really be car 2's 0.325 |
| Rear hub centre to LiDAR centre | **0.2375 m** (it was 0.26) | rough: 23 to 24.5 cm |
| Width over the tyres | **0.29 m** (it was 0.30) | tape |
| Length, bumper to bumper | 0.495 m (it was 0.535) | **assumed** about the same as car 2's, never measured |
| BNO085 IMU | 0.315 m ahead of the rear hub, 9 cm up | over the front axle |

Yaw inertia is still Gym's, scaled with the mass. Commands still mean circles on 0.36 m axles, as for car 2.

The car's own configs, and the ROS simulator's TF, keep `laser_offset_x: 0.26`. Moving it to 0.2375 on the car changes how it brakes for walls, so that needs its own change and a floor test.

**What it did to the scores.** `slam_rollout.py`, mean window errors:

| Car 1 drives | Values | 2 s yaw RMS rad/s | 2 s position m | 4 s yaw RMS rad/s | 4 s position m |
|---|---|---:|---:|---:|---:|
| November 11 development | before | .2618 | .625 | .2623 | 1.388 |
| | **measured** | **.2765** | **.645** | **.2766** | **1.416** |
| November 16 evaluation (one drive) | before | .3352 | .613 | .3486 | 1.324 |
| | **measured** | **.3469** | **.644** | **.3587** | **1.401** |

Replay got 2 to 6% worse, as it did when car 2 got its real body, and for the same reason: the tyre and friction numbers were tuned to the wrong body. Nearly all of it comes from the wheelbase. The measurements stay because they are what the car is, and the numbers that depend on the floor are what should be refitted.

### IMU noise and knocks (2026-12-21)

`tools/run_analysis/imu_noise.py` reads what one 25 ms control tick sees, after removing the car's real motion:

| | Gyro, rad/s | Acceleration per axis, m/s² |
|---|---:|---:|
| Car 2 parked, 2 minutes (`20261221-115015-imu-stationary`) | .0010 | .030 |
| **Car 2 driving at 1.5 m/s or more** (three November 11 runs) | **.040** | **1.15** |
| **Car 1 driving** (`20261111-153721`) | **.057** | **1.45** |
| Neural Racer's training simulator until now, a guess | .005 | .15 |

Driving shakes the chip far more than its own noise does, and Neural Racer uses single unfiltered samples. So its training simulator now uses the driving values, and puts the IMU over the front axle instead of at the front bumper (`CarCalibration.imu_*`). Policies trained before this saw an IMU about 8 times cleaner than the real one. The ROS simulator (`racerbot_sim`) now has car 2's own parked noise, but does not model the shaking yet.

**Car 2 needs its own impact threshold. This is a proposal: no config changed, and impact stop stays off on car 2.**

- **Knocks:** seven by hand on the bench on December 21 peaked at 18.2, 24.2, 29.2, 36.5, 37.1, 43.4 and 44.7 m/s² (`20261221-115528-imu-bump`). Car 1's 33.7 m/s² threshold catches four of them.
- **Normal driving:** in 36 of car 2's November runs, the largest spike that cost the car no speed was 13.1 m/s².
- **Sudden losses of speed:** all nine larger spikes, 14.6 to 46.9 m/s², came with the car losing a third of its speed or more within half a second. Nobody has checked which of them were walls.

| Threshold | Knocks caught, of 7 | Sudden losses caught, of 9 |
|---|---:|---:|
| 33.7 m/s², car 1's, used now | 4 | 3 |
| **19.7 m/s²**, 1.5 times car 2's largest normal spike, as car 1's was derived | **6** | **6** |

Before anyone uses it: set it per car, keep impact stop off, and repeat the bump test with the wheels off the ground and the motors running.

### Limits before trusting these numbers

- `loc.py` predicts motion with wheel speed and gyro before correcting against scans. This is **not independent ground truth**.
- rb1 rollout evaluation is one usable drive, not a broad floor survey.
- Localization poses refer to the rear axle; the CG conversion used `l_r=.18 m` until 2026-11-23. Car 2 now uses its measured 42/58 balance, so `l_r` is about .137 m on the real 0.325 m axles, and car 1 has used .146 m since 2026-12-21 (see above).
- No steering-rack sensor was recorded. Initial steering uses command, not observed wheel angle.
- Derivatives amplify localization noise. Sparse steady windows cannot identify axle forces reliably. No result here has been validated by driving a physical car.

## Turning at speed (December 2026)

> **Answered on 2026-12-24.** The gap below was mostly steering lag, tyre stiffness and the way the samples were picked, not sliding: see [Steering that answers sooner](#steering-that-answers-sooner-car-2-2026-12-24). This section is the record of what was tried first, on the defaults of that day.

**The short version:** on the club's own drives the simulator already turns like car 2 in hard corners. The 0.21 rad/s gap reported above comes from drives by other teams' code, where the real car slid. The simulator cannot slide, and no single number fixes that. Nothing in the defaults changed.

**What was checked, 2026-12-19.** `slam_rollout.py` on the ten November 11 rb2 drives above, 4-second windows, current `main` defaults. "Hard corners" are samples with |a_y| ≥ 3 m/s². Negative yaw bias means the simulator turns less than the car.

| Drives | Who drove | Hard-corner samples | Yaw bias, rad/s | Body slip bias |
|---|---|---:|---:|---:|
| Development (135934, 142254, 152132) | `gap_follow_node`, `pure_pursuit_node` | 4,309 | **+0.016** | −1.0° |
| Evaluation 142036 | `gap_follow_node` | 1,045 | **−0.037** | −1.6° |
| Evaluation, the other six | `ftg_node`, `disparity_extender_node` (other teams) | 9,325 | **−0.235** | −3.6° |
| All evaluation | | 10,370 | −0.219 (the figure above) | |

Who drove each run is in its `auto_record.yaml`. The other teams' nodes change the steering command 7 to 11 rad/s (95th percentile) against 1 to 2 rad/s for ours, and drive faster through corners (90th percentile speed 4.3 to 4.9 m/s against 3.8 to 4.2). The real car then slides: it turns more and slips sideways more than the simulator, which at the limit can only understeer along its grip envelope ([What it cannot reproduce](#what-it-cannot-reproduce)). Their `/drive` and the mux's `/ackermann_cmd` are identical, and the VESC gains are the same as ours, so the commands are not the cause.

**What was tried.** Each candidate was written down before it was scored, and scored on the development drives first. Acceptance is this page's rule: yaw, slip and position means improve at 2 and 4 s.

| Candidate | Source | Development, 4 s: yaw RMS / position | Verdict |
|---|---|---|---|
| Default | | .2219 rad/s / .640 m | |
| No braking-cornering coupling (`longitudinal_grip_coupling` 0) | the October and November 6 floors measured none | .2331 / .867, turns too much (+0.085) | rejected |
| Centre of gravity 0.058 m and yaw inertia 0.0565 kg m² | estimates from the Traxxas parts and the added electronics, below | .2249 / .575, slip better, yaw worse at 2 and 4 s | rejected |
| Both of the above | | .2296 / .778 | rejected |
| Steering slew 4.7 rad/s (`steering_rate_max`) | Traxxas 2075 servo speed, below | unchanged; evaluation slightly worse (.3376 against .3334 rad/s) | rejected |

The steering slew candidate was formed after looking at the evaluation drives' commands, so those drives were not untouched for it.

**Where `steering_rate_max` comes from.** The simulator takes 3.2 rad/s from `vesc.yaml`'s `throttle_interpolator`, but no launch file starts that node on the car, and it is absent from every recorded run's parameters. On the car the steering servo itself is the only rate limit. 3.2 stays because 4.7 changed nothing on our own drives.

**What would fix it.** A tyre model that can slide (`sim_fidelity.tyres.TyreModel`), fitted on drives that reach and pass the limit. Ordinary laps rarely do, which is why the November tyre fits were rejected. The [staged autotester](autotester.md) drives steady circles up to 6 m/s² asked in both directions, plus speed steps, hard stops and steering steps, for exactly that fit. Reserve some of its drives as untouched evaluation before fitting anything.

### Published Traxxas figures for the chassis

Ford Fiesta ST Rally VXL, model 74276-4, from [Traxxas's product page](https://traxxas.com/ford-fiesta-st-rally-vxl-74276-4), read 2026-12-19. Measured values always win; these are sanity ranges.

| Published | Value | Car 2 measured |
|---|---|---|
| Wheelbase | 324 mm | 325 mm hub to hub (2026-11-23) |
| Track, front and rear | 281 mm | 270 mm outer tyre to outer tyre |
| Length / width / height | 535 / 281 / 206 mm | 495 mm bumper to bumper |
| Weight (as sold) | 2.77 kg | 3.955 kg with the electronics |
| Ground clearance | 21 mm | |
| Motor / ESC | Velineon 3500 Kv brushless / VXL-3s | car runs a VESC |
| Gearing | 19.69:1 internal ratio, 32-pitch spur | |
| Steering servo | Traxxas 2075, 125 oz-in; 0.17 s/60° at 6 V ([servodatabase](https://servodatabase.com/servo/traxxas/2075x)) | |
| Drivetrain | shaft-driven 4WD, sealed bevel differentials | |

Traxxas publishes no centre of gravity height, yaw inertia or tyre stiffness. The estimates in the table of candidates are: centre of gravity, the stock 2.77 kg at about 45 mm, the 0.37 kg 3S battery at 35 mm and 0.82 kg of electronics at about 110 mm, giving 0.058 m (0.05 to 0.07 m); yaw inertia, wheels at the corners, the chassis and electronics as slabs, giving 0.0565 kg m² (the default, stock Gym scaled by mass, is 0.0498). The servo's 6.16 rad/s at the output, over a wheel-to-servo ratio of about 0.76 (0.957 rad of wheel travel over 0.8 servo units), gives about 4.7 rad/s at the wheels unloaded.

## Steering that answers sooner (car 2, 2026-12-24)

**The short version:** replayed against real drives, simulated car 2 now ends up 17 to 41% closer to where the real car went after four seconds, on 43 drives from four days that were kept out of the fit. The old simulator turned too late, and its tyres were too soft with too high a limit. Fitting both together did it. Tyres that can slide added nothing measurable on top. The new numbers are car 2's default. Car 1 is unchanged. Nothing has run on a car.

**What was fitted.** `tools/f1tenth_sim/fit_replay.py` drives recorded commands through the simulated car and compares yaw rate, body slip and end position with [SLAM](glossary.md#slam). It fits six November 11 drives by our own and other teams' code, race stretches only. `replay_fast.py` does the same arithmetic as `slam_rollout.py` in compiled code, so a fit takes minutes; a test holds the two to the same numbers. Weight, balance and wheelbase are measured and were not fitted.

### What belongs to the car, and what to the floor

| Number | Before | Now | Plausible range | Belongs to |
|---|---:|---:|---|---|
| Steering command delay | 3 ticks (75 ms) | **1 tick (25 ms)** | 0 to 2 ticks | car |
| Steering servo gain | 15 /s | **25.9 /s** | 15 to 32 | car |
| Steering rate limit | 3.2 rad/s | **2.45 rad/s** | 1.8 to 2.8 | car |
| Steering trim, left of command | 0 | **0.0080 rad** | 0.004 to 0.013 | car |
| Yaw inertia (effective) | 0.0498 kg m² | **0.119 kg m²** | 0.085 to 0.125 | car |
| Friction | 0.55 | **0.477** | 0.375 to 0.60 | floor and tyres |
| Front tyre force per radian, per unit load | 2.59 | **4.41** | 3.3 to 4.6 | floor and tyres |
| Rear tyre force per radian, per unit load | 3.00 | **7.32** | 5.0 to 8.2 | floor and tyres |
| Braking's share of cornering grip | 1.0 | **0.135** | 0 to 0.4 | floor and tyres |

In code these are `RB2_REPLAY_CAR`, `RB2_REPLAY_FLOOR`, `PLAUSIBLE_CAR` and `PLAUSIBLE_FLOOR` in `sim_fidelity/calibration.py`. **On a new floor, change only the floor numbers**: `--friction` is the first one to try. The steering numbers came out the same on all four days, and the rate limit and trim agree with the floor profiles' own earlier measurements (2.5 rad/s; 0.006 to 0.012 rad).

The ranges are for testing and training against more than one plausible world: 5 to 95% over resampled drives, widened to the best value on each day.

**Command to turning, all together:** the simulated car's yaw rate followed a gentle 1 Hz steering wave 183 ms late before, and 117 ms late now. The [dataset examples](dataset-examples.md) measured 137 to 149 ms on car 2, message transport included.

### Did it hold up on drives it never saw?

The model was chosen on the fit drives, frozen, then judged once. The rule is this page's usual one: yaw, slip and position improve at 2 and 4 seconds with no median worse, and speed no worse than 0.02 m/s, on every set separately. **All four sets passed.** Mean errors:

| Kept-aside drives | Drives | 4 s windows | Position after 4 s, m | Yaw rate, rad/s | Body slip, rad | Yaw rate against the gyro, 2 s |
|---|---:|---:|---|---|---|---|
| race day, other runs | 7 | 136 | 1.04 → **0.61** (-41%) | 0.326 → **0.209** | 0.094 → **0.082** | 0.295 → **0.152** |
| October 30 | 5 | 113 | 0.98 → **0.60** (-39%) | 0.257 → **0.179** | 0.055 → **0.049** | 0.276 → **0.170** |
| November 9 | 19 | 297 | 1.39 → **0.86** (-38%) | 0.240 → **0.157** | 0.054 → **0.042** | 0.246 → **0.153** |
| November 6 | 12 | 138 | 0.84 → **0.70** (-17%) | 0.188 → **0.139** | 0.058 → **0.053** | 0.195 → **0.132** |

The last column is a check no fit used: the motor controller's own gyro instead of SLAM. The November 6 and 9 drives had never been scored before. Most of the other two sets had been, against earlier candidates.

On single drives checked in the full Gym plant, the new default also beats the November 11 and November 6 floor profiles on their own days (4 s position 0.40 against 1.10 m on `20261111-142036`). The October 30 profile is still a little closer on October 30.

### Do the tyres need to slide?

Not once the steering is right. Models were compared by refitting without one drive at a time and scoring the drive left out (lower is better; the old default scores 0.867 on the same drives):

| Model | Fit | Left-out drive |
|---|---:|---:|
| Steering numbers only | 0.735 | 0.756 |
| Friction clamp and stiffness only | 0.746 | 0.770 |
| Sliding tyres only | 0.742 | 0.754 |
| ... and yaw inertia, braking's share | 0.717 | 0.727 |
| ... and steering delay, trim, slope | 0.626 | 0.667 |
| ... and servo gain and rate (`--floor sliding_2026_12_rb2`) | 0.608 | 0.660 |
| **Friction clamp with the same steering numbers (the default)** | 0.620 | **0.660** |

Steering alone and tyres alone each get about half of the improvement, and it takes both to get all of it. With the steering right, both tyre models replay equally well, so the simpler one is the default. The sliding one also passes all four sets. Use it to see whether a driver survives a car that can let go: `--floor sliding_2026_12_rb2`, with the grip scale working on it as on any floor. Refitting grip alone on our own three drives failed two of the four sets.

### How much does grip vary?

- **By day:** the best friction was 0.40 on October 30, 0.425 on November 6, and 0.475 on November 9 and 11.
- **By how hard the car was driven:** more than by day. Drives with plenty of hard cornering ask for 0.45 to 0.55 on every day. Gentle drives ask for 0.35 to 0.45, because real tyres give way gradually and a single number cannot. **So measure a floor's grip near the limit. Gentle laps read too low.**
- **From few drives:** risky. Refitting friction on half of October 30's five drives made the other half much worse.

### The 0.21 rad/s gap, explained

[Turning at speed](#turning-at-speed-december-2026) put it down to sliding. Much of it is how "hard corner" samples are picked: by SLAM's own yaw rate, which favours moments where SLAM reads high. On those samples the gyro reads 0.02 to 0.10 rad/s lower than SLAM.

Picked evenly instead (|a_y| ≥ 3 m/s² on the average of gyro and simulator) and scored against the gyro, the old simulator did not turn too little in hard corners. It turned **too much**, by 0.03 to 0.19 rad/s. The new one is within 0.03 on race day and November 9, and still turns 0.07 too much on November 6 and 0.11 on October 30, the two days with the least grip.

### Limits

- **Yaw inertia is an effective number.** A flat slab of this car is 0.105 kg m², and the parts estimate below is 0.0565. The fit wants more on every day, so it is probably also covering tyre lag the model leaves out. Hanging the car on two strings and timing its twist would settle it.
- **Car 1:** the same numbers made its replays worse, so it keeps its own. It has four usable drives, too few for this fit.
- **Older floor profiles are unchanged.** `with_floor` puts the previous car underneath them, because that is what they were scored on. `--floor before_replay_2026_12_rb2` is the previous default.
- **No car 2 drive recorded so far is untouched any more.** Judge the next fit on new recordings.
- The trim holds until someone re-centres the steering horn.

**Reproduce it** (locate every run first, [the three stages](#run-the-three-stages)):

```bash
python3 tools/f1tenth_sim/fit_replay.py --loc "$OUT/loc" fit --model clamp --out clamp.json   # about 7 min on 4 cores
python3 tools/f1tenth_sim/fit_replay.py --loc "$OUT/loc" leave-one-out clamp.json
python3 tools/f1tenth_sim/fit_replay.py --loc "$OUT/loc" judge clamp.json
```

Every number, per drive: [replay_fit_2026_12.json](../tools/f1tenth_sim/replay_fit_2026_12.json).

## What it cannot reproduce

- **The soft end of a hard stop.** Real stops slow gently below about 1 m/s and take 1.40 s from 5.41 m/s. The model gets the distance (3.38 m) but stops in 1.20 s. A gain low enough to match the time makes ordinary driving brake too gently, and laps came out 5% fast.
- **The top speed overshoot.** The real wheels peak at 5.39-5.44 m/s, above the 5.23 the VESC limit should allow. The model stops at 5.23.
- **Open-loop speed.** Replaying real commands for 60 s with no controller, the speed error went from 0.73 to 0.82 m/s on held-out runs. In closed loop, the number that matters for lap times, sections are within 0.24 m/s.
- **Fewer false cars than real.** 17.2 per 100 s against 22.5. The rate swings from 16 to 41 between beam-layer thresholds of 25% and 28%, so treat it as good to about ±30%.
- **Different wall texture.** The simulator has more big range jumps than real scans (10.6 against 7.8 per scan) and half the lone returns (6.1 against 12.0). Real lone returns are mostly edge effects of the laser itself, not modelled.
- **A left/right grip difference.** At high asks the right side achieves 5-10% less than the left. The model is symmetric.
- **More bend flicker than real.** The simulator switches between `gap_follow` and `corner_fallback` 3.5 times per pass at the bottom-right bend, against 2.7.
- **LiDAR latency below one tick.** Real scans line up with the gyro to within 10 ms; the simulator delays them one 25 ms tick.
- **Anything about another floor.** The grip curve is this floor and these tyres on 2026-10-30.

## Car 2 floor of 2026-11-06

Select `--floor sfu_course_2026_11_06` for car 2's floor and tyres that day. This profile improves replay of real commands and completes every course 06b simulation, but **does not yet reproduce the reliable 06a hairpin turn**.

### Runs and measurement

The plant (the model of the car's response to commands) was fitted on three course 06a runs. Entire recordings were held out for validation:

| Role | Run | Controller recorded in `metadata/params` |
|---|---|---|
| Fit, 06a | `20261106-163633` | `gap_follow_node` |
| Fit, 06a | `20261106-164401` | `pure_pursuit_node` |
| Fit, 06a | `20261106-170803` | `gap_follow_node` |
| Held out, 06a | `20261106-171030` | `gap_follow_node` |
| Held out, 06b | `20261106-184753` | `gap_follow_node` through `auto_map_race_node`, mapping only |

**06b has only one held-out run and no fit run.** Grip, steering response, speed response, odometry and LiDAR noise describe the car on that floor, not its layout. Fitting those parameters on 06a therefore leaves 06b as an independent different-course check of the plant.

Run `185425` was excluded: it has pure-pursuit metadata but no LB-held samples or nonzero `/drive` speed, and its last bag reports truncation. Run `181002` used a different layout. No lap from `184753` was used to fit the plant.

`loc.py` located the five selected runs against the supplied rebuilt maps. `car_measure.py` measured only the three fit runs; the adjacent [`sfu_course_2026_11_06_measurement.json`](../tools/f1tenth_sim/sim_fidelity/sfu_course_2026_11_06_measurement.json) preserves its output.

| Measurement | Fit-only result | Profile uses |
|---|---|---|
| Grip, 2.5–3 asked | 2.441 m/s² achieved; left 2.496, right 1.650 | Symmetric curve, replay-selected scale 1.05 |
| Grip, 3–3.5 / 3.5–4 / 4–5 asked | 2.596 / 2.870 / 3.051 m/s² achieved | Measured medians at bin midpoints, scaled and capped at the request |
| Lateral grip, braking below −3 / steady ±0.5 m/s² | 2.779 / 2.647 m/s² | No longitudinal grip coupling |
| Wheel speed / scan-to-map true speed | 1.032345 | Same odometry scale |
| Straight steering trim | +0.006443 rad | Same trim |
| Simplified servo replay | 4 ticks, gain 15/s, rate 2.5 rad/s | Full plant replay selects 3 ticks; gain and rate retained |
| True-speed loop replay | Gains 7/s each way; acceleration 4, braking 3 m/s²; delay 4 ticks | Same speed loop; replay RMS 0.174 m/s |
| Hard stops | 2.63–2.66 m/s wheel speed: 0.80 s and 1.00–1.06 wheel-metres; 4.74 m/s: 1.375 s, 3.438 wheel-metres | Recorded evidence, not independent wall-distance measurements |

The whole-run `--lidar` report mixes several parked positions and gives unusably large noise estimates. A single stable window in fit run `163633`, timestamps 1794011831.129–1794011887.418, contains 2,250 scans. Its noise is 2.98 mm below 1 m and 11.87 mm beyond 4 m, with no rear-right self hits.

The window is the longest contiguous stretch below 0.01 m/s wheel speed, split whenever the median adjacent-scan range change exceeds 0.02 m. Applying `car_measure.scan_statistics` gives the committed [`stable_lidar` fixture](../tools/f1tenth_sim/sim_fidelity/sfu_course_2026_11_06_stable_lidar.json). The profile uses 3 mm base noise, the same sensor's earlier 1.5 mm/m range slope, zero dropouts and no self-hit beams.

### Fit and held-out replay

`validate_calibration.py fit-plant` replayed real commands against the gyro, using the first 60 s from the first trusted sample of each run. Selection used mean fit-run yaw-rate RMS only. The speed loop came from true-speed replay, before steering and grip selection.

A 90-candidate grid compared grip scales 0.95–1.35, linkage slopes 0.90–1.15 and delays 2–4 ticks. A 45-candidate refinement selected **grip scale 1.05, linkage slope 1.05 and 3 ticks of steering delay**. The [`replay` fixture](../tools/f1tenth_sim/sim_fidelity/sfu_course_2026_11_06_replay.json) records the axes, best candidates and scores.

The central linkage is `wheel_angle = 1.05 × command + 0.006443`, up to ±0.349 rad commands. It retains the October circle measurements at full stick and the servo endpoints. Its +0.349 command gives an **effective** wheel angle of 0.372893 rad in this plant, rather than the binned table's 0.344420 rad.

That effective linkage compensates the plant's remaining tyre dynamics. It is not a direct measurement of rack geometry. As with the October floor, the binned linkage was diagnostic evidence, not the fitting target.

| Replay measure | Before: 10-30 floor | After: 11-06 floor |
|---|---:|---:|
| Fit yaw-rate RMS | 0.1097 rad/s | 0.0993 rad/s |
| Fit speed RMS | 0.1993 m/s | 0.1806 m/s |
| Held-out mean yaw-rate RMS | 0.1213 rad/s | 0.1032 rad/s |
| Held-out mean speed RMS | 0.2259 m/s | 0.2027 m/s |
| 06a held-out yaw-rate RMS | 0.1345 rad/s | 0.1189 rad/s |
| 06a held-out speed RMS | 0.2786 m/s | 0.2365 m/s |
| 06b held-out yaw-rate RMS | 0.1081 rad/s | 0.0874 rad/s |
| 06b held-out speed RMS | 0.1732 m/s | 0.1689 m/s |

### Wall geometry and lap scores

The existing 06a scan track passed the wall check and was retained. Course 06b needed a new track, `car2_course_2026_11_06b_scans`, built with `scan_map.py` defaults from `184753`. Its centreline links to the original track's centreline.

**Wall geometry is the course's shape, not a plant parameter.** Building it from the held-out run does not contaminate the held-out check of the plant: grip, steering and speed response were fitted on 06a runs only. The 06b wall check itself is in-sample, so it is not an independent validation of map geometry.

The same check as `scan_map.py --check` used every 25th eligible scan and every fourth beam. Positive median error means the simulated wall is too close:

| Track | Contact-wall median error | Beam-wall median error |
|---|---:|---:|
| Existing 06a `_scans`, held-out `171030` | −0.3 cm | +1.8 cm |
| Original 06b, `184753` | +4.8 cm | +4.8 cm |
| New 06b `_scans`, `184753`, in-sample | +1.6 cm | +2.6 cm |

The new 06b layers reduce the bias, though they remain slightly above October's +1.0 / +2.4 cm reference. The original `car2_course_2026_11_06b` files are unchanged.

Both profiles drove each held-out run's own parameters with `--params-from --launched-code`, steering cap **0.349 rad**, six seeds 12345–12350, two workers and 115 s per seed. Before/after use identical tracks and starts. Lap times are flying laps, excluding each seed's first lap.

| Course and run | Real flying median | Before: 10-30 floor | After: 11-06 floor |
|---|---:|---:|---:|
| 06a, `171030`, speed cap 5.0 m/s | 11.50 s, 8 laps | No flying lap | 13.84 s, 16 laps, range 12.82–15.10 |
| 06a, seeds eventually wedged | | 6/6 | 5/6 |
| 06b, `184753`, speed cap 3.5 m/s | 9.14 s, 2 laps | 8.92 s, 66 laps | 9.33 s, 66 laps, range 9.20–9.54 |
| 06b, seeds eventually wedged | | 0/6 | 0/6 |
| Simulated seeds with body contact, each course | | 0/6 | 0/6 |

The current localisation and scoring give 11.505 s median for 06a, versus the earlier 11.58 s real-run reference. The rounded flying times are 11.97, 11.29, 11.57, 11.44, 11.62, 11.71, 11.37 and 11.39 s. Both references are substantially faster than the new simulation; neither was a fitting target.

**Hairpin verdict: partially improved, still not reproduced reliably.** Four seeds complete at least one lap at 0.349 rad, but only seed 12346 runs all 115 s without wedging.

Five seeds stop near x=9.37–9.68 m, y=−0.32 to −0.03 m on the hairpin approach. Completed laps are 20% slower than the current real median, so the successful laps alone must not be treated as a clean validation.

Contact comes from `FidelityPlant.chassis_contact_steps`, the harness's body-versus-wall check, never Gym's collision flag. The real-card tool's zero contact field is not an independent body-clearance measurement of the real car.

The 06a start is the supplied `9.43,1.28,101.5` past the hairpin. For 06b, the first located sample at or beyond one lap of progress in the longest LB hold is timestamp **1794019693.186**: **`0.5438070161,0.2136068187,349.25150385`** (x, y, yaw in degrees).

That 06b pose starts the first flying lap, found with `Course.project`, `Course.unwrap` and the run map's `raceline_raw.csv`. It is not the end-of-mapping `start_pose.yaml`. The simulator begins at rest at that pose and excludes its first lap.

### Reproduce the scores

**Dev-box terminal, from this repository's root folder; no drivers required.** The source runs and rebuilt maps live in the parent checkout on this box. These commands write only to scratch space; adjust `BASE` if those read-only recordings are elsewhere.

```bash
BASE=/home/bryan/racerbot-ws/.claude/worktrees/map-racer-faster-than-gap/data/rb2
R=$BASE/racerbot_runs; M=$BASE/racerbot_auto
O=.oc-runs/sim-floor-06-recheck
export RB_NO_QUEUE=1 RB_WS="$PWD"
rb python3 tools/run_analysis/loc.py "$R/20261106-163633" "$R/20261106-164401" \
    "$R/20261106-170803" "$R/20261106-171030" --map "$M/20261106-164002-rebuilt" --out "$O/loc" --workers 2
rb python3 tools/run_analysis/loc.py "$R/20261106-184753" \
    --map "$M/20261106-184753-rebuilt" --out "$O/loc" --workers 2
rb python3 tools/run_analysis/car_measure.py "$R/20261106-163633" "$R/20261106-164401" \
    "$R/20261106-170803" --loc "$O/loc" --json "$O/fit.json"
```

**Working when:** the measurement lists exactly the three fit runs and wheel-over-true near 1.0323. To replay a locked profile without another parameter search, use an empty grid; repeat with the 10-30 floor for the before column:

```bash
rb env RACERBOT_CAR=rb2 python3 tools/f1tenth_sim/validate_calibration.py fit-plant \
    "$R/20261106-171030" "$R/20261106-184753" --loc "$O/loc" \
    --floor sfu_course_2026_11_06 --grid '{}' --workers 2 --out "$O/replay.json"
rb python3 tools/f1tenth_sim/validate_calibration.py real "$R/20261106-171030" \
    --line "$M/20261106-164002-rebuilt/raceline_raw.csv" --loc "$O/loc" --out "$O/06a-real.json"
rb python3 tools/f1tenth_sim/validate_calibration.py real "$R/20261106-184753" \
    --line "$M/20261106-184753-rebuilt/raceline_raw.csv" --loc "$O/loc" --out "$O/06b-real.json"
rb env RACERBOT_CAR=rb2 python3 tools/f1tenth_sim/validate_calibration.py sim \
    --params-from "$R/20261106-171030" --launched-code --floor sfu_course_2026_11_06 \
    --track car2_course_2026_11_06a_scans --line "$M/20261106-164002-rebuilt/raceline_raw.csv" \
    --start 9.43,1.28,101.5 --seeds 6 --workers 2 --seconds 115 --out "$O/06a-after.json"
rb env RACERBOT_CAR=rb2 python3 tools/f1tenth_sim/validate_calibration.py sim \
    --params-from "$R/20261106-184753" --launched-code --floor sfu_course_2026_11_06 \
    --track car2_course_2026_11_06b_scans --line "$M/20261106-184753-rebuilt/raceline_raw.csv" \
    --start 0.543807016147227,0.21360681867323164,349.25150384970954 \
    --seeds 6 --workers 2 --seconds 115 --out "$O/06b-after.json"
rb python3 tools/f1tenth_sim/validate_calibration.py table \
    real="$O/06b-real.json" after="$O/06b-after.json"
```

**Working when:** replay prints yaw RMS near 0.103 rad/s and speed RMS near 0.203 m/s; the final table prints a 9.33 s simulated median. The 06a run should reproduce the reported wedges, not six clean seeds. Warnings for empty sector bins are expected; those bins are not used in these verdicts.

To rebuild 06b's layers in scratch space and repeat its in-sample wall check, use the same terminal:

```bash
rb python3 tools/run_analysis/scan_map.py "$R/20261106-184753" \
    --map "$M/20261106-184753-rebuilt" --loc "$O/loc" --out "$O/06b-walls" \
    --check "$R/20261106-184753"
```

**Working when:** contact and beam medians print +0.016 m and +0.026 m. The committed [`laps` fixture](../tools/f1tenth_sim/sim_fidelity/sfu_course_2026_11_06_laps.json) contains the scores, per-seed outcomes, start selection and wall checks. No raw bags or localisation arrays are committed.

### Limitations

- **06a still fails the intended hairpin validation.** Better open-loop replay has not made the closed-loop trajectory match. Steering and grip remain symmetric; the measured left/right difference is large in some bins. No parameter was retuned toward a lap time or a successful seed.
- **Effective linkage is model-dependent.** It absorbs remaining tyre-model error. Commands beyond ±0.349 rad use earlier circle measurements and are unvalidated on this day's floor.
- **Braking is fitted to true-speed replay, not a new wall-measured stop.** The tool's synthetic 5.41 m/s wheel-speed stop grows from 3.38 to 5.02 m with the new speed loop. Neither figure is a validation against a 6 November stop from that speed; the fit run's largest recorded stop starts at 4.74 m/s on the wheels.
- **06b has two real flying laps.** Its 66 simulated laps reuse one measured layout; this is a plant cross-check, not broad evidence across floors. Wall residuals remain centimetre-scale and were checked on the same run used to build the walls.
- **LiDAR texture and mounting effects remain approximate.** The noise slope is retained from the same sensor's October measurement. The 10-30 bend-flicker box does not cover these courses, so its empty flicker scores are omitted.
- **Mass, inertia and cornering stiffness retain the base calibration's assumptions.** This profile does not turn those defaults into measurements.

### Regression checks and deliberate breaks

`test_floor_2026_11_06.py` reconstructs the grip curve and linkage from recorded measurements and replay selection, checks every override's source, and drives the actual plant at a crawl. The new contact layer is checked against an independently loaded image distance transform.

| Test name after `test_november_` | Break observed to fail |
|---|---|
| `split_and_sources_exclude_both_validation_runs` | Added held-out `184753` to the fit tuple |
| `grip_reconstructs_the_measured_bins_and_replay_scale` | Made `with_floor` return the plain base; separately raised grip scale by 10% |
| `linkage_and_delay_follow_gyro_replay_not_binned_rack` | Made `with_floor` return the plain base |
| `speed_loop_and_odometry_follow_true_speed_measurement` | Same plain-base stub |
| `sensing_and_braking_coupling_have_measured_sources` | Same plain-base stub |
| `floor_reaches_the_plant_and_new_track_contact_layer` | Same plain-base stub; plant rack settled at 0.100 instead of 0.111443 rad |

Each break failed under both car selections in the tool test runner. All breaks were reverted before the final suite run.

**Dev-box terminal, repository root:** the full simulator suite compares the mirror with a real [node](glossary.md#node), a running ROS program, so `drive_intent` must be built in this checkout's overlay. `rb` sources that overlay and isolates the ROS graph.

```bash
RB_NO_QUEUE=1 RB_WS=$(pwd) rb colcon build --symlink-install --packages-select drive_intent
RB_NO_QUEUE=1 RB_WS=$(pwd) rb python3 -m pytest tools/f1tenth_sim/tests/ -q -p no:cacheprovider
```

**Working when:** the build finishes with one package and pytest reports **572 passed**, including all 12 new cases (six tests under two car selections). Without that local build, two existing node-parity cases fail to import `drive_intent`; no test was changed to bypass them.

## Measuring a new floor

1. Drive at least six runs on it, including some hard corners and one hard straight-line stop from over 3 m/s, and save a map.
2. Locate every run: `python3 tools/run_analysis/loc.py <runs> --map <map>`.
3. Split them: fit runs and held-out runs, with the stop in each if you can.
4. Measure: `python3 tools/run_analysis/car_measure.py <fit runs> --json fit.json`, and `--lidar` on a run where the car sat still for a while.
5. Rebuild the walls: `python3 tools/run_analysis/scan_map.py <fit runs> --map <map> --out tools/f1tenth_sim/maps/<name> --check <held-out runs>`.
6. Add a `Floor` to `FLOORS`, with a source for every number, and fit the grip scale and steering delay with `validate_calibration.py fit-plant`.
7. Score it on a held-out run with `validate_calibration.py`, as in [Did it drive like the car?](#did-it-drive-like-the-car).

<details>
<summary>The tools, one line each (safe to skip)</summary>

| Tool | Does |
|---|---|
| `tools/run_analysis/car_measure.py` | Wheel over-read, `/odom` yaw against the gyro, steering trim and lag, the grip curve by side, the speed loop, hard stops; `--lidar` for noise, dropouts and self hits |
| `tools/run_analysis/scan_map.py` | Rebuilds a map's walls from where real scans landed, in a beam layer and a contact layer |
| `tools/f1tenth_sim/validate_calibration.py real` | Scores located runs: laps, sections, bend flicker, false movers, scan texture |
| `validate_calibration.py sim` | Drives the simulator on a run's launched settings and scores it the same way |
| `validate_calibration.py fit-plant` | Ranks plant settings by replaying real commands against the gyro |
| `validate_calibration.py table` | Prints scored cards side by side |

</details>

## The 2026-11-11 race-day floor (car 2)

`sfu_course_2026_11_11_rb2` is measured from the race-day runs `20261111-152132`, `-135934` and `-142254` (`car_measure.py`, `grip_truth.py`, `fit-plant`); the evidence sits beside it as `sfu_course_2026_11_11_rb2_{measurement,replay}.json` and `sfu_course_2026_11_11_grip_rb2_vesc.json`. Three things differ from the 11-06 floor.

Those recordings also hold stalls, short moves and pickups. Which stretches of every race-day recording are real driving is in [`data/race_days/2026-11-11-uvic/`](../data/race_days/2026-11-11-uvic/README.md) (`race_segments.py`); new race-day fits should use only its `race` stretches.

- **The grip curve falls past its peak.** On the gyro basis the car delivers 2.94 m/s^2 at 3.75 asked and 2.71 at 4.38. `ProgressiveGrip` refuses a falling table by default; the floor sets `grip_curve_falls=True`. The curve is the gyro-basis median per asked bin (bins of 10 or more samples, never above the request), times **1.15**, because the plant's own tyres understeer on top of it.

  **What the floor is calibrated on, and what it is not.** It is calibrated on flying-lap time and braking: at 1.15 the cap-on flying lap is 9.95 s against the real 10.05 s, braking lag and deceleration match (acceptance B), and the open-loop yaw RMS is better than the 11-06 floor. **The 152132 launch run-wide is NOT reproduced**: from s = 8.1 m with the online cap off the simulated car reaches 4.74 and 5.09 m/s at s = 10 and 11 against the real 4.28 and 4.75 and makes contact at s 11.7 to 12.0 in 6/6 seeds. That run is not a valid target either, because the real car's online cap was still binding at s = 8 to 9.5 (a steering of 0.10 rad gives a 3.33 m/s cap). The grip scale lies between 1.10 (flying lap 10.12 s) and 1.25 (best open-loop yaw RMS, flying lap 9.69 s); 1.15 is where the flying lap is closest to the car's without being slower than it. The six cells and the rule are in `sfu_course_2026_11_11_rb2_replay.json` (`closed_loop_selection`).

  **A measured acceleration table did not help.** `Calibration.accel_by_speed` (opt-in, no floor sets it) replaces the speed loop's acceleration ceiling by a table against wheel speed. `tools/run_analysis/accel_by_speed.py` measured rb2's from the three race-day runs: p75 of the wheel acceleration per speed bin, where the command is 0.5 m/s or more above the wheels, is non-monotone (4.26, 2.23, 3.26, 4.18, 4.58, 4.36 m/s^2 for bins 0-1 to 4-4.5; nothing above 4.5), and where the loop is saturated (command 1.0 m/s above) the capability is about 6 to 7 m/s^2 up to 4 m/s. The slow real gains at 3.25 to 4 s were command-limited. With that table the simulated launch from s = 8.1 m was faster, not slower: 4.87 and 5.10 m/s at s = 10 and 11 against the real 4.28 and 4.75, with contact at s about 11.5 in 6/6 seeds, so no floor uses it.
- **The speed loop** is `car_measure.py`'s fit on the three runs: accel gain 10, accel max 4, brake gain 5, brake max 4, 4 ticks.
- **Braking lag.** `tools/run_analysis/braking_lag.py` measures the delay that best aligns `/drive` speed with wheel speed on rising and on falling commands, and the deceleration in the hardest braking zones. On `152132` the real car gives 0.2375 s and 0.2375 s, and 2.98, 2.90, 2.79 m/s^2. `tests/test_floor_2026_11_11_rb2.py` replays the run's commands (fixture `sfu_course_2026_11_11_rb2_braking.npz`) and holds the floor within 0.05 s and 0.3 m/s^2 of those.

`tools/f1tenth_sim/start_replay.py` starts the map racer at a recorded pose (at rest, or already moving with `--start-s/--start-speed/--start-right/--start-heading-error`), prints speed and cross-track at chosen arc lengths per seed, and has `--online-lateral 99` (the online curve cap off), `--grip-scale` and `--grip-coupling`. `--check-profile-alone` drives a speed plan with the cap off from standing starts round the line and flying laps and exits 1 on any contact: the gate for a new plan.

## Speed on the calibrated floor

Run on 2026-10-31, after validation passed. Each row is 30 seeds in both directions: 60 laps from a standing start, on `course_2026_10_30_scans` with the floor profile.

"Time trial" is `aim_depth_bias 1.0` with opponent awareness off, as `time_trial:=true` sets.

| Settings | Clean laps | Lap | Closest body to wall |
|---|---|---|---|
| Shipped default (opponent awareness on) | 60/60 | 20.71 s | 9.1 cm |
| Time trial, lateral 3.0, steering 0.349 rad (shipped `time_trial:=true`) | 59/60 | 18.10 s | 1.4 cm |
| Time trial, lateral 3.5, steering 0.349 | 53/60 | 17.86 s | 0.4 cm |
| Time trial, lateral 3.0, steering 0.436 | 59/60 | 17.88 s | 4.3 cm |
| **Time trial, lateral 3.25, steering 0.436** | **60/60** | **17.74 s** | 4.2 cm |
| Time trial, lateral 3.5, steering 0.436 | 59/60 | 17.75 s | 3.3 cm |
| Time trial, lateral 3.75, steering 0.436 | 60/60 | 17.80 s | 3.5 cm |

A first pass at 6 seeds also ran lateral 4.0: 5 of 12 clean at steering 0.349, 9 of 12 at 0.436.

**What it says.** The steering limit is the lever. At 0.349 rad the car runs out of lock in the tight bends when allowed more lateral acceleration.

At 0.436 rad, full stick, lateral 3.25-3.75 all lap in about 17.75 s. Past that, the VESC's 5.04 m/s limit and the line cap the lap, not grip.

Opponent awareness costs about 0.5 s on one car (20.25 s without it, 6-seed pass), from the false cars.

**The fastest settings the measurements support:** time trial with `max_lateral_accel 3.25` and `max_steering_angle 0.436`, 17.74 s in the simulator against 20.6-20.9 s driven on 2026-10-30. Lateral 3.5 and 3.75 are no faster in the simulator, only closer to the wall.

**The risk, stated plainly.** The closest the body came to a wall in 60 laps was 4.2 cm, and the simulator puts walls within about 2 cm of the real ones. The real car may touch a wall. Steering 0.436 rad is full stick: the servo reaches it on both sides, but autonomy has never commanded it. These are not shipped defaults; the floor decides.

## Trying it on the floor

This needs `main` from 2026-11-01 or later built, because `time_trial:=true` arrived then. Put the car on a stand first, so the wheels are off the ground.

**Terminal 1, once:** update and build.

```bash
cd ~/racerbot-ws && git pull
source /opt/ros/jazzy/setup.bash && colcon build --symlink-install --packages-select gap_follow
```

**Working when:** colcon ends with `Summary: 1 package finished`.

**Terminal 1:** the hardware. Leave it running.

```bash
source /opt/ros/jazzy/setup.bash && source ~/racerbot-ws/install/setup.bash
ros2 launch f1tenth_stack bringup_launch.py
```

**Working when:** the log settles with no `[ERROR]` lines. `ros2 run racerbot_doctor doctor` in another terminal names anything that is not up.

**Terminal 2, step 1:** shipped time trial, capped at the speed the course was driven at on 2026-10-30.

```bash
source /opt/ros/jazzy/setup.bash && source ~/racerbot-ws/install/setup.bash
ros2 launch gap_follow gap_follow_launch.py time_trial:=true max_speed:=3.5
```

**Working when:** the wheels turn only while LB is held. Then on the floor, it laps.

**Terminal 2, step 2:** the fastest settings above, full speed. Stop step 1 with Ctrl+C first.

```bash
ros2 run gap_follow gap_follow_node --ros-args \
  --params-file $(ros2 pkg prefix --share gap_follow)/config/gap_follow.yaml \
  -p aim_depth_bias:=1.0 -p enable_opponent_awareness:=false \
  -p max_lateral_accel:=3.25 -p max_steering_angle:=0.436
```

**Working when:** the `gap_follow` [node](glossary.md#node) (the running program) logs that it is waiting for LB, and the car laps when LB is held.

**If it doesn't:** a refused parameter stops the node at start with the reason. Check the spelling of each `-p`.

Every run is recorded by bringup's `auto_record`. Compare it with `laps.py` from [course-analysis.md](course-analysis.md): the simulator says 17.74 s.

### Where the LiDAR sits (fixed 2026-11-29)

Gym's car state is the centre of gravity, not the rear axle. `lidar_offset_x` (0.26 m, 0.265 m on car 2) is measured from the rear axle, but until 2026-11-29 the simulator added it to the centre of gravity. So every scan came from a point `lr` too far forward: 0.18 m on car 1 and 0.137 m on car 2. `env_components` now subtracts `lr` for every calibrated run on both cars (`plant.lidar_mount_x`), and the ROS bridge's `measured_lidar_mount` defaults to true. The neural racer's GPU sim already did this.

The same frame rule applies to poses. `FidelityPlant.reset()` and `truth()` are the centre of gravity, while SLAM, the particle filter and every recorded pose are `base_link`. Use `plant.state_poses_from_base_link(poses, lr)` to start a car where a recording had it.

Lap times measured before the fix moved. Car 1's simulated gap follow lap on the race-day course went from about 11.74 s to 11.98 s (real: about 11.5 s, run `20261111-153721`).

## Simulator numbers elsewhere that are now out of date

- [gap-follow.md](gap-follow.md), "Speed on the real course", Results: the course lap times (21.3-22.1 s new default, 18.8-19.3 s time trial) and the friction 0.55/0.42 rows were measured on the plain calibration. On the floor profile the same settings lap in 20.71 and 18.10 s (standing start).
- [../tools/f1tenth_sim/README.md](../tools/f1tenth_sim/README.md): the speed loop and friction fitted to run `20261019-200703` still describe that floor; the floor profile overrides them for this one.
- [sim-fidelity-audit.md](sim-fidelity-audit.md): findings F2-F4 (no friction limit, no ellipse) describe the plain calibration and still hold there.

## Safety

The simulator is not the floor. Bring any setting from this page to the car in the order in [writing-your-own-node.md](writing-your-own-node.md#testing-before-its-on-wheels):

1. Wheels off the ground first.
2. Then the floor, at low speed.
3. The driver holds LB the whole time, ready to let go. LB is the deadman button on the F710 controller: releasing it stops every autonomy [node](glossary.md#node) (a program that drives the car), because each one refuses to drive without a live hold. That is what stops the car when the simulator was wrong.
