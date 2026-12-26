# Neural racer training

> **Who this is for:** whoever trains, evaluates or extends the neural racer — on FIR or a CUDA workstation.
> **Read first:** [the neural racer plan](../../docs/superpowers/specs/2026-10-23-neural-racer-plan.md) (Part A for the design, Part B for the phases), and [slurm/README.md](slurm/README.md) for submitting jobs.
> **You'll be able to:** run every training stage, evaluate snapshots in the referee, pick a release, and export it for the car.

This folder trains the policy that `src/neural_racer` runs on the car. Nothing here is built by `colcon`, and nothing here can move the car.

> **Training the network that drives by itself with the course map?** That is `neural_racer_train/driver/`, set up in `driver_training.yaml`: [docs/neural-racer-driver.md](../../docs/neural-racer-driver.md). The rest of this page is about the older league pipeline.

For laptop-only evaluation on recorded commands, see [Score Neural Racer on recorded drives](../../docs/neural-racer-real-runs.md).

## Highlights

- **A batched simulator that matches the referee.** `gpu_sim/` runs about 16k races at once in PyTorch. Over 10 s of driving it matches the calibrated CPU simulator (`FidelityPlant`, `car` profile) to within 2 cm and 0.5°. Its dynamics match gym's own functions to 1e-9.
- **The car's code is the spec.** The batched observation and safety wrapper import every constant from `src/neural_racer` and are tested against its NumPy code to 1e-6. The exported network is tested against the car's NumPy forward pass to 1e-5.
- **A league that never forgets.** Matchmaking uses PFSP over every archived snapshot, with a 10% uniform floor, plus a scripted pool that fades to a 3% floor. Snapshots are never deleted, and a static test enforces that.
- **Generalization by construction.** Tracks come from two procedural generators (smooth loops and rounded polygons with real straights and hairpins), replayed by prioritized level replay. 20 held-out procedural tracks and the 4 real course maps are refused by the training pool.
- **Releases chosen in the referee, never in training.** The exported NumPy policy races the real `gap_follow` mirror and `pure_pursuit` on held-out tracks. Matchups stop early once they're statistically settled, the ranking uses Nash averaging, and a worst-case veto applies.

## Layout

| Path | What it is |
|---|---|
| `neural_racer_train/gpu_sim/` | the batched simulator: dynamics, actuation, LiDAR, IMU, contact, race and reward, observation, safety |
| `neural_racer_train/tracks.py`, `track_pool.py`, `plr.py` | track generators and checks, the GPU track pool, prioritized level replay |
| `neural_racer_train/model.py`, `ppo.py` | the student, teacher and critic; PPO |
| `neural_racer_train/teacher.py`, `distill.py`, `league_learner.py`, `benchmark.py` | the Slurm stages (trainer contract in `slurm/README.md`) |
| `neural_racer_train/archive.py`, `matchmaking.py`, `opponents.py`, `scripted.py` | the league |
| `neural_racer_train/referee.py`, `eval_worker.py`, `selection.py` | evaluation and release selection |
| `neural_racer_train/export.py`, `heldout.py` | export for the car; the held-out set |
| `neural_racer_train/driver/`, `driver_train.py`, `driver_eval.py`, `driver_training.yaml` | the network that drives by itself: courses, simulator, training, export, racing, the pass rules, simulated practice |
| `heldout.yaml` | the held-out tracks and their digests. Never train on these |
| `check_mutations.py` | proves the key tests fail against a deliberate break |
| `tests/` | the test suite |

## Ramps

`BatchedRaceSim(..., terrain=TerrainParams())` trains on ramps, with the tilt the car would report in `sim.tilt`. How to put
ramps on tracks, what it costs and what is a guess: [docs/ramps.md](../../docs/ramps.md).

## Running the tests

PyTorch is needed. On the Jetson it isn't installed system-wide, so install it privately into a folder that's ignored by git. This is for tests only; nothing on the car uses it.

**Terminal 1** — from the workspace root:

```bash
PYTHONPATH=~/racerbot-ws/.sim/pip python3 -m pip install --target .torchenv "torch==2.5.1"
PYTHONPATH=.torchenv python3 -m pytest tools/neural_racer/tests/ -v
```

**Working when:** 94 tests pass in about 3.5 minutes on the Jetson's CPU.

**If it doesn't:** the parity tests need the pinned gym. Run `tools/f1tenth_sim/setup.sh` once.

## Club-map diagnosis and the calibrated retraining setup

**Where the current model loses time or fails.** `neural_racer_train.diagnose` races an exported model and `gap_follow` solo on the club's SLAM courses, each on the profile of the car that mapped it, and records what the safety wrapper did every tick. Measured 2026-11-22 for the shadow model `a0eef2af0a3757b6` with its own wrapper, including the swept-path braking cap (both are on the `neural-racer/model-a0eef2af0a3757b6` branch, not yet on main); 3 laps, seeds 0-2, cap 5.05 m/s, mean lap:

| Course | Car | Neural | gap_follow | What limits the model |
|---|---|---|---|---|
| car1_course_2026_10_26 | rb1 | 3/3, 11.90 s | 3/3, 12.09 s | its own speed into the last corner (27-30 m) |
| room_2026_07_27 | rb1 | 3/3, 6.63 s | 3/3, 7.45 s | cornering cap, 30 % of ticks |
| course_2026_10_30 | rb2 | 3/3, 20.77 s | 3/3, 21.37 s | its own speed at 29-31 m and 38-41 m (1.2-1.5 m/s) |
| car2_course_2026_11_06a | rb2 | **0/3, stuck at 6.3 m** | 3/3, 14.82 s | braking cap holds 0 m/s while the network asks 0.9 m/s |
| car2_course_2026_11_06b | rb2 | 3/3, 10.08 s | 3/3, 10.47 s | its own speed at 4-6 m |
| car2_course_2026_11_11 (race day) | rb2 | **0/3, stuck at 5.9 m** | 3/3, 14.83 s | braking cap holds 0 m/s while the network asks 0.5 m/s |

Where it finishes it is faster than `gap_follow`; most remaining loss is the network's own slow corner entries. It never finishes the two tight car 2 courses: it slows into a narrow section until the swept-path braking cap reads no room and stops it, and the policy never steers to a clear arc. That needs retraining on those geometries, not a wrapper change.

```bash
RACERBOT_CAR=rb1 python3 -m neural_racer_train.diagnose \
    --model <exported model dir> --out /tmp/nr_diag   # report.md, summary.json, runs.json
```

**The retraining setup** is `retrain_calibrated.yaml` (arXiv 2504.02420's recipe):

- **Car:** the batched simulator is built on the selected car's own calibration (`from_calibration(car_id)`), one run per car.
- **Steering delay:** every profile spreads it one tick either side of the selected car's own. Until 2026-12-24 `wide` used 2 to 4 ticks for both cars, and car 2's is 1. Policies trained before then learned a car 2 that steers later than the real one.
- **Narrow randomization** (`randomization: fitted`): friction, tyre stiffness, CoG height and inertia within ±10 % of that car's fit, servo gain ±5 %, steering-gain error ±3 %, steering, speed-loop and IMU lag one tick either side of the measured delay. `wide` keeps the old spread (friction 0.40-1.10). `floors` (2026-12-24, nothing trained with it yet) is for one car on any floor: friction 0.35-0.90 and tyre stiffness ±30-35 %, wide enough for every floor measured on car 2 and grippier ones, with the car's own steering kept near its fit ([ranges](../../docs/sim-calibration.md#what-belongs-to-the-car-and-what-to-the-floor)).
- **Club courses:** four club SLAM courses are pinned in the training pool with their real walls (`tracks.from_gym_map`). `heldout.yaml`'s `club_holdout` keeps the race-day course out of training; the pool refuses it.
- **Scripted opponents:** league matches against the scripted pool start at a 30 % share and fade to 10 % (was 15 % to 3 %).
- **Sign-off gate:** `teacher`, `distill` and `league_learner` take the file with `--retrain-config` and refuse it until `signed_off_by` is set. Nothing trains by default.

```bash
python3 -m neural_racer_train.retrain --config retrain_calibrated.yaml   # dry run: checks, builds the sim, steps it, prints the plan
```

To train with it on Fir, follow [Calibrated retraining](slurm/README.md#calibrated-retraining-retrain_calibratedyaml) in `slurm/README.md`.

## The stages, in order

| Stage | Command (`python -m neural_racer_train.<stage> --run-dir DIR ...`) | Plan phase |
|---|---|---|
| `benchmark` | `--counts 4096,8192,16384,32768` | 3 |
| `teacher` | `--steps 2e9 --seed N` | 5 |
| `distill` | `--teacher <teacher>/checkpoints/latest.pt` | 6, after Phase 0's IMU gate |
| `league_learner` | `--role main0 --archive <dir> --init-from <distill>/checkpoints/student_final.pt` | 8 |
| `eval_worker` | `--archive <dir> --workers N` (started by the Slurm job on spare cores) | 9 |
| `selection` | `--crossplay <archive>/eval/crossplay.jsonl --panel gap_follow pure_pursuit --out selection_report.json` | 9 |
| `export` | `<checkpoint.pt> <out_dir>` | 6, 9 |

On FIR, use the scripts in `slurm/`. They pass the trainer contract's arguments for you.
