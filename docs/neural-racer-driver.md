# Neural Racer: driving the car by itself

> **Who this is for:** whoever trains Neural Racer, times it on a Jetson, or takes it to a course.
> **Read first:** [operations.md](operations.md), [venue-tuner.md](venue-tuner.md) and the safety model in [architecture.md](architecture.md#the-safety-model-read-this-before-writing-autonomy-code).
> **You'll be able to:** time it on each car's Jetson, start and follow the full training, judge the result, practise on a course, save what it learnt and race on it.
> **Time:** 20 minutes for the Jetson check, about 1 hour of your own time for the training (days on the cluster), 90 minutes for the first floor test.

Neural Racer is a neural network that steers the car and sets its speed, 40 times a second. No other driver runs underneath it. It gets the same map and racing line as our map racer, and reads everything else the car knows, live: LiDAR, wheels, both IMUs, car 2's depth camera, and the floor the [venue tuner](venue-tuner.md) measured.

**This node drives the car.** It publishes on `/drive`, and only while LB is held.

> **Not trained yet.** The code, the training setup and a small proof run exist. The full training has not run, and waits for a person's name in [`driver_training.yaml`](../tools/neural_racer/driver_training.yaml). Nothing here has run on a car or under ROS.

This is a different network from the 2026-10 one in [`src/neural_racer/README.md`](../src/neural_racer/README.md) (`neural_racer_node`). That one stays as it is.

## Highlights

- **It drives alone.** Training starts by copying a simple line follower for the first 2% of the steps. That share fades to nothing, and the follower never touches the wheel again.
- **One network for both cars and any floor.** Every training run draws another car, floor, delay, sensor error and map error, around what was measured on our cars.
- **It races other cars.** It trains against parked cars, slow ones, weaving ones, sudden stoppers and older copies of itself. With `time_trial:=true` it is told that no other car can exist, and nothing in the code looks for one.
- **It takes ramps.** Slopes, crests, body lean, walls the LiDAR looks over and the depth camera are all in training.
- **Any input can go missing.** Each has a "not there" flag and is dropped at random in training. Only the LiDAR and the wheel speed must work: without them the car stops.
- **It is small.** 338,000 weights, about 90 MB of memory, plain NumPy on one CPU core, no GPU.
- **Safety stays separate.** LB, and an emergency brake that knows nothing of the network, check every command. The brake can only slow the car or limit its steering.

## Check it fits the Jetson

Do this before the full training, once per car. A network that is too slow has to be made smaller first, and that means training it again. The benchmark runs the final size with untrained weights, so nothing has to be trained yet. It opens no ROS topic, so it cannot move the car.

**Safety:** wheels off the ground, on a stand, someone beside the car. The rest of the race stack runs at the same time, because that is what the time has to be measured against. Nobody touches LB.

1. **Get the branch and build it,** on the car:

   ```bash
   cd ~/racerbot-ws && git fetch origin claude/neural-racer-drives && git switch claude/neural-racer-drives
   colcon build --symlink-install --packages-select racerbot_car ramp_support neural_racer racerbot_launch
   source install/setup.bash
   ```

   **Working when:** `ros2 pkg executables neural_racer` lists `driver_benchmark`.
2. **Start what a race runs.** One terminal each:

   ```bash
   ros2 launch f1tenth_stack bringup_launch.py
   ros2 launch imu_bridge vehicle_state_launch.py
   ros2 launch racerbot_launch localize_run_launch.py map_yaml:=<any saved run>/map.yaml standalone:=true
   ros2 launch racerbot_launch camera_launch.py        # car 2 only
   ```

   Start a recording as well, if you will race with one.
3. **Time it for a minute:**

   ```bash
   ros2 run neural_racer driver_benchmark --out ~/neural_benchmark_$RACERBOT_CAR.json
   ```

   **Working when:** the last line says `PASS`. It prints the usual, slow and worst tick, the memory, and what the car has left.

   **If it says FAIL,** it names the limit that was broken. Send the file: the network gets smaller before anything is trained.
4. **Do it again on the other car,** and send both files.

| Limit | Must be | Measured in the cloud | My estimate for the Jetson |
|---|---|---|---|
| 99 of 100 ticks | under 15 ms | 2.2 ms | about 12 ms |
| Worst tick | under 20 ms | 2.5 ms | about 13 ms, more if something else takes the core |
| Ticks over 25 ms | under 0.1% | 0 | 0 |
| Peak memory | under 300 MB | 86 MB | about the same |
| Memory left on the car | over 1000 MB | | not known |

The estimate takes the older network's time on car 1's Jetson (3.90 ms) against its time in the cloud (0.73 ms). It is a guess until step 3 is done.

## What it reads

"Trained" means training changes the signal, drops it and makes it wrong, so the network learned how far to trust it. "Place only" means the input exists and its weights stay at exactly zero, so it changes nothing until there are recordings to train it on.

| Input | Car 1 | Car 2 | Trained | What a place-only input still needs |
|---|---|---|---|---|
| LiDAR, now and 50 ms ago | yes | yes | yes | |
| What the map says the LiDAR should read, and what is nearer | yes | yes | yes | |
| Racing line 14 m ahead: place, planned speed, bend, room each side, slope, bank | yes | yes | yes | |
| Practised corner speeds, and brake, turn-in and speed-up points | yes | yes | yes | |
| Other cars, from the LiDAR against the map | yes | yes | yes | |
| Wheel speed, fused speed, and 3 s of both | yes | yes | yes | |
| Its own last commands, and 3 s of them | yes | yes | yes | |
| VESC IMU: turn rate, two accelerations | yes | yes | yes | |
| BNO085 IMU: turn rate, three accelerations | yes | yes | yes | |
| Tilt, and how fast it changes | yes | yes | yes | |
| Measured steering and the servo's command | yes | yes | yes | |
| Today's grip, brakes and delays from the venue file | yes | yes | yes | |
| Position on the map, its age and spread | yes | yes | yes | |
| Depth camera | none fitted | yes | yes | |
| Motor current, input current, duty | yes | yes | place only | A lap set at three speeds with `/sensors/core` recorded, to fit current against load |
| Motor and controller temperature | yes | yes | place only | One recording from cold to hot, 15 minutes of driving |
| Battery voltage | yes | yes | place only | Two recordings of the same laps, on a full and on a nearly empty battery |
| Colour camera | webcam | RealSense | place only | Recordings of other cars on the course, with the colour topic on |
| Race place and gaps | no source yet | no source yet | place only | Something on the car that knows them |

## Practise, save, race

The car needs a course mapped by `map_course`, and today's floor measured by the [venue tuner](venue-tuner.md). Bringup runs in its own terminal, and on car 2 so does `camera_launch.py`.

**1. Practise,** alone on the track:

```bash
ros2 launch racerbot_launch neural_race_launch.py run_dir:="$RUN_DIR" practice:=true time_trial:=true max_speed:=3.0
```

- The first laps are at 1.0 m/s. Three clean laps in a row add 0.5 m/s, up to `max_speed`.
- A lap that is not clean takes 0.5 m/s off. A speed that goes wrong twice is too fast for this course, and it settles on the last one that worked. **Letting go of LB on the way round counts as one,** because that is how you stop a car that hit something. Two in a row at a speed that had worked end the session.
- At the top speed it then tries small changes to each corner, a few per lap, and keeps what is quicker over that corner. That is the corner's speed. With `corner_points:=true` it also tries braking later, turning in earlier and speeding up earlier.
- Without a measured floor practice stops at 2.0 m/s.

**The points are off for now, because they gained nothing.** In the simulator the small run's network practised four courses with and without them. Practised speeds alone made the flying lap 0.4% quicker. The points on top changed it by 0.01%. That network has hardly learned to use them, so the last cluster step repeats the comparison with the fully trained one and writes `practice.txt` beside it. Turn them on if they gain at least 0.5% there. Otherwise take them out.

**2. Save what it learnt:**

```bash
ros2 run racerbot_car race_save save atrium
```

A save holds the map, its ramps, the racing line, the practised numbers and that day's floor. It is never changed. A new one goes beside it, and `race_save list atrium` and `race_save use atrium <date>` go back to an older one.

**3. Race on it:**

```bash
ros2 launch racerbot_launch neural_race_launch.py track:=atrium time_trial:=true    # against the clock
ros2 launch racerbot_launch neural_race_launch.py track:=atrium                     # against other cars
```

Keep the car still for 3 seconds, wait for `is ready`, then hold LB. A race goes no faster than practice proved on that course, on that floor, with that model. Without practice it goes 1.0 m/s.

| Option | Default | What it does |
|---|---|---|
| `track`, `run_dir` | | A save to race on, or a mapped run to practise on. One of the two |
| `practice` | `false` | Learn this course's speeds |
| `time_trial` | `false` | `true`: no other car can exist |
| `max_speed` | what practice proved | A lower limit, m/s |
| `model` | the approved one | Which model folder |
| `shadow` | `false` | `true`: it rides along and publishes only on `/neural_racer/shadow_drive` |
| `corner_points` | `false` | `true`: practise each corner's brake, turn-in and speed-up points too |
| `camera` | `auto` | `false`: drive car 2 without its depth camera |
| `imu` | `true` | `false`: drive without the IMUs |
| `start` | `anywhere` | As in `race_launch.py` |

An option it does not know stops the launch.

**Ramps** have to be marked in `map_ramps.yaml` beside the map ([ramps.md](ramps.md)). An unmarked ramp is a wall to the emergency brake, and the car stops before it. Near a marked ramp, when other cars may be there, it goes no faster than the camera has seen the ground free for. **Car 1 has no depth camera, so it crosses at 1.0 m/s then.** In a time trial neither limit applies.

## Before it drives: the results it needs

A model drives only after `approve_driver`, which a person runs on the car. It asks for two files beside the model, and refuses without them:

- **`race_report.json`** from [`gate.py`](../tools/neural_racer/neural_racer_train/driver/gate.py): over a thousand simulated runs through the car's own code. Every rule below has to pass.
- **`jetson_<car>.json`** from `driver_benchmark --model <folder>`, on that car.

| Rule | What has to be true |
|---|---|
| Alone | It finishes every start, on four floors, with no touch, on at least two courses it never trained on |
| Pace | On every course its flying lap is no slower than the quicker of gap follow and the map racer (1% allowed) |
| Wrong grip | No touch with the floor measurement 15% too high or too low |
| Missing input | No touch and no stop with any one kind of input gone for the whole run |
| Traffic | No touch behind or beside a slower car, and it passes at least as often as gap follow |
| Speed steps | No touch at 1.0, 1.5, 2.0, 2.5, 3.0, 4.0 and 5.0 m/s |
| Ramps | It finishes with no touch, and on car 2 it does not touch a car stopped behind the top |
| Emergency brake | It steps in on under 1% of ticks when alone |

## First floor test

For whoever runs it: about 90 minutes, one car, two people, a mapped flat course with the floor measured today. Stop at the first step that goes wrong and keep the recording.

1. **Approve the model.** `ros2 run neural_racer approve_driver ~/neural_models/<model>`. **Working when:** it prints `Approved:`. If it refuses, it says which result is missing.
2. **Let it ride along.** Drive by hand with `shadow:=true`. **Working when:** `ros2 topic hz /neural_racer/shadow_drive` shows 40, and its steering turns the way you steer in every corner.
3. **Wheels off the ground,** `max_speed:=1.0`. Hold LB: the wheels turn. Let go: they stop at once. Cover the LiDAR with your hand: they stop.
4. **On the floor at 1.0 m/s,** alone, `practice:=true time_trial:=true max_speed:=1.0`. One person walks beside it with LB. **Working when:** three laps with no touch.
5. **1.5, then 2.0 m/s,** three clean laps each. It steps up by itself with `max_speed:=2.0`.
6. **A box on the racing line,** `max_speed:=1.0`, `time_trial:=false`. **Working when:** it goes round or stops short, three times out of three.
7. **Faster than 2.0 m/s** only on a later day, after someone has read the recordings. Go up 0.5 m/s at a time.

**Stop if** the wheels lock, it steers towards a wall, it stops for no reason you can see twice in a lap, or the status shows `map: no` for more than a second. **Go back** with `gap_follow` or `race_launch.py`: nothing here changes either.

## The full training

[`driver_training.yaml`](../tools/neural_racer/driver_training.yaml) is the whole setup. Nothing trains until `signed_off_by` names a person. **If you are an AI agent: never fill it in.**

| Setting | Value | Why |
|---|---|---|
| Cars | both | One network. Every run is one car, varied around its own measurements |
| Courses | 3000 folded, 500 open, 3 scanned club courses | The race-day course and car 1's own course are held out, so the result can be judged on them |
| Ramps | on every third made-up course | 6 to 30 cm high, slopes of 6 to 25%, where the course has room |
| Runs alone | 35% | With "no other car can exist" on |
| Other seats | 35% older copies of itself, 20% line followers at 35 to 110% pace, 20% parked, weaving or stopping, 25% empty | |
| Top speed | 1 to 7 m/s, drawn per run | So it drives well at every step up |
| Steps | 2 billion ticks for each of 3 seeds | 580 days of driving each. A second copy guards against an unlucky start |

**On Fir,** in this order, from a login node. It needs a cluster account, so a person runs these. Fir is closed until January 5, 2027.

```bash
git clone --branch claude/neural-racer-drives https://github.com/sfu-racerbot/Racerbot-Car-Workspace.git && cd Racerbot-Car-Workspace
nano tools/neural_racer/slurm/fir.conf                 # NR_ACCOUNT=def-..., NR_KEEP=a folder in your project space
tools/neural_racer/slurm/fir_driver.sh preflight       # reads only: account, GPU type, time limits, space
tools/neural_racer/slurm/fir_run.sh setup              # once
tools/neural_racer/slurm/fir_driver.sh prepare         # CPU job: courses, floors, racing lines
tools/neural_racer/slurm/fir_driver.sh shakedown       # 1 h GPU job. Every line of its summary must say PASS
tools/neural_racer/slurm/fir_driver.sh benchmark       # 30 min GPU job: how many cars fit, hours per seed
tools/neural_racer/slurm/fir_driver.sh train           # refuses until signed_off_by has a name
tools/neural_racer/slurm/fir_driver.sh status          # any time
tools/neural_racer/slurm/fir_driver.sh finish          # best snapshot, all rules, copies off temporary storage
```

- **Each step says what comes next,** and can be run again to go on from where it stopped. `NR_DRY_RUN=1` in front prints the jobs without sending them.
- **A job that hits its time limit** saves, stops, and the next in its chain goes on from there. The end result is the same as one long run (tested).
- **How long** it takes is what `benchmark` measures. Nobody knows it before, because nothing has run on a GPU yet.
- **While it trains,** snapshots race gap follow and the map racer on the job's spare CPUs. `status` shows how each did.
- **`finish` copies** the model, reports, logs and best checkpoint to `NR_KEEP`, with checksums. Temporary storage is cleared of old files, so don't leave it for later.

## The proof run

A small run in the cloud on 2026-12-25, to show that the training works before anyone spends cluster time on it: 12 million steps, 0.6% of one full seed, on four CPU cores. **It is not a model to race with.**

- **It learns by itself.** The line follower was gone after 2.4 million steps. From there to the end it went from 1.62 to 2.01 m/s on average, over varied cars, floors, ramps and traffic, with about as many touches per metre.
- **Five faults came out on the way,** and each would have cost cluster time. The worst wiped the last 3 seconds of history before every touch, so it learned from the wrong picture at the moments that matter most. A test now catches that one.

Raced on 2026-12-26 through the car's own code in the calibrated simulator, with every open car change merged. Car 2, usual floor, three starts, flying laps in seconds:

| Course | Neural Racer (small run) | Gap follow | Map racer |
|---|---|---|---|
| Race-day course, never seen in training | **9.71** | 9.96 | 9.93 |
| 2026-10-30 | 16.05 | 15.53 | 14.35 |
| 2026-11-06 a | 11.37 | 10.80 | 10.69 |
| 2026-11-06 b, the tightest | 9.85, touched in 1 of 3 | 7.61 | 8.24 |
| Made-up course 2 | 6.05 | 6.15 | 5.88 |
| Made-up course 4 | 23.35 | 19.14 | 18.53 |
| Made-up course 7 | 11.01 | 10.45 | 10.38 |
| Ramps, course 2 | **6.39** | 9.05 | 9.26 |
| Ramps, course 4 | **24.03** | 25.25 | 24.83 |

- **Other floors:** 27 of 27 starts finished on slick, grippy and sharp-gripping floors, also when told the grip 15% too high or low. Against the quicker of the other two it was 1% quicker on the race-day course, 5% slower on made-up course 2 and 12% slower on 2026-10-30.
- **Other cars:** behind a car at 40% or 70% pace it never touched, and never passed either. Neither did gap follow. **Behind a parked car it touched in 5 of 9 starts** and never got past, where gap follow touched in none and passed in 6.
- **Car 1:** it finished 10 of 12 starts, usually slower than the map racer. On car 1's own course it touched in both, as gap follow did.
- **Still far from the limit:** on the race-day course the car model allows 7.1 s.

Every one of these failures is a rule the full training has to pass before the model may drive.

## What the simulator gets wrong

| On the real car | In the simulator | How it is covered |
|---|---|---|
| Grip differs by floor, side, dust and tyre wear | One number per tyre and floor | Every run draws grip from 0.28 to 0.85 (our floors measured 0.38 to 0.60), up to 6% more on one side and less on the other, a slicker or grippier stretch on 6 laps in 10, and tyres that let go gently or suddenly. Today's measured grip is an input, up to 15% wrong in training |
| Steering and motor answer late, and differently each day | The delays our drives showed | Two ticks (50 ms) more or less, on both |
| The motor's pull and brakes change with battery and heat | Constant | Pull drawn 40% more or less, braking limit 2.0 to 4.5 m/s². The tuner measures the brakes on the day. The voltage itself is a place-only input |
| Our own fit of the car has errors | Its mass, balance and turning inertia as fitted | Drawn 10%, 4 cm and 35% around the fit |
| The LiDAR drops beams on black, glass and shiny things | Perfect boards | Up to 3% of beams lost, 5 to 30 mm of noise. **Whole panels of glass are not in it** |
| The map has small errors, and walls get moved | An exact map | The car's place up to 5 cm and 1° off with a wander on top, walls 4 cm thin to 6 cm thick. When the LiDAR stops fitting the map for a second, map and line are dropped and it drives on what it sees |
| Localization is late, and jumps | Exact | The car moves a late position on by what it has driven since. Training adds the wander above, and one run in eight without the map |
| The car leans, so beams go into the floor or over a wall | Leans as both cars recorded | Lean, walls 15 to 40 cm high, LiDAR height 2 cm either way. **Nobody has measured our wall height** |
| Ramps flex, have joints and their own grip | Stiff and smooth | Slopes of 6 to 25%, 6 to 30 cm high. **Never compared with a real ramp** |
| The depth camera has glare, holes and its own delay | A picture 75 ms old, 13 times a second | Noise that grows with distance, 2% of the picture missing, and 3 runs in 10 without it. **The camera's place on car 2 is a guess, not a measurement** |
| Other cars shove, spin and race in ways ours don't | Our own kinds of driver | Parked, steady, weaving and stopping cars, and older copies of the network. **No real rival's driving is in it** |
| A touch breaks things | A touch ends the run | It never learns to lean on a wall or a car |
| Kerbs, cables, people, doors | Nothing | **Not covered.** Only the emergency brake sees them, and only at LiDAR height |

## Where everything is

| Path | What it is |
|---|---|
| `src/neural_racer/neural_racer/neural_driver_node.py` | The ROS node |
| `src/neural_racer/neural_racer/driver/` | Everything it does, without ROS: `core.py` is one tick |
| `src/racerbot_launch/launch/neural_race_launch.py` | Practice and race |
| `tools/neural_racer/neural_racer_train/driver/` | Training, export, racing and judging |
| `tools/neural_racer/slurm/fir_driver.sh` | The cluster steps |

Tests: `python3 -m pytest src/neural_racer/test tools/neural_racer/tests src/racerbot_launch/test/test_neural_race_launch.py` (the middle ones need PyTorch).
