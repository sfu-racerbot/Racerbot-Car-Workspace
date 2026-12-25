# Ramps

> **Who this is for:** anyone racing or training on a course with ramps.
> **Read first:** [simulator.md](simulator.md), if you want to run one in the simulator.
> **You'll be able to:** say what a ramp does to the car, describe one, drive it in either simulator, and test it on the floor.

RoboRacer courses can have ramps now. This page says what a ramp does to our cars, how the simulators drive one, and what nobody has measured yet.

**The test ramp** used everywhere below is 1.2 m long and 18 cm high: a 15 % slope, 8.5 degrees.

## What a ramp does to the car

- **The LiDAR sees a wall that is not there.** The LiDAR looks straight ahead, 11 to 14 cm above the floor. On the flat in front of the test ramp its beams hit the slope 73 cm past the foot (car 2) and the drivers read a wall right across the track. Coming down, the beams hit the floor ahead, with the same result.
- **On the way up it sees no walls.** The beams point over the course walls, and those directions read as open.
- **Stopping takes longer downhill.** Gravity takes 1.5 m/s² away from 4 m/s² of braking on a 15 % slope, so a stop from the same speed is about 1.6 times as long.
- **A fast crest lifts the wheels.** Tyres in the air neither steer nor brake.

## Describing a ramp

`src/ramp_support` holds the one description that the simulators, the course map and the drivers share. It needs no ROS.

A ramp goes straight, right across the track, with flat floor before and after it:

```yaml
# <map name>_ramps.yaml, beside <map name>.yaml
ramps:
- name: test ramp
  x: 4.2          # map position of the middle of its foot, where the climb starts (m)
  y: -5.5
  yaw_deg: 0      # the way it climbs, map degrees
  up: 1.2         # length of the climb, the flat top and the way down, measured along the floor (m)
  top: 1.0
  down: 1.2
  height: 0.18    # m
  width: 2.0      # m, wide enough to reach both walls
```

A missing or misspelt key stops the program that reads the file, because a ramp the drivers silently do not know about is worse.

## In the simulators

Both simulators drive ramps, with the same model:

| Simulator | Turn it on with | Used for |
|---|---|---|
| CPU ([tools/f1tenth_sim](../tools/f1tenth_sim/README.md)) | `FidelityPlant(..., terrain=Terrain(ramps))` | testing the drivers |
| Batched ([tools/neural_racer](../tools/neural_racer/README.md)) | `BatchedRaceSim(..., terrain=TerrainParams())` with `TrackPool(..., max_ramps=2)` | training Neural Racer |

Without `terrain`, none of this code runs and flat results are what they were.

What the model does:

1. **Tilt.** Each axle rides the ground on a spring, so the nose comes up as the front wheels meet the slope and an axle can leave the ground.
2. **Forces.** Gravity pulls along and across the slope. Tyre grip follows the load on each axle: light over a crest, none in the air.
3. **Motor.** The speed controller needs a moment to learn a climb. Its measured acceleration and braking limits still hold, which is what makes the downhill stop longer.
4. **LiDAR.** Every beam is followed in 3D until it meets the ground, another car or a wall. Walls have a height (30 cm unless you set it), so beams can pass over them.
5. **Lean.** In a corner the body leans outward on its springs and takes the LiDAR with it (see below).
6. **IMU.** `sensing.TiltImu` gives the accelerometer and gyro readings of the tilted car, with the errors found below.

### For training

- `tracks.with_ramps(spec, rng)` puts one or two ramps on a generated track, on its straighter parts, with slopes from 6 to 25 %. The up and down slopes differ.
- `sim.tilt` is the nose-up and left-up angle the car would report (rad), with the recorded error and one tick of delay. `sim.scan_kind` says what each beam hit, for scoring only: the real car does not know it.
- `sim.cast_from(forward, up, directions)` follows any rays from any point on the car, for a camera.
- Cost: about 1.5 times a flat step (4.1 against 2.6 ms for 48 races of 2 cars, on 4 CPU threads).

Two things differ from the flat simulator even with no ramp on the track:

- A launch from standstill gets going one tick (25 ms) sooner. The flat simulator copies a quirk of the gym that would leave a car on a slope unable to start.
- A car told to stop is held once it is slower than 0.1 m/s. The flat one creeps on for up to 3 cm.

## Driving a course with ramps

**Off unless you ask for it, and never run on a car yet.** Do the [floor test](#floor-test) first. LB is needed as always.

| Driver | Command |
|---|---|
| Gap follow | `ros2 launch gap_follow gap_follow_launch.py ramps:=true max_speed:=1.0` |
| Map racer, a saved run | `ros2 launch racerbot_launch race_launch.py run_dir:=<folder> ramps:=true` |

On car 2, start the RealSense first: `ros2 launch racerbot_launch camera_launch.py`. Start with the car **standing on the flat**: that is where it learns what level is.

`ramps:=true` does three things:

1. It starts `ramp_node`, which publishes a cleaned scan on `/scan/ramps` and a speed limit on `/ramp/state`. It never publishes a drive topic.
2. It points the driver at both. Every speed the driver sends is held to the limit, and the car stops if `ramp_node` goes quiet for 0.3 s.
3. It takes gravity out of the forward accelerometer on a slope, for `/odom/fused`.

Without it the drivers run as they did before.

Neural Racer does not use it yet. It can read the same two topics with `ramp_support.core.RampLimit`. Its safety wrapper stops when more than 30 % of the beams have no return, and cleared beams have none.

### How it decides

- **Only the camera says that ground is ground.** A LiDAR return is taken out only where the RealSense sees drivable ground at that spot and beyond it.
- **When the camera is unsure, the brake wins.** The return stays, and the driver brakes for it as it does today.
- **A car standing past the top is put back.** From the slope the LiDAR looks over it, but the camera sees it, so it goes into the scan.
- **The speed fits what was seen.** Near a ramp the car can always stop within the ground that the camera has seen, slope included.
- **A lost sensor slows or stops the car:**

| Lost | On a slope | Near a ramp, level | Elsewhere |
|---|---|---|---|
| Camera | stops | 1 m/s | normal |
| IMU | 1 m/s | 1 m/s | 1 m/s |
| Both | stops | stops | stops |

- **3 m/s at most on the whole course** (`top_speed` in `src/ramp_support/config/ramps.yaml`). The camera sees the foot of a ramp 2.5 to 3 m ahead. On a ramp about as high as the LiDAR, the beams can pass right under a car standing on top. Without this limit gap follow met one at up to 2.4 m/s in the simulator.
- **Marked ramps** also set a speed for the crest, so that a wheel never flies more than 30 cm. Unmarked crests are taken at 2 m/s or less.

### Car 1 has no depth camera

By default its scan is left alone, so it drives as it does today. `unconfirmed_speed: 1.0` in `ramps.yaml` lets it creep over on tilt and map alone. It cannot see a car standing past the top and bumps into it at about 1 m/s, so use it **only when it is alone on the course**.

### What the simulator says

Car 2, 12 courses with ramps from 8 to 25 %, 18 cm high (one 10 cm, one a 30 cm bridge). `tools/f1tenth_sim/ramp_trials.py`, 2026-12-25.

| | Today's drivers | With `ramps:=true` |
|---|---|---|
| Gap follow, two laps | 14 of 24 runs finish, 9 touch a wall | 24 of 24, none touch |
| Map racer, two laps | 14 of 24 finish, the rest stop for the ramp for good | 24 of 24, none touch |
| Gap follow, a car stopped on or just past the ramp | touched in 71 of 192 tries, at up to 4.9 m/s | 0 of 192 |
| Map racer, the same | touched in 58 of 192, at up to 3.5 m/s | 0 of 192 |
| Gap follow, a lap with no ramp | 13.5 s | 17.4 s |
| Map racer, a lap with no ramp | 17.2 s | 18.8 s |

- **It is slow.** The last two rows are the price of the 3 m/s limit. On top of that, a ramp costs gap follow about 3 s and the map racer about 7 s, most of it at 0.5 m/s near the top.
- The courses the other way round: 26 of 26 single laps finish.
- With the ramps marked on the map as well: 13 of 13.
- With the camera bolted on up to 3° crooked: 16 of 16 laps finish, and 0 of 48 stopped cars are touched.
- Car 1 today finishes 24 of 26 single laps, and gap follow touches a wall twice. With `unconfirmed_speed: 1.0` it finishes 26 of 26.

The map racer here follows a perfect position. On the car the particle filter gives it, and nobody knows how well that holds on a ramp.

## Floor test

About 30 minutes, with car 2, two people and a ramp: 1.2 m long and 18 cm high, up and down, as wide as the track. Stop at the first thing that differs from what is written here.

**Measure first**, and put the numbers in `src/racerbot_car/cars/rb2/calibration/ramps.yaml` and `src/ramp_support/config/ramps.yaml`:

- the LiDAR's height above the floor, at its beam window
- the RealSense's lens: height, distance ahead of the rear axle, and tilt
- the height of the course walls

**1. Push it over by hand, motor off.** Run bringup, `imu_bridge vehicle_state_launch.py`, `racerbot_launch camera_launch.py` and `ramp_support ramp_launch.py`. Stand the car on the flat for 5 s, record `/scan /scan/ramps /ramp/state /imu/data /odom` and both depth topics, then push it over slowly, both ways.

- `nose_up` in `/ramp/state` is about +0.15 going up, −0.15 coming down and 0 on the flat. **A wrong sign, or 0 on the slope, means that the IMU mount is wrong:** stop there.
- `/scan` shows a wall across the track before the ramp, and `/scan/ramps` does not.
- `ramp_node`'s log says the camera is ok, with pictures less than 150 ms old.
- Nothing scrapes at the foot or the top.

**2. Stand it on the slope** with the joystick: LB held, stick centred. Does it hold, or roll back? The simulators say that it holds.

**3. Someone stands past the top** where the LiDAR looks over a box as big as a car. `/scan/ramps` must show the box as the car is pushed up the slope.

**4. Drive it alone at 1 m/s:** gap follow with `ramps:=true max_speed:=1.0`, a hand on LB. Three times each way.

**5. Unplug the camera** while the car stands on the slope, gap follow running and LB held. It must not move.

**6. A box past the top,** still at 1 m/s. It must stop before the box. Then the box on the slope, and then before the foot. Only then go faster, 0.5 m/s at a time.

## How well the tilt is known

Checked on five recorded runs from 2026-11-11, both cars, on a level floor, where the true tilt is zero. The tilt was worked out from the IMU and the wheel speed.

| | Nose up | Sideways |
|---|---|---|
| Error while driving, one standard deviation | 1.4 to 1.8° | 1.0 to 2.5°, with the lean below taken out |
| 95 % of the time within | 2.5 to 3.5° | not used by the drivers |

An error fades in about 0.45 s. The BNO085's own tilt output was worse while driving: 4 to 9° at the 95 % mark. The simulators use 1.5° and 1.7° with the 0.45 s.

## The body leans in corners

The same recordings show both cars leaning **outward by about 1° for each m/s² of cornering**, up to 4 to 6° in the hardest turns. This comes from the gyro, so it is the body really turning over and not the cornering force fooling the accelerometer.

At 5.5° of lean, the LiDAR's plane rises 10 cm for each metre towards the inside of the corner, and falls as much towards the outside. So in a hard turn on a flat floor:

- the inside beams can pass over a low wall
- the outside beams can hit the floor from about 1.1 m on

That fits what car 2 recorded at the U-turn on 2026-11-11 (runs 142036 and 142254). While it leaned 3 to 4°, the inside wall jumped from 0.5 m to more than 5 m away, then to no return at all. A 4° lean clears a wall about 1.3 m away only if that wall is under 20 cm high, so **measure the wall height** to confirm it.

## Not measured, or not modelled

These are guesses until somebody checks them on a car:

- **The suspension** (5 Hz, half damped), and so how far a wheel leaves the ground after a crest.
- **Whether a stopped car holds on a slope** or rolls back. The simulators hold it.
- **How fast the speed controller learns a climb** (0.2 s).
- **The height of the course walls.** The simulators use 30 cm.
- **Car 2's LiDAR height.** 11 cm is from the documentation. Car 1's 14 cm was taped on 2026-12-21.

The simulators leave out:

- a track that crosses under a bridge
- the underbody touching a crest
- curved or banked ramps, and the fully 3D off-road course planned for ICRA 2027
- weight moving to the rear axle on a climb (3 % at 15 %)
- what a ramp does to the [particle filter](localization.md), which works out the car's place on the map. It still gets the raw `/scan`, so in the map racer watch the position on the ramp
- a real RealSense: glare, dark or shiny ramps, and its true delay

## Checks

| Test file | What it holds the code to |
|---|---|
| `src/ramp_support/test/test_geometry.py` | the test ramp's own dimensions |
| `src/ramp_support/test/` (the others) | scans, pictures and motions worked out by hand |
| `test_ramp_node.py`, `test_gap_follow_ramps_node.py`, `test_ramps_node.py`, `test_vehicle_state_ramps_node.py`, `test_ramps_flag.py` | the ROS nodes and launch files. **Run so far only against stand-ins for ROS:** run them on a machine that has it |
| `tools/f1tenth_sim/ramp_trials.py` | not a test: the laps and stopped cars above, to run again after a change |
| `tools/f1tenth_sim/tests/test_terrain.py` | plane geometry, Newton's laws, a 1 mm ray march, the flat simulator |
| `tools/neural_racer/tests/test_terrain.py` | the CPU simulator: a drive over two ramps within 3 cm, 0.05 m/s and 0.5° |
