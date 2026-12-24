# The venue tuner: measure today's floor, then set the drivers from it

> **Who this is for:** whoever sets up a car at a new venue, or on a floor that changed.
> **Read first:** [autotester.md](autotester.md), [operations.md](operations.md) and the safety model in [architecture.md](architecture.md#the-safety-model-read-this-before-writing-autonomy-code).
> **You'll be able to:** let the car find this floor's cornering and braking limits, look at the settings it proposes, approve them for the day, and go back in one step.
> **Time:** 15 minutes per car at a venue once you know it; about an hour for the first floor test below.

The grip, the steering and the brakes depend on the floor, so one set of driver settings cannot fit every course. The tuner drives the car to its grip limit in small steps, on circles both ways and in straight stops, and works out what gap follow and pure pursuit may ask for on that floor. It writes a **draft**. No driver uses it until a person approves it.

**This node drives the car, up to the point where the tyres let go.** It publishes on `/drive`, and it moves only while LB is held.

## Highlights

- **It measures the limit itself, not a guess below it.** On a 1 m circle the car goes 0.1 m/s faster at a time. It is at the limit when two steps in a row corner less than 30% of what the extra speed asked for. It backs off at once, then climbs once more to confirm.
- **It believes the car, never the command.** Cornering is the gyro's turn rate times ground speed. Ground speed comes from the LiDAR, and wheel speed is corrected to it.
- **It tells the causes apart.** Turning less than the steering asks is the front sliding: that is the limit. Turning more is the rear letting go: the session ends there, with straight wheels and a full stop. In a stop, wheels slower than the ground are the tyres' limit. A stop that gets no harder with the wheels still gripping is the motor controller's.
- **Every number comes with a range**, and every driver setting is taken from the careful end of it, less a 15% margin.
- **A person decides.** The file has the reason beside each value. It counts for one car, for one day.
- **Without a file, nothing changes.** Every driver loads exactly what it always has.

**Limits, plainly:** simulator-tested only. The node has never run on a car or under ROS: there is no ROS install where it was written. It needs a calibrated gyro, wheel speed within 15% of the truth and room to slide in. Car 1 has none of the calibration yet ([below](#what-each-car-needs-first)).

## What it drives

| Test | What the car does | What it gives | Room |
|---|---|---|---|
| Steering steps | Straight at 1.5 m/s, then the wheels 0.2 rad each way, six times | Steering delay, wheel speed against the LiDAR, the LiDAR's own delay | 6.6 m clear ahead (car 1: 6.8 m) |
| Left circle, right circle | One lap at 1.0 m/s, then faster in steps to the limit, twice | Cornering limit each way, understeer | 3.4 m clear all round the circle's centre (car 1: 3.7 m) |
| Stops | From 2, 2.5 or 3 m/s, whichever fits, asking 0.5 m/s² more each time | Braking limit and what sets it, braking delay | 4.4 to 8.7 m clear ahead |

A clear floor of **7 × 7 m** does all of it (car 1: 7.5 × 7.5 m), with walls, boards or boxes round it for the LiDAR to measure against. The car asks to be moved six or seven times. It drives for about two minutes in all.

The tests are in [`limit_test.py`](../src/car_explorer/car_explorer/limit_test.py), on top of the autotester's room checks and guard. The numbers are worked out in [`venue_fit.py`](../src/car_explorer/car_explorer/venue_fit.py).

## What each setting does

Read from the code, not from the names. Two settings share a name and mean different things.

| Setting | What the driver does with it | Set to |
|---|---|---|
| `gap_follow` `max_lateral_accel`, `pure_pursuit` `max_lateral_accel` | Caps speed at √(limit ÷ curvature) of the steering it is **commanding** | 85% of the weaker side's lowest value, less what the car turns and goes beyond its commands |
| `auto_map_race` `profile_max_lateral_accel`, `…_right` | Plans the racing line's corner speeds, left and right | 85% of that side's lowest value |
| `pure_pursuit` `arc_braking_decel`, `auto_map_race` `profile_max_brake` | The braking the car **assumes it has** when it decides how fast it may go | 85% of the lowest value, and only ever **lower** than the car's own |
| `gap_follow` `braking_latency_sec`, `pure_pursuit` `arc_braking_response_sec` and `following_response_sec`, `auto_map_race` `profile_speed_delay` | How late braking is assumed to bite | The measured delay (0.20 s more for following), and only ever **higher** than the car's own. For gap follow and for following a car, poor brakes add to it as well |
| `gap_follow` `adaptive_grip_ceiling` | How far adaptive grip may raise the cornering limit while driving | Never above the measured setting |
| `pure_pursuit` `delay_lqr.actuation_delay` | The steering delay the controller predicts through | The measured delay, if the car's own is outside its range |

Left alone on purpose:

- **`gap_follow` `max_braking_decel`** and **`pure_pursuit` `following_brake`** have a second job. The first also sets how far gap follow's arc guard looks, so lowering it bends the car away from tight corners: in the simulator, on slick floors, that put it into a wall on one course in 5 of 6 runs. The second is also what the car ahead is assumed to brake with. When the brakes are poorer than these assume, the tuner lengthens the delay beside them instead, so that no stop is ever assumed shorter than measured, up to 5 m/s.
- **`pure_pursuit` `max_braking_decel`** (8.0) only shapes how fast the speed command may fall. It is not a promise about the floor.
- **Understeer** is measured and recorded, but no driver uses it yet. `pure_pursuit`'s understeer table has never been tested in the simulator.
- **Gap follow's near-wall speeds and clearances.** They depend on the walls, not on the floor.

Cornering settings stay between 1.0 and 4.0 m/s² whatever is measured. The bounds are in [`venue.py`](../src/racerbot_car/racerbot_car/venue.py), and a file outside them stops the launch.

## How well it measures

[`tune_check.py`](../tools/f1tenth_sim/tune_check.py), 2026-12-24: random simulated floors and cars the tuner had never seen. Grip from 0.25 to 0.70, where the club's floors measured 0.375 to 0.60. Sliding or sharp tyres, left and right up to 12% apart, wheels that can lock, other steering and braking delays, sensor noise, and gyro, wheel-speed and LiDAR timing errors.

| | Car 2, 30 floors | Car 1, 16 floors |
|---|---|---|
| Sessions with a result | 30 | 14 |
| Wall contact | 0 | 0 |
| Cornering limit, each side | 4% low on average, worst 10% low to 3% high | 4% low, worst 8% low to 1% high |
| Truth inside the cornering range | 93% | 100% |
| Careful end of the cornering range | Never above the truth: 88 to 99.8% of it | Never above the truth: 89 to 98.7% of it |
| Braking limit | 1% low, worst 20% low to 7% high | 5% low, worst 18% low to 3% high |
| Braking delay | 0.01 s long, worst 0.06 s short to 0.09 s long | 0.02 s long, worst 0.05 s long |
| Drive time | About 2 minutes | About 2 minutes |

- **It reads slightly low on tyres that slide.** They go on gaining a little past the point where the tuner calls it the limit. That errs on the careful side.
- **Car 1's two without a result** ran out of room: once on the grippiest floor, once in a stop with weak brakes. Both stopped clear of the walls and wrote nothing.
- **When the rear lets go first, the car does spin.** On 20 more floors with tyres made that way, all 20 sessions ended with no result and no wall contact, but the car turned 20 to 150 degrees sideways before it stopped. Nothing in the readings gives that away beforehand. That is what the clear floor is for.

These are simulated cars. The simulator's tyres were fitted to car 2's drives, and car 1 borrows them. Real floors have dust, seams and slopes that none of this has.

## Does it make the cars faster or safer?

**Safer on slick floors. Not faster overall.** [`venue_compare.py`](../tools/f1tenth_sim/venue_compare.py), 2026-12-24: the tuner measured six simulated floors, then car 2 raced alone on four club courses with the settings it wrote. Each floor was also raced with 15% less and 15% more grip than on the day it was measured. That is 864 runs of three laps, half on today's settings.

| Floor (grip) | Driver | Lap time, tuned against today | Slowest case | Laps finished, of 108 | Runs that hit a wall, of 36 | Closest to a wall |
|---|---|---|---|---|---|---|
| Slick, sharp tyres (0.30) | Gap follow | 8% slower | 19% slower | 83 → 108 | 0 → 0 | 5 → 7 cm |
| | Map racer | 9% slower | 15% slower | 54 → 108 | **18 → 0** | Contact → 15 cm |
| Slick, sliding tyres (0.30) | Gap follow | 13% slower | 20% slower | 82 → 108 | **4 → 0** | Contact → 7 cm |
| | Map racer | 8% slower | 13% slower | 66 → 108 | **12 → 0** | Contact → 11 cm |
| Low (0.39) | Gap follow | 1% slower | 8% slower | 108 → 108 | 0 → 0 | 11 → 11 cm |
| | Map racer | 7% slower | 11% slower | 108 → 108 | 0 → 0 | 5 → 14 cm |
| Usual, sliding tyres (0.48) | Gap follow | 1% faster | 5% slower | 108 → 108 | 0 → 0 | 14 → 15 cm |
| | Map racer | 3% slower | 5% slower | 108 → 108 | 0 → 0 | 5 → 10 cm |
| Usual, sharp tyres (0.48) | Gap follow | 4% faster | 1% slower | 108 → 108 | 0 → 0 | 14 → 11 cm |
| | Map racer | 1% slower | 2% slower | 108 → 108 | 0 → 0 | 5 → 10 cm |
| Grippy (0.60) | Gap follow | 4% faster | No slower | 108 → 108 | 0 → 0 | 15 → 11 cm |
| | Map racer | 2% faster | No slower | 108 → 108 | 0 → 0 | 5 → 7 cm |

Lap times count only the courses both could finish, so the slick rows leave out where today's settings failed. "Slowest case" is the worst course at any of the three grips.

- **What it buys:** today's settings hit a wall in 34 of 432 runs, all on slick floors, 28 of them with grip 15% lower still. The tuned ones hit none, even there.
- **What it costs:** the map racer gives up 1 to 3% of lap time on the usual floor and 7% on a low one, where today's settings also finish every run. Today's settings already suit the floors the club has raced on. There the gain is room to the wall, not speed. The slick floors here are slicker than any the club has measured (0.375 to 0.60).
- **The riskiest tuned runs** passed 7 cm from a wall: gap follow on slick floors with grip 15% lower, and the map racer on the grippy floor with grip 15% higher.
- **Not raced:** car 1, a second car on the track, pure pursuit without a map, and ramps.

So use it when the floor is new, dusty or changed. On a floor where the car already races well, `venue off` is a fair choice for a time trial.

## Safety

- **LB is the deadman.** The node publishes zero speed unless LB is held and `/joy` is fresh, checked in its own tick after every decision. There is no parameter to turn it off.
- **It starts slow.** The first lap is at 1.0 m/s, and it also maps the room. The cap is 3.0 m/s.
- **It checks the room before every step,** for the worst case: the front lets go completely and the car leaves on the tangent. The stopping distance uses only the grip this floor has already shown.
- **It never raises a limit while racing.** Drivers read the file once, at launch.
- **It cannot reach a safety switch.** A venue file may set the keys in the table above and nothing else: no top speed, deadman, emergency brake or clearance.

### When there is no result

The car stops, the log says `NO RESULT` with the reason, and nothing is written for the drivers. It happens when:

- there is still too little room after three moves, or something comes into the path
- the rear lets go, or no limit shows up below the speed cap
- the scan, wheel speed or gyro is missing or older than 0.25 s, or the battery is under 10.5 V
- LB is let go twice in one test (once is fine: it drives that test again)
- the car is still rolling 6 s after it was told to stop
- the measurements disagree: the second climb by more than 10%, left and right by more than 35%, the gyro and the LiDAR by more than 5% over a lap, wheel speed and the LiDAR by more than 15%

## The settings file

Drafts are in `data/<car>/venue/drafts/`, the approved one is `data/<car>/venue/active.yaml`, and neither ever goes into git. An approved file is the last layer over the car's calibration and tuning ([car-profiles.md](car-profiles.md#how-layers-combine)). From a simulated session:

```yaml
gap_follow_node:
  ros__parameters:
    # why: 85% of 2.59 m/s^2, the least the limit turning left (the weaker side) could be (was 2.5)
    max_lateral_accel: 2.069
```

Every launch checks the whole file. It refuses to start, and names the command that fixes it, if the file is another car's, was never approved, was edited after the approval, is more than 18 hours old, or has a value out of bounds. It never falls back in silence.

Three things follow it:

- **`time_trial:=true`** no longer raises `max_lateral_accel` to 3.0 over a measured value.
- **Racing lines carry their speeds.** With venue settings in use, `race_launch.py` refuses a saved line that was planned for more grip, and prints the rebuild command. The 1.5 m/s floor-test line always runs.
- **Run recordings** keep a copy, `metadata/venue.yaml`, and the doctor names the venue on its second line.

`neural_racer` and `pure_pursuit_tech` have settings of their own and don't read the file. The offline simulators and the analysis tools ignore it. The ROS simulator uses the real launches, so on a computer with an approved file it races on it too: `venue off` first.

## Try it in the simulator first

**Any terminal, from the workspace root; no ROS or car needed.** Needs the simulator set up once ([simulator.md](simulator.md)).

```bash
export PYTHONPATH=.sim/python:.sim/f1tenth_gym:src/gap_follow:src/pure_pursuit:src/car_explorer:src/racerbot_car:tools/f1tenth_sim:tools
export NUMBA_CACHE_DIR=.sim/numba-cache
python3 tools/f1tenth_sim/tune_sim.py --car rb2 --grip 0.40 --room 8x7.5
```

**Working when:** the JSON it prints has `"ok": true` and `"contact_ticks": 0`. Add `--sharp` for tyres with a hard grip limit, or `--room 6x6` to see it refuse.

`tune_check.py` repeats that on random hidden floors, and `venue_compare.py` races the settings it finds. Both made the tables above.

## On the car

**Before you start:**

- [ ] The workspace is built: `colcon build --symlink-install --packages-select racerbot_car car_explorer gap_follow pure_pursuit racerbot_launch`, then `source install/setup.bash`.
- [ ] The [floor test](#floor-test) is passed for this car. If it isn't, do that instead.
- [ ] The battery is charged, the tyres are the ones you'll race on, and the floor is as you'll race it.
- [ ] The clear floor above, with nobody inside it.

**Terminal 1:** the hardware.

```bash
source /opt/ros/jazzy/setup.bash && source ~/racerbot-ws/install/setup.bash
ros2 launch f1tenth_stack bringup_launch.py
```

**Terminal 2:** the tuner. Put the car at one end, facing along the longest side.

```bash
source /opt/ros/jazzy/setup.bash && source ~/racerbot-ws/install/setup.bash
ros2 launch car_explorer tune_launch.py venue:=atrium
```

Hold LB. A `need_room` line says where the car must be for the next test: let go of LB, move it, hold LB again. Let go at any time to stop.

**Working when:** the log ends with `Draft settings:` and a path.

**Then look, decide, and go back when you like:**

```bash
ros2 run racerbot_car venue show       # every value beside today's, with the reason
ros2 run racerbot_car venue approve    # asks for your name and the car's id
ros2 run racerbot_car venue status     # what the next launch will use
ros2 run racerbot_car venue off        # back to the car's own settings, in one step
```

Before you approve, check three things: left and right are within about 10% of each other, the cornering limit is somewhere from 2 to 6 m/s², and nothing in the "was" column surprises you. Rebuild any racing line afterwards.

## Floor test

For the next in-person session. **Two people:** one holds LB and does nothing else, one moves the car and reads the log. Nobody stands inside the clear floor. Stop at the first step that fails its mark.

| # | Step | Minutes | Space | Pass mark |
|---|---|---|---|---|
| 1 | On a stand: [autotester stage 0](autotester.md#on-the-car). Wheels off the ground | 5 | Bench | It ends with `plan complete`. Both locks and forward are the right way round |
| 2 | On the stand: start `tune_launch.py`, never touch LB. Then hold LB for one second and let go | 5 | Bench | Wheels still until LB. They stop the moment you let go. The log says LB was released |
| 3 | On the stand: hold LB and unplug the LiDAR | 2 | Bench | The wheels stop within half a second, and the session gives no result |
| 4 | On the floor, by hand: the plan's hand-driven circles and hard stops, recorded | 15 | 7 × 7 m | Done as the plan says. This is the backup and the yardstick |
| 5 | On the floor: start the tuner in a space 1 m too small | 3 | 6 × 6 m | It asks for more room and does not move |
| 6 | One whole session, LB held | 8 | 7 × 7 m (car 1: 7.5 × 7.5 m) | No contact. It backs off within a second of the tyres sliding. It ends with a draft |
| 7 | A second whole session, same floor | 8 | Same | Both cornering limits within 10% of step 6 |
| 8 | Compare with step 4's circles and stops | 5 | None | Cornering within 10%, braking within 15% |
| 9 | Approve. Gap follow on the course at `max_speed:=1.5`, then as usual, three laps each | 10 | The course | No contact, and no more emergency stops than the car's own settings on the same day |
| 10 | `venue off`, one lap | 2 | The course | `venue status` says it races on its own settings |

That is about an hour for one car. Save the runs with `tools/save_runs.sh`: a session that gave no result is as useful as one that did.

### Does it replace the hand-driven circles and hard stops?

**Not at the next session.** The node has never run on a car, so the hand-driven ones stay in the plan, as step 4. They take over if the tuner fails any step, and they are what its numbers are checked against. Once a car passes steps 6 to 8, the tuner replaces them for that car. It measures the same things nearer the limit, with ranges, in half the time.

## What each car needs first

| | Car 2 | Car 1 |
|---|---|---|
| Gyro and accelerometer in the car's own axes | Calibrated. Recalibrate if the board has moved | **Missing.** Its VESC mount values are another car's, and the BNO085's yaw was never confirmed. `calibrate_imu.py --step mount`, then the calibration |
| Wheel speed within 15% of the truth | Yes, about 3% high | **Missing.** `odom_calibration`'s straight run |
| Steering full lock, both ways | Measured | **Right lock never measured.** The tuner stays under 0.36 rad, inside what has been driven |
| Steering step each way matches | Yes | Check on the stand in step 1 |

Start with car 2. The tuner refuses by itself when the gyro or the wheel speed is clearly wrong, so an uncalibrated car 1 ends in `NO RESULT` rather than in bad settings. Don't lean on that: calibrate first.

## Tuning the tuner

Values are in `src/car_explorer/config/venue_tuner.yaml`, and each car's body and steering caps in `venue_tuner_rb1.yaml` and `venue_tuner_rb2.yaml`. The two you might change have launch arguments: `settings_margin:=0.80` for more margin (0.70 to 0.95), and `circle_radius:=1.2` when a car can't hold the tighter circle.

## Tests

```bash
python3 -m pytest src/car_explorer/test/ src/racerbot_car/test/ -q            # no ROS needed for the new ones
python3 -m pytest tools/f1tenth_sim/tests/test_tune_sim.py -q                 # with the sim PYTHONPATH above
```

The first covers the decisions, the file and the approval, and the node itself with stand-ins for ROS: no speed without LB, every reason for no result, the bounds and the way back. The second drives whole sessions for both cars on hidden floors, and takes truth from the simulator, never from the tuner.
