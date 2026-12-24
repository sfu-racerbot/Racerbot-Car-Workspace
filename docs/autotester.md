# The staged autotester: drive the manoeuvres the simulator fit needs

> **Who this is for:** anyone collecting car data for the simulator, especially turning at speed.
> **Read first:** [explorer.md](explorer.md), [operations.md](operations.md) and the safety model in [architecture.md](architecture.md#the-safety-model-read-this-before-writing-autonomy-code).
> **You'll be able to:** check a car on a stand, then let it drive straights, steady circles, speed steps, hard stops and steering steps on an open floor, each one only after it has checked there is room.
> **Time:** 10 minutes in the simulator; about 20 minutes on the floor.

The autotester runs the car through a fixed list of manoeuvres in stages. Before each manoeuvre the car stands still, measures the free space around it with the LiDAR, plans the manoeuvre's path, and drives it only if the whole path is clear. While it drives, a guard checks the path ahead every tick and brakes if anything is in the way.

**Unlike the explorer, this node drives the car.** It publishes on `/drive`, and it moves only while LB is held.

To set the drivers for a floor rather than collect data for the simulator, use the [venue tuner](venue-tuner.md), which is built on this.

## Highlights

- **It collects the data ordinary laps never contain.** Steady circles at several speeds and steering angles in both directions, speed steps, hard stops, quick steering steps and slaloms. That is what a tyre model needs to learn how the car turns at speed ([sim-calibration.md](sim-calibration.md#turning-at-speed-december-2026)).
- **It confirms the room first, every time.** Each manoeuvre's path is planned in the car's own frame and checked against the scan with the car's body plus 25 cm. Every turn is also checked 60% wider, because the car turns less than asked at speed. Floor the scanner cannot see must lie past the stopping distance. A no-go says why.
- **It waits for you when there's no room.** On a no-go it stops and asks you to move the car: release LB, put the car on open floor, hold LB again. It checks once more and skips the manoeuvre if there's still no room.
- **It brakes on its own.** Every tick the guard projects the car's current arc for its full stopping distance plus 15 cm. Something on it, or floor it cannot see, brakes at once. So does a spin, a stale scan or speed, a low battery, or letting go of LB.
- **Hard caps.** 3.0 m/s on a first session (at most 5.0), steering inside the car's measured full lock, and circles that ask no more than 6 m/s² of cornering.
- **Stage 0 checks the car on a stand.** It spins the wheels and steers to both locks, and checks the scan doesn't move. If the scan moves, the car is on the floor, and the session ends.

**Limits, plainly:** simulator-tested only. The ROS node has never run, on the car or anywhere else. It has no ROS install to run on here.

## The stages

| Stage | What it drives | Room it needs |
|---|---|---|
| 0 wheels off | 0.8 m/s straight, then each full lock | A stand. Run alone with `wheels_off:=true` |
| 1 straight | 1.0 and 1.5 m/s, 2 s each | About 5 m straight |
| 2 circles | 1.0 to 3.0 m/s, at 50%, 80% and 100% of full lock, left and right, gentlest first, 1.25 laps after settling | 4 to 7 m across, depending on the circle |
| 3 speed steps and stops | Half speed, then 1.5, 2.5 or 3.5 m/s, back and forth, then a stop | 6 to 15 m straight |
| 4 steering steps and slalom | A 0.2 rad step each way and a 0.15 rad slalom, at 1.5 and 2.5 m/s | 5 to 9 m straight, 1.5 m either side |
| 5 explorer | Limit probing on the course with gap follow | Run [the explorer](explorer.md) afterwards |

The club course's corridors are too narrow for stages 2 to 4: in the simulator on `car2_course_2026_11_11` only the 1 m/s straight fitted, and everything else was skipped without touching a wall. A sports hall or an empty lab floor works; the simulator's 18 m × 14 m room fits nearly all of it.

## What one simulated session teaches the fit

`autotest_sim.py --car rb2 --room 18x14 --fit`, 2026-12-19: 23 manoeuvres driven, 9 skipped (the widest circles, at half lock, which need about 7 m on one side), no wall contact, closest 1.3 m. The operator moved the car 19 times. The fit used 115 windows of 2 s.

| Number | Started from | Planted | Fitted | 90% range |
|---|---|---|---|---|
| Grip, `surface_friction` | 0.55 | 0.48 | 0.486 | 0.485 to 0.490 |
| Steering delay, ticks | 3 | 4 | 4 | 4 to 4 |
| Braking ceiling, m/s² | 4.0 | 3.3 | 3.29 | 3.28 to 3.30 |
| Front tyre stiffness | 4.718 | 6.0 | 7.68 | 7.64 to 7.71 |
| Rear tyre stiffness | 5.456 | 7.0 | 9.46 | 9.43 to 9.57 |

Held-back windows scored 0.057 before the fit and 0.0072 after. Grip, delay and braking came back within 2%. The two tyre stiffnesses did not come back one by one, but their balance did: the understeer they give, 1/front − 1/rear, is 0.0245 fitted against 0.0238 planted. That balance is what sets how the car turns at speed, so fit the pair together and read only the balance. The 90% ranges were narrower than the real misses, as with the explorer: read them as a floor on the uncertainty.

## Safety

- **LB is the deadman.** The node publishes a zero speed unless LB is held and `/joy` is fresh. The check runs in the node's tick, after the autotester's own decisions, so nothing in them can bypass it. There is no parameter to turn it off.
- **Run it alone.** It is a control layer, like gap follow. Never run it beside `teleop_launch.py` (teleop would mask it) or another driving node.
- **It never repositions the car.** Moving the car is always you, with LB released.
- **A stop always brakes.** Every abandoned manoeuvre ends with a zero-speed command on the steering it had.
- **Test order, never skip ahead:** simulator, stage 0 on a stand, then the floor at the default 3.0 m/s cap in open space with nobody near. [writing-your-own-node.md](writing-your-own-node.md#testing-before-its-on-wheels).

## Try it in the simulator first

**Any terminal, from the workspace root; no ROS or car needed.** Needs the simulator set up once ([simulator.md](simulator.md)).

```bash
export PYTHONPATH=.sim/python:.sim/f1tenth_gym:src/gap_follow:src/pure_pursuit:src/car_explorer:tools/f1tenth_sim:tools
export NUMBA_CACHE_DIR=.sim/numba-cache
python3 tools/f1tenth_sim/autotest_sim.py --car rb2 --room 18x14
```

**Working when:** it prints a JSON report ending with `"contact_steps": 0` and `"end_reason": "plan complete"`, with each manoeuvre `completed` or `skipped` and a reason for each skip. It exits 1 if the simulated car touched a wall.

Add `--fit` to plant tyre, grip, steering-delay and braking values in the simulated car, then fit the recording with `sim_fidelity.explorer_fit`; the `fit` section shows each fitted number beside the planted one. Add `--track car2_course_2026_11_11 --no-wait` to see it refuse a cramped course.

## On the car

**Before you start:**

- [ ] The workspace is built with `car_explorer`: `colcon build --symlink-install --packages-select car_explorer`, then `source install/setup.bash`.
- [ ] The battery is charged (the session ends below 10.5 V).
- [ ] For stages 1 to 4: an open floor, nobody near.

**Terminal 1:** the hardware, as always.

```bash
source /opt/ros/jazzy/setup.bash && source ~/racerbot-ws/install/setup.bash
ros2 launch f1tenth_stack bringup_launch.py
```

**Terminal 2, first time, car on a stand:** stage 0.

```bash
source /opt/ros/jazzy/setup.bash && source ~/racerbot-ws/install/setup.bash
ros2 launch car_explorer autotest_launch.py wheels_off:=true
```

**Working when:** it logs `autotest ready`, and while you hold LB the wheels spin and steer to each lock, then it logs `session_end` with `plan complete`. If it logs `not on a stand`, the car was on the floor; let go of LB.

**Terminal 2, on the floor:** stages 1 to 4.

```bash
ros2 launch car_explorer autotest_launch.py
```

Hold LB. Watch the log: each `go` line names the manoeuvre and the room it found, each `need_room` line asks you to let go of LB and move the car. Let go of LB at any time to stop.

**Afterwards:** bringup's recorder has saved the run (any node on `/drive` is recorded), and the report is in `~/.ros/car_explorer/autotest-<time>.json`. Save the runs with `tools/save_runs.sh` as usual, locate them with `loc.py`, and fit with `sim_fidelity.explorer_fit`, as in [explorer.md](explorer.md#fitting-the-simulator-to-a-session).

## Tuning

Every value is in `src/car_explorer/config/car_autotest.yaml`, with a comment. The ones you might change are `speed_cap` (raise to 4 or 5 only after a clean session), `stages`, `margin` and `understeer_allowance` (lower them only with a reason), and `use_map` (true lets the SLAM map vouch for floor the scan cannot see, with SLAM running).

## Tests

```bash
python3 -m pytest src/car_explorer/test/ -q                       # no ROS needed
python3 -m pytest tools/f1tenth_sim/tests/test_autotest_sim.py -q   # with the sim PYTHONPATH above
```

The first covers the decisions: no speed without LB, braking on stale inputs, on something in the path and on a spin, no manoeuvre without room, the caps, and stage 0. The second drives closed-loop sessions in a room, a small room, a room with a pillar, and on the club course, and checks that nothing touches a wall.
