# Why car 2 stopped nose-in after the U-turn (2026-12-25)

**The question:** why did car 2 stand still for 12 and 14 s, and could it have turned or braked earlier?

**The change:** [keeping the way out ahead](../../../docs/gap-follow.md#keeping-the-way-out-ahead) in gap follow. `gap_keep_ahead_deg: 0.0` brings back the old behaviour.

**What this shows:** what the recordings say, and what the change does in replays and in the simulator. Nothing here has been driven on the floor.

## What the recordings show

Runs `20261111-142036` and `20261111-142254`, car 2 alone. Both took the same path to within a few centimetres.

| Before the stop | What the car did |
|---|---|
| 2.5 s | Saw the U-turn and turned in at full lock, slowing from 3.9 to 1.6-2 m/s |
| 1.25 s | Aimed about 30° left, at the real way out: 3.6-3.9 m deep |
| 1.2 s | Switched to an opening at 72-90° left that read 10 m deep |
| 0 s | Nose about 25 cm from the inner wall, stopped |

So neither braking nor turning in was late. Today's code, given the recorded scans and gyro, gives the recorded commands again, so it would still have done this.

**The second opening was not real.** While car 2 pulled more than about 2.5 m/s² sideways, the LiDAR lost 60-80% of the inner wall beyond 1.4 m. Under 1 m/s² it saw the wall again. The likely cause is the car leaning so the LiDAR looks over the wall. No run recorded the lean, so that part is a guess.

**The controller was not slow.** From a scan arriving to the drive command going out took 1-7 ms in the middle case on most runs, with a new decision every 25 ms. The car itself takes about 50-75 ms to steer and 100 ms to change speed.

**How often the rule changes the choice.** Over the 29 recorded gap follow runs of both cars it changed 138 of 73,661 scans, about 3.5 s in all. The two longest, 0.53 and 0.55 s, are the approaches to these two stops. The rest are 28 short ones of 0.33 s or less.

## The U-turn in the simulator

Car 2 starts from the recorded pose and speed with small random offsets, 60 starts a row. The simulated LiDAR loses the inner wall the way the recordings show. The row number says how many scans later in the turn it starts.

| Start | Stuck, before | Touched a wall, before | Stuck or touched, after |
|---|---|---|---|
| 0 | 4 | 51 | 0 |
| +5 | 16 | 42 | 0 |
| +8 | 13 | 43 | 0 |
| +11 | 1 | 11 | 0 |
| No wall lost, 0 | 0 | 0 | 0 |

With about half the wall lost, 3 of 60 touched before and none after.

## Full laps

34 runs a row: 17 tracks, both directions.

| | Contacts before | After | Median time before | After |
|---|---|---|---|---|
| Car 2, time trial | 1 | 1 | 10.98 s | 10.98 s |
| Car 2, time trial, wall lost in turns | 2 | 1 | 11.38 s | 11.35 s |
| Car 2, race settings | 0 | 0 | 12.37 s | 12.37 s |
| Car 2, race settings, wall lost in turns | 0 | 0 | 12.41 s | 12.41 s |
| Car 1, time trial | 19 | 19 | 10.48 s | 10.48 s |
| Car 1, time trial, wall lost in turns | 19 | 18 | 11.73 s | 11.41 s |
| Car 1, race settings | 11 | 11 | 11.50 s | 11.50 s |
| Car 1, race settings, wall lost in turns | 12 | 11 | 11.91 s | 11.83 s |

Most of car 1's contacts are its known wide running in the simulator, there with and without this.

## Two cars

24 runs a car with top speeds 3.5 and 2.5 m/s in both start orders, and 12 behind a 1 m/s car. Every count came out the same with and without the rule: no contact for car 2, and wall contacts in 8 of 24 and 8 of 12 runs for car 1.

**The first version was worse behind a slow car.** It kept the way ahead even when the car in front was what blocked it. In 24 more runs behind a 1 m/s car on car 2's course, the follower stood still for 186 s in total against 15 s before, and touched something once. So the rule is off under 1 m/s and while following another car. That brought it back to 15 s and no contact.

## Choosing 50 degrees

60° did as well in the simulated U-turn, but in the recording the false opening's edge came in as far as 54°, so 60° let it win on some scans. 50° does not.

## What this does not show

- Nothing here ran on the floor or on a real ROS system. The tests ran the real node with a stand-in for ROS.
- The way the LiDAR loses the wall is copied from these two runs on one car and one course.
- The script that imitates the lost wall is not in this pull request.
