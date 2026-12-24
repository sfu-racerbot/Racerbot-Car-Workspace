# Crawling beside walls with room to spare (2026-12-24)

**The complaint:** the car creeps near walls although there is enough free margin for it to move.

**The change:** a [near-wall speed](../../../docs/gap-follow.md#near-wall-speed) in gap follow. `near_wall_speed: 0.0` brings back the old behaviour.

**What this shows:** which checks caused the creeping in recorded runs, and what the change does in replays and in the simulator. Nothing here has been driven on the floor.

## What the recordings show

29 gap follow runs of both cars, 29 minutes with LB held, 2026-10-26 to 2026-11-16. Each recorded scan was put through today's gap follow code (`tools/run_analysis/replay.py`). The car cannot move differently in a replay, so these are the speeds the code asks for at the places the car really was, not lap times. The first second after each start is left out.

| Time asked to go under 0.6 m/s | Before | With near-wall speed | ... and `opponent_awareness:=false` |
|---|---|---|---|
| All driving | 119 s | 114 s | 58 s |
| Within 15 cm of a wall (43 s of driving) | 32 s | 27 s | 27 s |
| With 3 cm or more all round the body and its path clear (11 s of driving) | 10.2 s, mean 0.34 m/s | 5.2 s, mean 0.60 m/s | 5.1 s, mean 0.62 m/s |

Three things asked for the slow speeds:

1. **Something beside the path followed as if it were another car: 56 s.** The follow rule held the car at 0.5 m/s (`opponent_follow_floor`), with 44 cm of room in the middle case. Many of these are pieces of wall; some were real cars. Not changed here; [a rule of its own](2026-12-24-stopped-car-or-wall.md) came after this.
2. **A wall beside the body counted as in its path.** The swept-path band is 5 cm wider than the body on each side and reads 0 m for anything beside it. The ±30° cone counts a wall the car is turning away from as ahead. This is what the change fixes.
3. **Really close: about 22 s.** The body was under 3 cm from the wall, or something was in the way. Left alone. Most of it is car 1 about 2 cm from a wall.

## In the simulator, before and after

**From rest beside a wall:** random starts on three courses, four seed sets, 0 to 6 cm off the wall and turned up to 11° toward or away from it, 4 s each. Deliberately harder than normal driving.

| 840 starts a car | Car 1 before | Car 1 after | Car 2 before | Car 2 after |
|---|---|---|---|---|
| Starts that touched a wall | 99 | 96 | 4 | 4 |
| Starts that moved under 0.3 m | 114 | 113 | 254 | 254 |
| Under 0.6 m/s, mean per start | 0.59 s | 0.52 s | 1.32 s | 1.29 s |
| Distance in 4 s, mean | 7.19 m | 7.34 m | 5.33 m | 5.41 m |
| Closest to a wall, middle start | 2.7 cm | 2.7 cm | 3.5 cm | 3.5 cm |

One new touch for car 1, four gone. Most starts are too close, or already clear, for the rule to act. In the 407 starts it changed for car 1 the slow time fell from 0.41 to 0.27 s, and in car 2's 314 from 0.58 to 0.49 s. The starts that never move are nose-in or under 3 cm from the wall, where the rule does nothing.

"Touched" is strict: the measured body outline against the edge of the map's wall cells, which sit 1 to 3 cm nearer than the walls the simulated LiDAR sees. Car 1's touches are nearly all there before the change too.

**Full laps** (34 runs a car: 17 tracks, both directions):

| | Car 1 before | Car 1 after | Car 2 before | Car 2 after |
|---|---|---|---|---|
| Runs with a contact | 12 | 12 | 0 | 0 |
| Median run time | 11.44 s | 11.44 s | 12.54 s | 12.54 s |
| Under 0.6 m/s, mean per run | 0.32 s | 0.17 s | 2.19 s | 2.19 s |

Car 2's 2.19 s is almost all on one track with obstacles.

**Two cars** (24 runs a car, top speeds 3.5 and 2.5 m/s, both start orders): runs with a contact stayed at 10 for car 1 and 0 for car 2.

## Tried and not shipped

- **Less room.** A 2 cm margin with full speed at 5 cm saved about twice as much time in the starts above, but added 3 touches in 420 starts. Also crawling closer than the margin added 5. With 3 cm, none were added.
- **The same rule in the map racer.** Car 2 touched walls in 17 of 240 starts instead of 13, and the time under 0.6 m/s fell by only 2%.
- **`opponent_follow_floor` 1.2 instead of 0.5.** It takes away 44 of the 56 s, but then the car also closes on a real car that is turning off to the side (`test_a_turning_car_off_to_the_side_is_followed_not_passed`). With no other car on the track, `opponent_awareness:=false` on the launch line already removes all 56 s.

## What this does not show

- Real floor behaviour. The simulated LiDAR has the measured noise, but the walls in the maps are only good to about 2 cm.
- Car 1's body is taken as 0.30 m wide and 0.495 m long. The length is borrowed from car 2 (bumper to bumper), so keep a little more room for it.
- Car 2's safety box (0.31 m) is 2 cm a side wider than the 0.27 m measured on it, so its 3 cm margin is about 5 cm in reality. The box was not changed.
