# Walls and posts followed as if they were cars (2026-12-24)

**The complaint:** the car creeps near walls although there is enough free margin for it to move. In the [near-wall study](2026-12-24-near-wall-speed.md) the largest share of the slow time, about 56 s, was the car following something beside it at 0.5 m/s.

**The change:** a [stopped car or a wall](../../../docs/gap-follow.md#a-stopped-car-or-a-wall) rule in gap follow. `opponent_follow_hold_min_travel: 0.0` brings back the old behaviour.

**What this shows:** what those things were, why they were followed, and what the rule does on the recordings and in two-car simulator races. Nothing here has been driven on the floor.

## What the things were

The same 29 gap follow runs, 29 minutes with LB held. Each scan went through today's gap follow code with the steering the car really used. For every tracked thing that held the car under 0.6 m/s, its points were drawn on a map built from that run's own scans (matched scan to scan) and labelled by eye:

| | Things | Time held under 0.6 m/s |
|---|---|---|
| Wall, corner or post: on the map before, during and after | 100 | 49.0 s |
| Real: something that moved across empty floor | 7 | 7.6 s |

Every label is in `2026-12-24-stopped-car-or-wall-labels.csv`. Most of the false time is the round post in the middle of the U-turn on the November 11 course, once every lap on both cars.

## Why the static check missed them

It did not. For most of that time (about 45 s) the thing was already confirmed static. But the stopped-car hold keeps following anything that was once taken for a moving car for 1 s after it stops, and it ignored the static check on purpose, because a car that has just stopped looks static too.

## The rule

A car that stopped in front of us drove there; a wall did not. Each track's own movement along the line of sight is added up while it is seen:

- **Walls and posts:** 0.69 m at most, over all 236 tracks in the 29 runs that sit on the map the whole time, not only the 100 that slowed the car.
- **Real cars that were held as static:** 1.7 m or more.

The limit is 0.8 m. Any limit from 0.7 to 1.5 m gives the same result on these runs; 0.8 also holds a car that rolls 1 m and stops (`test_known_stopped_car_publishes_zero_then_resumes`).

It applies only beside the car's own path. Whatever is on the path is held as before.

## On the recordings, before and after

| Time asked to go under 0.6 m/s | Before | After |
|---|---|---|
| Held by walls and posts | 49.0 s | 11.5 s |
| Held by real things | 7.6 s | 7.5 s |
| All driving, every cause | 114.9 s | 77.2 s |

**False follows removed:** 37.5 of 49.0 s, 77%.

**Real cars missed:** six of the seven real things kept all their follow time. The seventh real thing did: something moved about 0.6 m across the floor and then stood still 2 m ahead and to the side (car 2, 2026-10-30 17:57). It was held 0.8 s less, 0.1 s of that under 0.6 m/s.

What is left of the 11.5 s: things on the path (5.8 s), and things the range rate had not called static yet (5.7 s).

## Two cars in the simulator, before and after

480 races each way: the same starts, once with the rule off and once on. A slower car leads, a 3.5 m/s car follows. "Stuck" is a follower standing still for more than 8 s. The last column adds up both cars in the first two rows and the follower alone in the third.

| | Races | Cars touched each other | Follower stuck | Car 1 touched a wall | Car 2 touched a wall | Under 0.6 m/s |
|---|---|---|---|---|---|---|
| Normal: 3.5 and 2.5 m/s, both start orders | 48 | 0 → 0 | 0 → 0 | 10 → 8 | 0 → 0 | 75 → 17 s |
| Very slow leader: 1 m/s | 72 | 1 → 0 | 16 → 17 | 8 → 8 | 1 → 1 | 1,752 → 1,604 s |
| Leader stops and drives off, over and over | 360 | 7 → 8 | 33 → 37 | 104 → 89 | 3 → 3 | 3,505 → 3,095 s |

- **Touches and stuck races are level.** Race by race, 17 got stuck only without the rule and 21 only with it, which is what chance gives (p = 0.6).
- **The stop-and-go set** is three patterns: 4 s driving and 2 s stopped, 2 s and 1 s, 1.5 s and 3 s (the last with a 1.2 m/s leader), on two real courses and a hall, 20 starts each per car.
- **The stops of the real leader:** the simulator knows where the leader is. In a further 36 races, on every scan where it was being held after it had driven 0.8 m or more in view, the rule let go of it on 0.8 of 75 s. When it had driven less than that in view, mostly a stopped car the follower lost and found again, 7.7 of 34.5 s. All of that is beside the path.
- Car 1 touches the walls of its own course in nearly every race in this simulator, with and without this rule.

**One car, full laps** (34 runs a car): runs with a contact 12 → 11 for car 1, 0 → 0 for car 2. Median run time 11.44 → 11.50 s and 12.54 → 12.37 s.

## Tried and not shipped

- **The rule on the path as well.** It removed 43 of the 49 s. But behind a 1 m/s leader car 2 got stuck in 10 of 32 races instead of 7 and touched the leader once instead of never, because it drove faster at a wall right in front of it. Holding on to whatever is on the path costs 6 s of the saving and brought those back level.
- **`opponent_follow_floor` 1.2** (from the near-wall study). It also closes on a real car turning off to the side.
- **A residual threshold instead of a distance** was rejected in [November](2026-11-13-static-confirmation-gate.md): for a moment in a hard turn a wall looks as fast as a car. Over a second or two those moments cancel, a car's metres do not.

## What this does not show

- Real floor behaviour. In a replay the car cannot drive differently, and the recordings hold only seven real things that slowed it.
- The labels are one pass by eye, by the author of the rule.
- The 0.8 m was picked on the same runs it is scored on. The gap between 0.69 and 1.7 m is wide, but it comes from two cars on a few courses.
