# Backing out of a nose-in stop (2026-12-25)

**The question:** if a car does stop nose-in, can it back up a little and drive on instead of standing there?

**The change:** the [reverse escape](../../../docs/gap-follow.md#reverse-escape) in gap follow, which was already written and switched off. It now waits 0.5 s instead of 1.0, stops asking early enough to allow for rolling, drives off gently afterwards, and never runs with opponent awareness on. **It is still off** (`enable_reverse_escape: false`).

**What this shows:** what it would do in the recordings and in the simulator. Nothing here has been driven on the floor.

## In the recordings

29 gap follow runs of both cars, each scan put through the code. It starts at 5 stops, the only nose-in ones it can judge:

| Run | Stood still | Starts to back out |
|---|---|---|
| Car 2, `20261111-142036`, U-turn | 11.7 s | yes |
| Car 2, `20261111-142254`, U-turn | 13.5 s | yes |
| Car 1, `20261116-095242`, three stops in a bend | 1.5, 1.3 and 0.95 s | yes, all three |

- **With the old 1.0 s wait it started at 4 of the 5.** None of these stops cleared by itself, so the shorter wait cost no false start.
- **After backing 25-45 cm the car has a way forward at all 5:** the controller then asks for about 1.6 m/s. This moves the recorded scan back, so it is an estimate.
- **Car 1's three stops only count if opponent awareness is off.** That run had it on although the car was alone.
- **It saves time only on long stands.** Backing out takes about 3 s, so it would cut roughly 20 s from car 2's two stops and nothing from car 1's three short ones.

## In the simulator

Random starts on three courses, two seed sets, nose turned 30-80° toward a wall 8-30 cm away, 7 s each, time trial settings.

| | Car 1 off | Car 1 on | Car 2 off | Car 2 on |
|---|---|---|---|---|
| Starts | 191 | 191 | 210 | 210 |
| Stuck (under 0.5 m from the start, no touch) | 24 | 0 | 110 | 38 |
| Touched a wall | 123 | 119 | 2 | 2 |
| Backed up | - | 38 | - | 83 |

- Car 1's touches are nearly all there without it: it runs wide when it pulls away hard at full lock. It touches in fewer starts with the feature on, but not the same ones: some starts that used to stay stuck now touch.
- The first version sped off at once after backing up and added touches for car 1. That is why it now stays at 0.8 m/s for the first metre.
- 9 of car 2's 38 backed up and were still stuck. The other 29 never met the conditions to back up.
- Backing covers about 0.37 m in the middle case and 0.41 m at most, rolling included.

**Full laps** (34 time trial runs a car, 17 tracks, both directions): the same with and without it. Contacts 19 and 19 for car 1, 1 and 1 for car 2, with the same median times.

**Two cars:** 36 races a car, with reversing near other cars allowed just for this check. Contacts, finishers and finish times were the same with and without it, so it most likely never had to back up.

## What it cannot see

The LiDAR sees 135° to each side, so the 90° straight behind the car is unseen. The car relies on having just driven over that ground. It would not notice a person, a hand or a box that got there since, or anything low.

## What this does not show

- Nothing here ran on the floor or on a real ROS system. The tests ran the real node with a stand-in for ROS.
- How the motor controller takes a negative speed command from standstill has only been read in its code.
- How far the car rolls after a zero command is the simulator's figure.
