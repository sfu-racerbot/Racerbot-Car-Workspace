# The map racer's race-day flank stop in closed loop, and the rejoin that hit the next wall (plan Task 12)

rb2 run 20261111-152132 stopped for 30.5 s (19.0-49.5 s) with a wall 2.5 cm off its right flank and the road open
ahead. Phase 1 added flank creep to `pure_pursuit_node` (shipped `flank_creep_length: 0.50`). The simulator's copy of
the node's emergency tiers (`tools/f1tenth_sim/run_validation.apply_map_safety`) predated it, so every map-racer
simulation still latched there. This adds the creep to that mirror, closes the loop from the recorded stop, and fixes
what the closed loop found.

## Reproducing the stop

Fixture `src/pure_pursuit/test/data/flank_stop_rb2_20261111-152132.npz`: pose (-7.02, 9.27), heading 1.68 rad; its scans
give the body 0.021 m of clearance. Car 2's race-day map draws that wall about 7 cm closer: at the recorded pose the
simulated body overlaps it by 0.043 m, which is a touch and correctly stops whatever the creep says. Moving the car
0.05 m to its left gives 0.023 m, the recorded scan state, and that is where the simulation starts.

| `car2_course_2026_11_11`, rb2 floor, 3 s from rest | moved | chassis contact |
|---|---|---|
| flank creep off | 0.01 m (stays stopped, as on race day) | none |
| flank creep 0.5 m, as shipped | 1.05-1.10 m | **yes, 3 of 3 seeds** |
| flank creep 0.5 m + arc braking cap (below) | 0.73-0.81 m | none, 3 of 3 seeds (0.05-0.07 m left) |

## Why the creep led into the next wall

The creep crawls at 0.25 m/s until the body is clear, then hands back to the tracking law. Off the line, that law
steered full lock (0.42 rad) back toward it, turning the car about 68° left in 1.8 s and accelerating to 1.4 m/s
toward the wall ahead. Nothing between the line's speed and tier 1 depends on the clearance: in map mode walls are
"explained" and do not trigger avoidance, and tier 1 stops only when the swept path is inside a fixed 0.14 m. It first
tripped at 0.13 m free at 1.39 m/s, too late to stop with car 2's braking. The real node has the same tiers, so the
real car would do the same after a creep.

## The fix: the arc braking cap (`pure_pursuit_node`, on in `pure_pursuit.yaml`)

When tier 1 passes but the swept path (the same `_arc_clearance`, both arcs, 1 m horizon) is finite, the command is
capped at the speed from which the car, holding it for `arc_braking_response_sec` (0.25) and then braking at
`arc_braking_decel` (3.0 m/s², car 2's measured physical braking, as `following_brake`), still stops with
`emergency_arc_clearance` free: `racing_math.delayed_braking_speed_limit`. Beyond the horizon it is inf, so it is at
most about 1.64 m/s and only when something is inside 1 m of the body's path. It only lowers speed. The node's own
default is off (as `flank_creep_length`'s); the shipped YAML turns it on. The tuning guard lets an overlay only lower
`arc_braking_decel` and only raise `arc_braking_response_sec`.

Cost, simulator (`pure_course.py --law delay_lqr --safety map`, cap off against on):

| course, line | rb1 | rb2 |
|---|---|---|
| `car2_course_2026_11_11`, race-day line, 3 seeds × 3 laps | identical (flying 9.27-9.37 s); cap never engaged | identical (flying 9.92-10.0 s); 1223 ticks, cap never engaged |
| `car2_course_2026_11_06a_scans`, centre line, 5.0 / 3.0 | identical | 17.20 against 17.23 s |
| `car2_course_2026_11_06b_scans`, centre line | identical | **latched (2191 stop ticks) → finishes 12.8 s** |
| `car1_course_2026_10_26`, centre line | contact either way; lap finished only with the cap | 17.05 against 17.03 s |
| `course_2026_10_30_scans`, centre line | contact either way | contact either way |
| `room_2026_07_27`, centre line | **9.9 → 11.5 s** | 9.25 s both |

So: no cost on the lines either car races, one centre-line stress run that only finishes with it, and one (rb1 in the
small room, on its centre line at 5 m/s and 3.0 m/s²) that is 1.6 s slower. Centre-line runs at those limits are not
a configuration either car races; the room cost is recorded here in case they ever are.

Tests: `src/pure_pursuit/test/test_delayed_braking.py`, `test_arc_braking_cap_node.py`,
`tools/f1tenth_sim/tests/test_map_racer_stuck_case.py`.

**For the tech lead:** floor test F1 with the map racer now exercises this. After it crawls off the wall, it should
turn back toward its line slowly (well under 1.6 m/s) and stop short of any wall within 1 m, not run into it.

## 2026-12-01: with the exact LiDAR, the creep latched again after 9-13 cm

With the simulator's LiDAR made exact (draft PR 128, each map's measured wall offset) and the plant reset from
base_link (PR 130), the recorded 0.021 m flank clearance reproduces 0.042 m left of the recorded pose (0.0205 m, both
seeds). From there the shipped creep moved only 0.09 m (seed 12345) and 0.13 m (12346) in 3 s.

Per tick (seed 12345): the creep runs while the body is within `emergency_stop_clearance` (0.03 m), with the tracking
law at full left lock (0.42 rad), away from the wall. Once the body reads 0.032 m, tier 0 no longer applies and tier 1
does: its swept-path free distance on the left arc is 0.000 (straight ahead it is inf; the cone's closest return is
0.72 m), and `emergency_escape` refuses because the body is under `emergency_escape_clearance` (0.10 m). The car stops
at 0.04-0.06 m and stays there.

Why the arc reads 0.000: `swept_path_clearance` treats every return between the turn's inner radius and the outer front
corner's radius `hypot(front, R + half_width)` as in the path, measured from the rear axle's angle. A wall alongside the
outside of the turn, a few cm off the flank, sits in that band, although the body moves away from it. A straight wall
parallel to the car at full lock (0.42 rad) reads 0.000 until it is 0.08 m off the body; `body_arc_free_distance`, the
creep's own exact rectangle sweep, reads it clear at every distance tried (0.005-0.15 m).

Fix (`pure_pursuit_node._reactive_override`, mirrored in `run_validation.apply_map_safety`): when tier 1 trips on the
arc only (not the cone backstop) and the escape refuses, the flank creep's gate decides, on both arcs tier 1 checks
(the rack's and the commanded): clear for `flank_creep_length` with `flank_creep_margin` a side, keep crawling at
`emergency_escape_speed`. `swept_path_clearance` itself is unchanged; it is byte-identical with gap_follow's copy and
drives gap_follow's tier 1 too.

| `car2_course_2026_11_11`, rb2, 3 s from rest, shipped config | moved | chassis contact |
|---|---|---|
| before | 0.09 / 0.13 m | none |
| after | 0.88 / 0.90 m | none (min chassis clearance 0.05 m) |

After the creep, the tracking law turns the car toward its line and the next wall; the arc braking cap and tier 1 stop it
short of that wall, as in the 2026-11-14 table (it reaches it with the cap off: the scenario still tests the cap).

**For the tech lead:** this changes when car 2 moves, so it needs a floor test before merge. Put the car about 4 cm off a
wall along its right side with the line to its left, hold LB: it should crawl off at 0.25 m/s, steering left, and not
stop once it is a few cm off. Steering into the wall, or something within 0.25 m ahead, must still stop it.

### 2026-12-21: two of the node tests failed on car 2; the tests were wrong, not the escape

On car 2 (branch `claude/car2-floor-test`, dc9541c8) `test_creep_continues_past_tier0_when_only_the_band_trips` and
`test_past_tier0_with_creep_off_still_latches` failed: the node was in `lidar_avoidance` at 0.6 m/s or more, not in the escape.
It was the first run of those tests, since the machine they were written on has no ROS.

They built the node with its bare default `max_steering_angle`, 0.26 rad, which neither car ships (0.33 car 1, 0.42 car 2).
In the tests' scene the swept-path band reads 1 m clear at 0.26 rad and 0.0 from 0.30 rad, so tier 1 never tripped and the
raw-scan avoidance (tier 2) drove. The precondition test asked about 0.4 rad directly, so it passed and hid this. The
tests now give the node each car's own calibrated limit, and the precondition uses the node's own limit. No assertion changed
and no driving code changed.
