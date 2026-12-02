# This bag was trimmed (2026-12-02)

The original recording was 2.9 GB (61 × 49 MB `.mcap` segments) because
`gap_follow_node` stayed up for the whole ~70 min session; releasing LB does
not end an `auto_record` run.

`bag/` now holds only the stretches where the car was moving: `/odom`
twist.linear.x or `/drive` speed above 0.05 m/s, padded 2 s before and 3 s
after, stretches closer than 5 s merged. 13 stretches, 430 s total, 629,175 of
6,280,120 messages, every topic kept. Timestamps are unchanged, so the bag's
reported duration (~4003 s) spans the gaps between stretches.

Not affected: `events.jsonl`, `system/`, `metadata/`, `recorder.log` still
cover the whole session.

Known issues of the original recording, carried over:
- `/tf_static` has 0 messages (also in the original), so `base_link`->`laser`
  is missing on replay; publish it yourself (0.26 0.0 0.11, see bringup).
- The recorder was killed: the last segment was empty and the one before it
  had a corrupt trailing record. No driving happened in either (last LB
  release 11:25:54, last motion 11:24:36).
