"""time_trial:=true for the map racer: one car against the clock, so no other car is on the track.

No ROS imports. The launch files pass ``overrides()`` last, and pure_pursuit_node applies ``NO_OTHER_CARS``
again itself when its ``time_trial`` parameter is true, so no config layer, launch file or live tune can leave
any of it on (docs/racing-autonomy.md#time-trial).
"""

#: Every switch of the node that assumes another car: following one, passing one, planning a pass.
#: Braking for whatever is really in the path (enable_lidar_safety and the avoidance tiers) is not here.
NO_OTHER_CARS = {
    'enable_opponent_following': False,
    'enable_opponent_overtake': False,
    'enable_local_pass_planner': False,
}


def overrides(argument):
    """The parameters for a ``time_trial:=`` launch argument's text. Raises ValueError unless it is true or false
    (or 1 or 0, as gap_follow_launch.py's reads it)."""
    text = str(argument).strip().lower()
    if text not in ('true', '1', 'false', '0'):
        raise ValueError(f'time_trial:={argument!r}: use true or false')
    return {'time_trial': True, **NO_OTHER_CARS} if text in ('true', '1') else {}


def refusal(time_trial, changes):
    """Why these runtime parameter changes are refused in a time trial, or None."""
    wanted = [name for name in NO_OTHER_CARS if time_trial and changes.get(name)]
    if not wanted:
        return None
    return (f"'{wanted[0]}' stays off in a time trial: there is no other car on the track. "
            'Relaunch with time_trial:=false to race one')
