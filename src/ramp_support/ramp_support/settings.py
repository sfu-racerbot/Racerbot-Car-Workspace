"""ramp_node's settings that need no ROS."""
# What ramps:=true changes in a driver: gap_follow_launch.py, pure_pursuit_launch.py and race_launch.py all use this one.
DRIVER_PARAMETERS = {'scan_topic': '/scan/ramps', 'ramp_topic': '/ramp/state'}
DRIVE_WORDS = ('drive', 'ackermann', 'commands')


def check_outputs(scan_topic: str, out_scan_topic: str, state_topic: str) -> None:
    """Refuse outputs that could move the car, or feed the node its own scan."""
    for topic in (out_scan_topic, state_topic):
        if not topic.strip('/'):
            raise ValueError('ramp_node: an output topic is empty')
        if any(word in topic.lower() for word in DRIVE_WORDS):
            raise ValueError(f'ramp_node must never publish on a drive topic, got {topic!r}')
    names = ['/' + t.strip('/') for t in (scan_topic, out_scan_topic, state_topic)]
    if len(set(names)) != 3:
        raise ValueError(f'ramp_node: scan_topic, out_scan_topic and state_topic must differ, got {names}')
