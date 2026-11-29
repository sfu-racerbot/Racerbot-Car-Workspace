"""LiDAR mount conversion for the pinned Gym single-track model."""
from dataclasses import replace


def measured_st_lidar(config, *, car_id: str, model, lr: float):
    """Express the rear-axle mount in Gym's center-of-gravity frame.

    The offset is from the rear axle (base_link) on both cars; Gym's ST state is the CoG, lr
    ahead of it. car_id is kept for callers; the conversion is the same for every car.
    """
    from f1tenth_gym.envs.dynamic_models import DynamicModel

    if model != DynamicModel.ST:
        raise ValueError('the measured LiDAR conversion requires the ST state frame')
    x, y, yaw = config.base_link_to_lidar_tf
    return replace(config, base_link_to_lidar_tf=(x - lr, y, yaw))
