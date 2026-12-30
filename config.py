"""Research parameters and explicitly labelled implementation assumptions."""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class SimulationConfig:
    slab_width_m: float = 0.50
    slab_height_m: float = 0.50
    slab_thickness_m: float = 0.05
    spring_stiffness_n_per_m: float = 250.0
    target_sensor_fz_n: float = -30.0
    translation_increment_m: float = 0.005
    rotation_x_increment_rad: float = math.radians(0.5)
    rotation_y_increment_rad: float = math.radians(0.5)

    max_adjustment_steps: int = 30
    max_translation_m: float = 0.085
    max_rotation_x_rad: float = math.radians(8.0)
    max_rotation_y_rad: float = math.radians(8.0)
    force_failure_sum_n: float = 120.0
    force_success_tolerance_n: float = 5.0
    torque_success_tolerance_nm: float = 0.2

    damping_n_s_per_m: float = 0.0
    initial_wall_gap_m: float = 0.040
    sensor_x_offset_m: float = 0.180
    sensor_y_offset_m: float = 0.0
    spring_grid_points: int = 3
    spring_grid_margin_m: float = 0.20
    dt_s: float = 0.02
    seed: int = 7


@dataclass(frozen=True)
class DQNConfig:
    learning_rate: float = 3e-4
    gamma: float = 0.95
    batch_size: int = 64
    replay_capacity: int = 50_000
    target_update_frequency: int = 300
    hidden_sizes: tuple = (64, 64, 32)
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_steps: int = 120_000
    training_episodes: int = 60_000
    max_steps_per_episode: int = 30
    prioritized_replay_alpha: float = 0.6
    prioritized_replay_beta_start: float = 0.4
    prioritized_replay_beta_steps: int = 120_000
