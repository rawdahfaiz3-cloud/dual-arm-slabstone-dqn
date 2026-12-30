"""Research-inspired 7-action slabstone contact-adjustment environment."""
import numpy as np
from slabstone.config import SimulationConfig
from slabstone.physics.spring_array import SpringDamperArray
from slabstone.physics.sensor_model import DualForceTorqueSensors

ACTION_NAMES = (
    "NO_OP",
    "MOVE_PLUS_Z",
    "MOVE_MINUS_Z",
    "ROTATE_PLUS_X",
    "ROTATE_MINUS_X",
    "ROTATE_PLUS_Y",
    "ROTATE_MINUS_Y",
)


class SlabstoneInstallationEnv:
    observation_size = 12
    action_size = len(ACTION_NAMES)

    def __init__(self, config=None, seed=None, randomize_springs=False):
        self.config = config or SimulationConfig()
        self.rng = np.random.default_rng(self.config.seed if seed is None else seed)
        self.randomize_springs = bool(randomize_springs)
        self.sensor_model = DualForceTorqueSensors(
            self.config.sensor_x_offset_m, self.config.sensor_y_offset_m)
        self.spring = self._make_spring(self.config.spring_stiffness_n_per_m)
        self.translation_z = 0.0
        self.rotation_x = 0.0
        self.rotation_y = 0.0
        self.steps = 0
        self.previous_observation = np.zeros(12, dtype=np.float32)
        self.last_observation = self.previous_observation.copy()
        self.last_contact = None
        self.reset()

    def _make_spring(self, stiffness):
        c = self.config
        return SpringDamperArray(
            stiffness_n_per_m=stiffness,
            damping_n_s_per_m=c.damping_n_s_per_m,
            panel_width_m=c.slab_width_m,
            panel_height_m=c.slab_height_m,
            points_per_axis=c.spring_grid_points,
            margin_m=c.spring_grid_margin_m,
            initial_gap_m=c.initial_wall_gap_m,
        )

    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.translation_z = 0.0
        self.rotation_x = 0.0
        self.rotation_y = 0.0
        self.steps = 0
        self.spring = self._make_spring(self.config.spring_stiffness_n_per_m)
        if self.randomize_springs:
            self.spring.k *= float(self.rng.uniform(0.90, 1.10))
            self.spring.gap += self.rng.uniform(-0.003, 0.003, size=len(self.spring.gap))
        self.previous_observation = np.zeros(12, dtype=np.float32)
        self.last_observation, self.last_contact = self._observe()
        return self.last_observation.copy()

    def _observe(self):
        c = self.config
        contact = self.spring.evaluate(
            self.translation_z, self.rotation_x, self.rotation_y, c.dt_s)
        obs = self.sensor_model.measure(contact)
        return obs, contact

    def _error_potential(self, obs):
        c = self.config
        target = c.target_sensor_fz_n
        left_fz, left_tx, left_ty = float(obs[2]), float(obs[3]), float(obs[4])
        right_fz, right_tx, right_ty = float(obs[8]), float(obs[9]), float(obs[10])
        force_err = (abs(left_fz - target) + abs(right_fz - target)) / max(1.0, abs(target))
        torque_err = (abs(left_tx) + abs(right_tx) + abs(left_ty + right_ty)) / max(1e-3, c.torque_success_tolerance_nm)
        return -(0.7 * force_err + 0.3 * min(torque_err, 10.0))

    def step(self, action):
        if not isinstance(action, (int, np.integer)) or not 0 <= int(action) < self.action_size:
            raise ValueError(f"Action must be an integer in [0, {self.action_size-1}]")
        action = int(action)
        c = self.config
        if action == 1:
            self.translation_z += c.translation_increment_m
        elif action == 2:
            self.translation_z -= c.translation_increment_m
        elif action == 3:
            self.rotation_x += c.rotation_x_increment_rad
        elif action == 4:
            self.rotation_x -= c.rotation_x_increment_rad
        elif action == 5:
            self.rotation_y += c.rotation_y_increment_rad
        elif action == 6:
            self.rotation_y -= c.rotation_y_increment_rad
        self.steps += 1
        prev_obs = self.last_observation.copy()
        obs, contact = self._observe()
        self.previous_observation = prev_obs
        self.last_observation = obs.copy()
        self.last_contact = contact
        done, reward, status = self._reward(action, prev_obs, obs)
        info = {
            "status": status,
            "action_name": ACTION_NAMES[action],
            "translation_z_m": self.translation_z,
            "rotation_x_deg": float(np.degrees(self.rotation_x)),
            "rotation_y_deg": float(np.degrees(self.rotation_y)),
            "left_fz_n": float(obs[2]),
            "right_fz_n": float(obs[8]),
            "total_contact_force_n": float(contact.total_force_n[2]),
            "max_penetration_m": float(contact.penetration_m.max(initial=0.0)),
        }
        return obs.copy(), float(reward), bool(done), info

    def _reward(self, action, prev_obs, obs):
        c = self.config
        left_fz, left_tx, left_ty = float(obs[2]), float(obs[3]), float(obs[4])
        right_fz, right_tx, right_ty = float(obs[8]), float(obs[9]), float(obs[10])
        failed = (
            self.steps >= c.max_adjustment_steps
            or abs(self.translation_z) > c.max_translation_m
            or abs(self.rotation_x) > c.max_rotation_x_rad
            or abs(self.rotation_y) > c.max_rotation_y_rad
            or abs(left_fz + right_fz) > c.force_failure_sum_n
        )
        if failed:
            return True, -1.0, "failure"

        target = c.target_sensor_fz_n
        force_ok = (abs(left_fz - target) <= c.force_success_tolerance_n and
                    abs(right_fz - target) <= c.force_success_tolerance_n)
        tx_ok = (abs(left_tx) <= c.torque_success_tolerance_nm and
                 abs(right_tx) <= c.torque_success_tolerance_nm)
        ty_balance_ok = abs(left_ty + right_ty) <= c.torque_success_tolerance_nm
        if force_ok and tx_ok and ty_balance_ok:
            return True, 1.0, "success"

        prev_phi = self._error_potential(prev_obs)
        curr_phi = self._error_potential(obs)
        shaping = 0.95 * curr_phi - prev_phi
        step_penalty = -0.01 if action != 0 else -0.02
        reward = float(np.clip(step_penalty + 0.15 * shaping, -0.5, 0.5))
        return False, reward, "continue"

    def close(self):
        return None

    def state_dict(self):
        return {
            "translation_z_m": self.translation_z,
            "rotation_x_rad": self.rotation_x,
            "rotation_y_rad": self.rotation_y,
            "steps": self.steps,
            "last_observation": self.last_observation.copy(),
        }
