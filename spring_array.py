"""Nine-point unilateral spring-damper model for wall/filling contact.

Coordinates: panel-local X/Y span the panel face; +Z is toward the wall.
The reaction force on the panel is therefore along -Z. This sign convention
makes the paper's target sensor force (-30 N) explicit and testable.
"""
from dataclasses import dataclass
import numpy as np

@dataclass
class SpringArrayResult:
    points_xy_m: np.ndarray       # (9, 2)
    penetration_m: np.ndarray    # (9,)
    force_on_panel_n: np.ndarray # (9, 3), panel-local coordinates
    total_force_n: np.ndarray    # (3,)
    total_torque_nm: np.ndarray  # (3,), moment about panel centre

class SpringDamperArray:
    def __init__(self, stiffness_n_per_m=250.0, damping_n_s_per_m=0.0,
                 panel_width_m=0.5, panel_height_m=0.5, points_per_axis=3,
                 margin_m=0.20, initial_gap_m=0.04):
        if stiffness_n_per_m <= 0:
            raise ValueError("Spring stiffness must be positive")
        if damping_n_s_per_m < 0:
            raise ValueError("Damping coefficient cannot be negative")
        if points_per_axis < 2:
            raise ValueError("At least two spring points per axis are required")
        self.k = float(stiffness_n_per_m)
        self.c = float(damping_n_s_per_m)
        xs = np.linspace(-margin_m, margin_m, points_per_axis)
        ys = np.linspace(-margin_m, margin_m, points_per_axis)
        self.points_xy = np.array([(x, y) for y in ys for x in xs], dtype=float)
        gaps = np.asarray(initial_gap_m, dtype=float)
        if gaps.ndim == 0:
            self.gap = np.full(len(self.points_xy), float(gaps), dtype=float)
        elif gaps.shape == (len(self.points_xy),):
            self.gap = gaps.copy()
        else:
            raise ValueError(f"initial_gap_m must be a scalar or {len(self.points_xy)} values")
        self.previous_penetration = np.zeros(len(self.points_xy), dtype=float)

    def reset(self):
        self.previous_penetration[:] = 0.0

    def evaluate(self, translation_z_m, rotation_x_rad, rotation_y_rad, dt_s=0.02):
        if dt_s <= 0:
            raise ValueError("dt_s must be positive")
        x = self.points_xy[:, 0]
        y = self.points_xy[:, 1]
        # Small-angle rigid-plane displacement: z + rx*y - ry*x.
        face_advance = float(translation_z_m) + float(rotation_x_rad) * y - float(rotation_y_rad) * x
        penetration = np.maximum(0.0, face_advance - self.gap)
        penetration_rate = (penetration - self.previous_penetration) / dt_s
        # Unilateral contact: springs cannot pull the slab away from the wall.
        magnitude = np.maximum(0.0, self.k * penetration + self.c * np.maximum(penetration_rate, 0.0))
        forces = np.zeros((len(penetration), 3), dtype=float)
        forces[:, 2] = -magnitude
        points = np.column_stack([x, y, np.zeros_like(x)])
        total_force = forces.sum(axis=0)
        moments = np.cross(points, forces)
        total_torque = moments.sum(axis=0)
        self.previous_penetration = penetration.copy()
        return SpringArrayResult(self.points_xy.copy(), penetration, forces,
                                 total_force, total_torque)
