"""Two idealized six-axis sensors with transparent load-sharing assumptions."""
import numpy as np

class DualForceTorqueSensors:
    """Split 9 contact springs between two sensor mounts along panel X.

    Points on x<0 are assigned to the left sensor, x>0 to the right sensor;
    points on the centreline are divided equally. Each sensor wrench is the
    resultant force and moment about its assumed panel-local mount point.
    This is a simplified quasi-static load-sharing model, not a calibrated
    model of a particular commercial F/T transducer or arm compliance.
    """
    def __init__(self, sensor_x_offset_m=0.18, sensor_y_offset_m=0.0):
        self.left_mount = np.array([-sensor_x_offset_m, -sensor_y_offset_m, 0.0])
        self.right_mount = np.array([sensor_x_offset_m, sensor_y_offset_m, 0.0])

    def measure(self, contact_result, noise_std=0.0, rng=None):
        points = np.column_stack([contact_result.points_xy_m,
                                  np.zeros(len(contact_result.points_xy_m))])
        forces = contact_result.force_on_panel_n
        left_force = np.zeros(3); left_torque = np.zeros(3)
        right_force = np.zeros(3); right_torque = np.zeros(3)
        for point, force in zip(points, forces):
            x = point[0]
            if x < -1e-12:
                shares = ((self.left_mount, 1.0, "left"),)
            elif x > 1e-12:
                shares = ((self.right_mount, 1.0, "right"),)
            else:
                shares = ((self.left_mount, 0.5, "left"),
                          (self.right_mount, 0.5, "right"))
            for mount, fraction, side in shares:
                f = force * fraction
                tau = np.cross(point - mount, f)
                if side == "left":
                    left_force += f; left_torque += tau
                else:
                    right_force += f; right_torque += tau
        state = np.concatenate([left_force, left_torque, right_force, right_torque]).astype(np.float32)
        if noise_std > 0:
            rng = rng or np.random.default_rng()
            state += rng.normal(0.0, noise_std, size=12).astype(np.float32)
        if state.shape != (12,):
            raise RuntimeError(f"Expected 12 sensor values, got {state.shape}")
        return state
