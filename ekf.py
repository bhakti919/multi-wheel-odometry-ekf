from typing import List, Tuple
import math
import numpy as np

# Process and measurement covariance defaults (tuned for the simulated robot)
DEFAULT_Q = np.diag([1e-4, 1e-4, 1e-5, 1e-2, 1e-3])
DEFAULT_R = (0.05 ** 2) * np.eye(4)

class EKFOdometry:
    """
    Extended Kalman Filter for a simple differential-drive-like robot.

    State vector x = [x, y, theta, v, omega]^T
    Measurement: four wheel linear velocities (wl1, wl2, wr1, wr2)
    """
    def __init__(self, wheel_base: float, dt: float = 1.0/50.0,
                 Q: np.ndarray = None, R: np.ndarray = None):
        self.b = float(wheel_base)  # Wheel base width (b)
        self.dt = float(dt)
        
        # State: [x, y, theta, v, omega]
        self.x = np.zeros((5, 1), dtype=float)
        # Covariance matrix P
        self.P = np.eye(5) * 1e-3
        # Process noise covariance Q
        self.Q = DEFAULT_Q if Q is None else Q
        # Measurement noise covariance R
        self.R = DEFAULT_R if R is None else R

    def set_dt(self, dt: float):
        """Sets the time step for the prediction."""
        self.dt = float(dt)

    def set_state(self, x0: float, y0: float, theta0: float,
                  v0: float = 0.0, w0: float = 0.0) -> None:
        """Initializes the EKF state vector and covariance."""
        # Set the state vector x
        self.x[:, 0] = np.array([x0, y0, theta0, v0, w0], dtype=float)
        # Reset covariance matrix P
        self.P = np.eye(5) * 1e-3

    def get_state(self) -> Tuple[float, float, float, float, float]:
        """Returns the current estimated state as a flat tuple."""
        s = self.x.flatten()
        return float(s[0]), float(s[1]), float(s[2]), float(s[3]), float(s[4])

    def predict(self) -> None:
        """
        EKF predict step using the motion model:
        x' = x + v * cos(theta) * dt
        y' = y + v * sin(theta) * dt
        theta' = theta + omega * dt
        v', omega' assumed constant (process noise applied)
        """
        theta = float(self.x[2, 0])
        v = float(self.x[3, 0])
        omega = float(self.x[4, 0])
        dt = self.dt

        # Nonlinear state propagation (f(x))
        x_pred = np.zeros((5, 1), dtype=float)
        x_pred[0, 0] = self.x[0, 0] + v * math.cos(theta) * dt  # x' = x + v*cos(theta)*dt
        x_pred[1, 0] = self.x[1, 0] + v * math.sin(theta) * dt  # y' = y + v*sin(theta)*dt
        x_pred[2, 0] = self.x[2, 0] + omega * dt               # theta' = theta + omega*dt
        x_pred[3, 0] = v                                       # v' = v
        x_pred[4, 0] = omega                                   # omega' = omega

        # Jacobian F = df/dx (linearization of the motion model)
        F = np.eye(5, dtype=float)
        F[0, 2] = -v * math.sin(theta) * dt  # dx'/d(theta)
        F[0, 3] = math.cos(theta) * dt       # dx'/dv
        F[1, 2] = v * math.cos(theta) * dt   # dy'/d(theta)
        F[1, 3] = math.sin(theta) * dt       # dy'/dv
        F[2, 4] = dt                         # d(theta')/d(omega)

        # State and Covariance prediction
        self.x = x_pred
        # P_pred = F @ P @ F.T + Q
        self.P = F @ self.P @ F.T + self.Q

    def update_from_wheels(self, wheel_vels: List[float]) -> None:
        """
        Update using wheel velocity measurements (z).
        Measurement model (h(x)) maps v and omega to wheel linear velocities:
        left wheels:  wl = v - omega * (b/2)
        right wheels: wr = v + omega * (b/2)
        We expect 4 measurements: [wl1, wl2, wr1, wr2]
        """
        if len(wheel_vels) != 4:
            raise ValueError("wheel_vels must be length 4: [wl1, wl2, wr1, wr2]")

        # 1. Jacobian H = dh/dx (linearization of the measurement model)
        H = np.zeros((4, 5), dtype=float)
        half_b = self.b / 2.0
        
        # Left wheels (wl = v - omega * (b/2))
        H[0, 3] = 1.0  # dwl/dv
        H[0, 4] = -half_b # dwl/d(omega)
        H[1, 3] = 1.0  # dwl/dv (for the second left wheel)
        H[1, 4] = -half_b # dwl/d(omega)

        # Right wheels (wr = v + omega * (b/2))
        H[2, 3] = 1.0  # dwr/dv
        H[2, 4] = +half_b # dwr/d(omega)
        H[3, 3] = 1.0  # dwr/dv (for the second right wheel)
        H[3, 4] = +half_b # dwr/d(omega)

        # 2. Compute components for Kalman gain K
        
        # Measurement vector z (Actual measurements)
        z = np.array(wheel_vels, dtype=float).reshape((4, 1))
        
        # Predicted measurement z_pred = h(x)
        # Note: z_pred = H @ self.x (since h(x) is linear in v and omega, which are the only non-zero elements in H @ x)
        z_pred = H @ self.x 
        
        # Innovation y = z - z_pred
        y = z - z_pred
        
        # Innovation covariance S = H @ P @ H.T + R
        S = H @ self.P @ H.T + self.R
        
        # Kalman gain K = P @ H.T @ S^-1
        K = self.P @ H.T @ np.linalg.inv(S)

        # 3. State and Covariance Update
        
        # Update state: x_new = x_pred + K @ y
        self.x = self.x + K @ y
        
        # Update covariance: P_new = (I - K @ H) @ P_pred
        I = np.eye(5)
        self.P = (I - K @ H) @ self.P