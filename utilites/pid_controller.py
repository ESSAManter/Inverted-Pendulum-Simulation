# control/pid_controller.py

import numpy as np
from typing import Optional, Tuple

def normalize_angle(angle):
    """Normalize angle to [-pi, pi]"""
    return (angle + np.pi) % (2 * np.pi) - np.pi

def calculate_error(reference, measured):
    """Calculate normalized error between reference and measured angles"""
    error = reference - measured
    return normalize_angle(error)


class PIDController:
    """High-performance PID Controller using Tustin transform and numpy operations."""

    def __init__(self, kp: float, ki: float, kd: float,
                 tau: float = 0.02, T: float = 0.01,
                 output_limits: Optional[Tuple[float, float]] = None,
                 integrator_limits: Optional[Tuple[float, float]] = None):
        """
        Initialize PID controller with Tustin transform.

        Args:
            kp: Proportional gain
            ki: Integral gain
            kd: Derivative gain
            tau: Derivative low-pass filter time constant
            T: Sampling time (dt)
            output_limits: Tuple (min, max) for output clamping
            integrator_limits: Tuple (min, max) for integrator anti-wind-up
        """
        # Gains
        self.Kp = kp
        self.Ki = ki
        self.Kd = kd
        self.tau = tau
        self.T = T

        # if T <= 0:
        #     raise ValueError("Sampling time T must be positive.")
        # if tau <= 0:
        #     raise ValueError("Derivative filter time constant tau must be positive.")
        # if output_limits and output_limits[0] >= output_limits[1]:
        #     raise ValueError("Output limits must satisfy min < max.")
        # if integrator_limits and integrator_limits[0] >= integrator_limits[1]:
        #     raise ValueError("Integrator limits must satisfy min < max.")


        # Limits
        # self.limMax = np.float32(output_limits[1]) if output_limits else np.float32(np.inf)
        # self.limMin = np.float32(output_limits[0]) if output_limits else np.float32(-np.inf)
        # self.limMaxInt = np.float32(integrator_limits[1]) if integrator_limits else np.float32(np.inf)
        # self.limMinInt = np.float32(integrator_limits[0]) if integrator_limits else np.float32(-np.inf)

        # Controller state (numpy arrays for performance)
        self.integrator = 0.0
        self.prevError = 0.0
        self.differentiator = 0.0
        self.prevMeasurement = 0.0
        self._prev_measurement_2=0.0

        self.limMaxInt = integrator_limits[1]
        self.limMinInt = integrator_limits[0]

        self.limMax = output_limits[1]
        self.limMin = output_limits[0]
        
        self.out = np.float32(0.0)
        self.a1 = (2.0 * self.tau - self.T) / (2.0 * self.tau + self.T)
        self.b0 = (2.0 * self.Kd) / (2.0 * self.tau + self.T)
        self.b1 = -self.b0  # Important: negative sign for proper derivative

        print(f"PID is construct with this values : kp={self.Kp},ki={self.Ki},kd={self.Kd}")

        #self.reset()
    def update(self, setpoint: float, measurement: float) -> float:
        """
        Update PID controller using Tustin transform implementation.

        Args:
            setpoint: Desired setpoint
            measurement: Current measurement

        Returns:
            Control output
        """
        # Convert inputs to numpy for performance
        setpoint = setpoint
        measurement = measurement

        # Error signal
        error = setpoint - measurement
        #error = calculate_error(setpoint,measurement)
        
        print(f"ERORR={error} , measurement={measurement},setpoint={setpoint}")

        # Proportional term
        proportional = self.Kp * error

        # Integral term (trapezoidal integration)
        self.integrator = self.integrator + 0.5 * self.Ki * self.T * (error + self.prevError)

        # Anti-wind-up via integrator clamping
        self.integrator = np.clip(self.integrator, self.limMinInt, self.limMaxInt)

        # Derivative (band-limited differentiator using Tustin transform)
        self.differentiator = (self.b0 * (measurement - self.prevMeasurement) 
                             + self.b1 * (self.prevMeasurement - self._prev_measurement_2) 
                             - self.a1 * self.differentiator)
        
        self._prev_measurement_2 = self.prevMeasurement
        self.prevMeasurement = measurement
        # Compute output
        self.out = proportional + self.integrator + self.differentiator

        # Apply output limits
        self.out = np.clip(self.out, self.limMin, self.limMax)
        print(f"controller output={self.out} , propotanol={proportional},integrator={self.integrator} , differentiator={self.differentiator}")

        # Store error and measurement for next iteration
        self.prevError = error
        

        return float(self.out)

    def reset(self):
        """Reset controller state."""
        self.integrator = np.float32(0.0)
        self.prevError = np.float32(0.0)
        self.differentiator = np.float32(0.0)
        self.prevMeasurement = np.float32(0.0)
        self.out = np.float32(0.0)

    def set_gains(self, kp: float, ki: float, kd: float):
        """Update PID gains."""
        self.Kp = np.float32(kp)
        self.Ki = np.float32(ki)
        self.Kd = np.float32(kd)

    def set_limits(self, output_limits: Optional[Tuple[float, float]] = None,
                   integrator_limits: Optional[Tuple[float, float]] = None):
        """Update controller limits."""
        if output_limits:
            self.limMax = np.float32(output_limits[1])
            self.limMin = np.float32(output_limits[0])
        if integrator_limits:
            self.limMaxInt = np.float32(integrator_limits[1])
            self.limMinInt = np.float32(integrator_limits[0])