"""Nonlinear electromechanical physical plants with deterministic RK4 integration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable
import numpy as np


@dataclass(frozen=True)
class NonlinearDCMotor:
    """DC motor with coupled armature dynamics and nonlinear Coulomb + Stribeck friction.

    State vector: x = [omega (rad/s), current (A)]
    Control input: u = [voltage (V)]
    """

    J: float = 0.015       # Rotor inertia [kg*m^2]
    b: float = 0.04        # Viscous damping [N*m*s/rad]
    Kt: float = 0.65       # Torque constant [N*m/A]
    Ke: float = 0.65       # Back-EMF constant [V*s/rad]
    R: float = 1.8         # Armature resistance [Ohm]
    L: float = 0.05        # Armature inductance [H]
    tau_c: float = 0.12    # Coulomb friction torque [N*m]
    tau_s: float = 0.08    # Stribeck peak friction [N*m]
    omega_s: float = 1.5   # Stribeck velocity [rad/s]
    eps: float = 0.25      # Smooth sign width [rad/s]

    def friction_torque(self, omega: float) -> float:
        s = np.tanh(omega / self.eps)
        stribeck = self.tau_s * np.exp(-((omega / self.omega_s) ** 2))
        return (self.tau_c + stribeck) * s

    def dynamics(self, x: np.ndarray, u: float, load_torque: float = 0.0) -> np.ndarray:
        omega, current = float(x[0]), float(x[1])
        d_omega = (self.Kt * current - self.b * omega - self.friction_torque(omega) - load_torque) / self.J
        d_current = (float(u) - self.R * current - self.Ke * omega) / self.L
        return np.array([d_omega, d_current], dtype=np.float64)


@dataclass(frozen=True)
class InvertedPendulumCart:
    """Classic nonlinear inverted pendulum on a cart with viscous damping.

    State vector: x = [pos (m), vel (m/s), theta (rad, 0=upright), omega (rad/s)]
    Control input: u = horizontal force F (N)
    """

    M: float = 1.0      # Cart mass [kg]
    m: float = 0.25     # Pendulum bob mass [kg]
    l: float = 0.5      # Pendulum half-length [m]
    b: float = 0.1      # Cart friction [N*s/m]
    c: float = 0.02     # Pendulum joint damping [N*m*s/rad]
    g: float = 9.81     # Gravity [m/s^2]

    def dynamics(self, x: np.ndarray, u: float, disturbance: float = 0.0) -> np.ndarray:
        _, x_dot, theta, theta_dot = [float(v) for v in x]
        sin_t = np.sin(theta)
        cos_t = np.cos(theta)
        total_m = self.M + self.m
        force = float(u) + float(disturbance)

        denom = self.l * (4.0 / 3.0 - (self.m * cos_t * cos_t) / total_m)
        temp = (force + self.m * self.l * theta_dot * theta_dot * sin_t - self.b * x_dot) / total_m
        theta_ddot = (self.g * sin_t - cos_t * temp - (self.c * theta_dot) / (self.m * self.l)) / denom
        x_ddot = temp - (self.m * self.l * theta_ddot * cos_t) / total_m
        return np.array([x_dot, x_ddot, theta_dot, theta_ddot], dtype=np.float64)

    def linearize_upright(self) -> tuple[np.ndarray, np.ndarray]:
        """Exact analytical Jacobian (A, B) around the upright equilibrium x = 0, u = 0."""
        total_m = self.M + self.m
        p = self.l * (4.0 / 3.0 - self.m / total_m)

        A = np.zeros((4, 4), dtype=np.float64)
        B = np.zeros((4, 1), dtype=np.float64)

        A[0, 1] = 1.0
        A[2, 3] = 1.0

        # d(theta_ddot)/d(...)
        d_td_dxd = (self.b / total_m) / p
        d_td_dth = self.g / p
        d_td_dthd = -(self.c / (self.m * self.l)) / p
        d_td_du = -(1.0 / total_m) / p

        A[3, 1] = d_td_dxd
        A[3, 2] = d_td_dth
        A[3, 3] = d_td_dthd
        B[3, 0] = d_td_du

        # d(x_ddot)/d(...)
        factor = self.m * self.l / total_m
        A[1, 1] = -(self.b / total_m) - factor * d_td_dxd
        A[1, 2] = -factor * d_td_dth
        A[1, 3] = -factor * d_td_dthd
        B[1, 0] = (1.0 / total_m) - factor * d_td_du

        return A, B


def rk4_step(
    f: Callable[[np.ndarray, float], np.ndarray],
    x: np.ndarray,
    u: float,
    dt: float,
) -> np.ndarray:
    """Single 4th-order Runge-Kutta integration step."""
    k1 = f(x, u)
    k2 = f(x + 0.5 * dt * k1, u)
    k3 = f(x + 0.5 * dt * k2, u)
    k4 = f(x + dt * k3, u)
    return x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def simulate_rk4(
    f: Callable[[np.ndarray, float], np.ndarray],
    x0: np.ndarray,
    u_seq: np.ndarray,
    dt: float,
    noise_std: float = 0.0,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Simulate a continuous-time system with RK4 and optional Gaussian sensor noise.

    Returns:
        t: time vector of shape (N,)
        x_true: clean states of shape (N, nx)
        x_meas: noisy measured states of shape (N, nx)
    """
    n_steps = len(u_seq)
    nx = len(x0)
    t = np.arange(n_steps, dtype=np.float64) * dt
    x_true = np.zeros((n_steps, nx), dtype=np.float64)
    x_true[0] = np.asarray(x0, dtype=np.float64)

    for k in range(n_steps - 1):
        x_true[k + 1] = rk4_step(f, x_true[k], float(u_seq[k]), dt)

    if noise_std > 0.0:
        rng = np.random.default_rng(seed)
        x_meas = x_true + rng.normal(0.0, noise_std, size=x_true.shape)
    else:
        x_meas = x_true.copy()

    return t, x_true, x_meas
