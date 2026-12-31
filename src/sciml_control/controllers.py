"""Optimal control synthesis: Continuous-Time LQR and Constrained Receding-Horizon MPC."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.linalg import expm, solve_continuous_are, solve_discrete_are
from scipy.optimize import minimize


class LQRController:
    """Infinite-horizon continuous-time Linear Quadratic Regulator (CARE solver)."""

    def __init__(
        self,
        A: np.ndarray,
        B: np.ndarray,
        Q: np.ndarray,
        R: np.ndarray,
        u_max: float = np.inf,
    ) -> None:
        self.A = np.asarray(A, dtype=np.float64)
        self.B = np.asarray(B, dtype=np.float64)
        self.Q = np.asarray(Q, dtype=np.float64)
        self.R = np.asarray(R, dtype=np.float64)
        self.u_max = float(u_max)
        self.P = solve_continuous_are(self.A, self.B, self.Q, self.R)
        self.K = np.linalg.solve(self.R, self.B.T @ self.P)

    def act(self, x: np.ndarray, x_ref: np.ndarray | None = None) -> float:
        err = x if x_ref is None else (x - x_ref)
        u = float(-(self.K @ err).item())
        return float(np.clip(u, -self.u_max, self.u_max))


class RecedingHorizonMPC:
    """Constrained Linear-Quadratic Receding-Horizon Model Predictive Controller.

    Discretizes (A, B) via exact matrix exponential (ZOH), builds condensed prediction
    matrices over horizon N, and solves the box-constrained QP at every control step
    with warm-starting from the shifted previous optimal sequence.
    """

    def __init__(
        self,
        A: np.ndarray,
        B: np.ndarray,
        Q: np.ndarray,
        R: float,
        dt: float,
        horizon: int = 20,
        u_max: float = 15.0,
        terminal_weight: float = 5.0,
    ) -> None:
        self.nx = A.shape[0]
        self.N = horizon
        self.u_max = float(u_max)
        self.Ad, self.Bd = self._discretize_zoh(A, B, dt)

        # Build condensed prediction matrices: X_stack = Sx @ x0 + Su @ U
        Sx = np.zeros((self.N * self.nx, self.nx))
        Su = np.zeros((self.N * self.nx, self.N))
        A_pow = np.eye(self.nx)
        for k in range(self.N):
            A_pow = A_pow @ self.Ad
            Sx[k * self.nx : (k + 1) * self.nx, :] = A_pow
            for j in range(k + 1):
                mat = np.linalg.matrix_power(self.Ad, k - j) @ self.Bd
                Su[k * self.nx : (k + 1) * self.nx, j : j + 1] = mat

        # Infinite-horizon DARE terminal cost guarantees closed-loop stability
        P_term = solve_discrete_are(self.Ad, self.Bd, Q, np.array([[float(R)]]))
        Q_blocks = [Q] * (self.N - 1) + [P_term]
        Q_bar = np.block(
            [
                [Q_blocks[i] if i == j else np.zeros_like(Q) for j in range(self.N)]
                for i in range(self.N)
            ]
        )
        R_bar = float(R) * np.eye(self.N)

        self.H = 2.0 * (Su.T @ Q_bar @ Su + R_bar)
        self.F = 2.0 * (Su.T @ Q_bar @ Sx)
        self.bounds = [(-self.u_max, self.u_max)] * self.N
        self._u_prev = np.zeros(self.N, dtype=np.float64)

    @staticmethod
    def _discretize_zoh(A: np.ndarray, B: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray]:
        nx = A.shape[0]
        nu = B.shape[1]
        M = np.zeros((nx + nu, nx + nu), dtype=np.float64)
        M[:nx, :nx] = A * dt
        M[:nx, nx:] = B * dt
        Md = expm(M)
        return Md[:nx, :nx], Md[:nx, nx:]

    def reset(self) -> None:
        self._u_prev = np.zeros(self.N, dtype=np.float64)

    def act(self, x: np.ndarray, x_ref: np.ndarray | None = None) -> float:
        err = x if x_ref is None else (x - x_ref)
        f_vec = self.F @ err

        def obj(u_vec: np.ndarray) -> tuple[float, np.ndarray]:
            val = 0.5 * float(u_vec @ self.H @ u_vec) + float(f_vec @ u_vec)
            grad = self.H @ u_vec + f_vec
            return val, grad

        u0 = np.roll(self._u_prev, -1)
        u0[-1] = 0.0
        res = minimize(
            obj,
            u0,
            method="L-BFGS-B",
            jac=True,
            bounds=self.bounds,
            options={"maxiter": 35, "ftol": 1e-8},
        )
        self._u_prev = res.x
        return float(np.clip(res.x[0], -self.u_max, self.u_max))


@dataclass(frozen=True)
class ControlMetrics:
    itae: float
    iae: float
    control_energy: float
    peak_angle_deg: float
    settling_time_s: float


def compute_control_metrics(
    t: np.ndarray,
    theta_rad: np.ndarray,
    u_seq: np.ndarray,
    settle_band_deg: float = 1.0,
) -> ControlMetrics:
    """Compute standard control engineering performance indices."""
    dt = float(t[1] - t[0])
    err = np.abs(theta_rad)
    itae = float(np.sum(t * err) * dt)
    iae = float(np.sum(err) * dt)
    energy = float(np.sum(u_seq ** 2) * dt)
    theta_deg = np.rad2deg(err)
    peak_deg = float(np.max(theta_deg))

    outside = np.where(theta_deg > settle_band_deg)[0]
    settling_time = float(t[outside[-1]]) if len(outside) > 0 else 0.0
    return ControlMetrics(itae, iae, energy, peak_deg, settling_time)
