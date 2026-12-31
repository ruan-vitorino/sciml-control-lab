"""Sparse Identification of Nonlinear Dynamics (SINDy) with Savitzky-Golay differentiation."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.signal import savgol_filter


@dataclass
class SINDyResult:
    """Container for discovered sparse dynamical model."""

    coefficients: np.ndarray          # Shape (n_features, n_states)
    feature_names: list[str]
    state_names: list[str]
    r2_score: float
    equations: list[str]

    def summary(self) -> str:
        header = f"SINDy Discovered Equations (derivative R^2 = {self.r2_score:.5f}):"
        return "\n".join([header, *self.equations])


class SINDyIdentifier:
    """Sequential Thresholded Least Squares (STLSQ) for nonlinear system identification.

    Builds a physics-informed feature library Theta(X, U) containing linear, polynomial,
    trigonometric, and smooth-friction (tanh) basis functions, then solves:
        dX/dt ≈ Theta(X, U) @ Xi
    with iterative hard thresholding to recover parsimonious governing ODEs.
    """

    def __init__(
        self,
        threshold: float = 0.05,
        alpha: float = 1e-4,
        max_iter: int = 15,
        include_trig: bool = True,
        include_tanh: bool = True,
        tanh_scale: float = 4.0,
        savgol_window: int = 15,
        savgol_polyorder: int = 3,
    ) -> None:
        self.threshold = threshold
        self.alpha = alpha
        self.max_iter = max_iter
        self.include_trig = include_trig
        self.include_tanh = include_tanh
        self.tanh_scale = tanh_scale
        self.savgol_window = savgol_window
        self.savgol_polyorder = savgol_polyorder
        self.result_: SINDyResult | None = None

    def _build_library(
        self,
        X: np.ndarray,
        U: np.ndarray,
        state_names: list[str],
        input_name: str = "u",
    ) -> tuple[np.ndarray, list[str]]:
        n_samples, nx = X.shape
        U_col = U.reshape(-1, 1)
        cols: list[np.ndarray] = [np.ones((n_samples, 1))]
        names: list[str] = ["1"]

        # Linear state and input terms
        for i in range(nx):
            cols.append(X[:, i : i + 1])
            names.append(state_names[i])
        cols.append(U_col)
        names.append(input_name)

        # Quadratic state terms
        for i in range(nx):
            for j in range(i, nx):
                cols.append(X[:, i : i + 1] * X[:, j : j + 1])
                names.append(f"{state_names[i]}*{state_names[j]}" if i != j else f"{state_names[i]}^2")

        # Trigonometric terms (useful for rotational / pendulum plants)
        if self.include_trig:
            for i in range(nx):
                cols.append(np.sin(X[:, i : i + 1]))
                names.append(f"sin({state_names[i]})")
                cols.append(np.cos(X[:, i : i + 1]))
                names.append(f"cos({state_names[i]})")

        # Smooth Coulomb friction basis
        if self.include_tanh:
            for i in range(nx):
                cols.append(np.tanh(self.tanh_scale * X[:, i : i + 1]))
                names.append(f"tanh({self.tanh_scale:g}*{state_names[i]})")

        return np.hstack(cols), names

    def estimate_derivatives(self, X: np.ndarray, dt: float) -> np.ndarray:
        """Noise-robust time derivative estimation via Savitzky-Golay polynomial smoothing."""
        win = min(self.savgol_window, len(X) if len(X) % 2 == 1 else len(X) - 1)
        win = max(win, self.savgol_polyorder + 2)
        if win % 2 == 0:
            win += 1
        return savgol_filter(X, window_length=win, polyorder=self.savgol_polyorder, deriv=1, delta=dt, axis=0)

    def fit(
        self,
        X: np.ndarray,
        U: np.ndarray,
        dt: float,
        state_names: list[str] | None = None,
        dX_dt: np.ndarray | None = None,
    ) -> SINDyResult:
        X = np.asarray(X, dtype=np.float64)
        U = np.asarray(U, dtype=np.float64)
        nx = X.shape[1]
        if state_names is None:
            state_names = [f"x{i}" for i in range(nx)]

        if dX_dt is None:
            dX_dt = self.estimate_derivatives(X, dt)

        # Trim edge samples where Savitzky-Golay boundary artifacts occur
        trim = min(self.savgol_window // 2, len(X) // 10)
        if trim > 0:
            X_fit = X[trim:-trim]
            U_fit = U[trim:-trim]
            dX_fit = dX_dt[trim:-trim]
        else:
            X_fit, U_fit, dX_fit = X, U, dX_dt

        Theta, feature_names = self._build_library(X_fit, U_fit, state_names)
        n_features = Theta.shape[1]

        # Normalize columns for scale-invariant thresholding
        col_norms = np.linalg.norm(Theta, axis=0)
        col_norms = np.where(col_norms < 1e-12, 1.0, col_norms)
        Theta_norm = Theta / col_norms

        # Initial Ridge solve
        gram = Theta_norm.T @ Theta_norm + self.alpha * np.eye(n_features)
        Xi_norm = np.linalg.solve(gram, Theta_norm.T @ dX_fit)
        Xi = Xi_norm / col_norms[:, None]

        # STLSQ iterative thresholding
        for _ in range(self.max_iter):
            small_inds = np.abs(Xi) < self.threshold
            Xi[small_inds] = 0.0
            for state_idx in range(nx):
                big_inds = ~small_inds[:, state_idx]
                if not np.any(big_inds):
                    continue
                Th_sub = Theta[:, big_inds]
                reg = self.alpha * np.eye(Th_sub.shape[1])
                Xi[big_inds, state_idx] = np.linalg.solve(
                    Th_sub.T @ Th_sub + reg,
                    Th_sub.T @ dX_fit[:, state_idx],
                )

        pred = Theta @ Xi
        ss_res = np.sum((dX_fit - pred) ** 2)
        ss_tot = np.sum((dX_fit - np.mean(dX_fit, axis=0)) ** 2) + 1e-12
        r2 = float(1.0 - ss_res / ss_tot)

        equations: list[str] = []
        for s_idx, s_name in enumerate(state_names):
            terms = []
            for f_idx, f_name in enumerate(feature_names):
                c = Xi[f_idx, s_idx]
                if abs(c) >= 1e-4:
                    terms.append(f"{c:+.3f}*{f_name}" if f_name != "1" else f"{c:+.3f}")
            rhs = " ".join(terms) if terms else "0.000"
            equations.append(f"d({s_name})/dt = {rhs}")

        self.result_ = SINDyResult(
            coefficients=Xi,
            feature_names=feature_names,
            state_names=state_names,
            r2_score=r2,
            equations=equations,
        )
        return self.result_

    def predict_derivative(self, x: np.ndarray, u: float) -> np.ndarray:
        if self.result_ is None:
            raise RuntimeError("Call fit() before predict_derivative().")
        X_in = np.asarray(x, dtype=np.float64).reshape(1, -1)
        U_in = np.array([u], dtype=np.float64)
        Theta, _ = self._build_library(X_in, U_in, self.result_.state_names)
        return (Theta @ self.result_.coefficients).ravel()
