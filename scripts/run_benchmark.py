"""End-to-end SciML Control Lab benchmark and figure generator."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sciml_control import (
    InvertedPendulumCart,
    LQRController,
    NonlinearDCMotor,
    PhysicsInformedTwin,
    RecedingHorizonMPC,
    SINDyIdentifier,
    compute_control_metrics,
    simulate_rk4,
    train_pinn_twin,
)

ASSETS = ROOT / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)


def set_plot_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "#0d1117",
            "axes.facecolor": "#161b22",
            "axes.edgecolor": "#30363d",
            "axes.labelcolor": "#e6edf3",
            "text.color": "#e6edf3",
            "xtick.color": "#8b949e",
            "ytick.color": "#8b949e",
            "grid.color": "#21262d",
            "legend.facecolor": "#161b22",
            "legend.edgecolor": "#30363d",
            "font.size": 10,
        }
    )


def run_motor_sindy_and_pinn() -> dict:
    motor = NonlinearDCMotor()
    dt = 0.005
    n_steps = 1600
    t_grid = np.arange(n_steps) * dt
    # Multi-sine + chirp excitation to richly excite nonlinear friction regimes
    u_train = (
        6.0 * np.sin(1.4 * t_grid)
        + 3.5 * np.sin(4.3 * t_grid + 0.5)
        + 2.5 * np.cos(0.7 * t_grid)
    )
    t, x_true, x_meas = simulate_rk4(
        motor.dynamics,
        x0=np.array([0.0, 0.0]),
        u_seq=u_train,
        dt=dt,
        noise_std=0.015,
        seed=7,
    )

    # 1. Symbolic discovery via SINDy
    sindy = SINDyIdentifier(
        threshold=0.8,
        alpha=1e-3,
        include_trig=False,
        include_tanh=True,
        tanh_scale=4.0,
        savgol_window=17,
    )
    sindy_res = sindy.fit(x_meas, u_train, dt, state_names=["omega", "i"])

    # Open-loop rollout on unseen validation input
    u_val = 5.0 * np.sin(2.1 * t_grid) + 4.0 * np.sign(np.sin(0.9 * t_grid))
    _, x_val_true, _ = simulate_rk4(motor.dynamics, np.array([0.0, 0.0]), u_val, dt, noise_std=0.0)
    _, x_sindy_roll, _ = simulate_rk4(sindy.predict_derivative, np.array([0.0, 0.0]), u_val, dt, noise_std=0.0)

    # 2. Physics-Informed Neural Digital Twin (nominal linear physics + learned nonlinear residual)
    A_nom = np.array([[-motor.b / motor.J, motor.Kt / motor.J], [-motor.Ke / motor.L, -motor.R / motor.L]])
    B_nom = np.array([[0.0], [1.0 / motor.L]])
    torch.manual_seed(42)
    pinn = PhysicsInformedTwin(state_dim=2, input_dim=1, hidden_dim=48, A_nom=A_nom, B_nom=B_nom)
    hist = train_pinn_twin(pinn, x_meas, u_train, dt, epochs=320, lr=4e-3, physics_weight=1e-3)

    # Rollout PINN on unseen validation excitation
    x_pinn_roll = np.zeros_like(x_val_true)
    with torch.no_grad():
        state = torch.tensor(x_val_true[0:1], dtype=torch.float32)
        for k in range(n_steps - 1):
            u_k = torch.tensor([[u_val[k]]], dtype=torch.float32)
            state = pinn.rk4_step(state, u_k, dt)
            x_pinn_roll[k + 1] = state.numpy()[0]

    sindy_rmse = float(np.sqrt(np.mean((x_sindy_roll[:, 0] - x_val_true[:, 0]) ** 2)))
    pinn_rmse = float(np.sqrt(np.mean((x_pinn_roll[:, 0] - x_val_true[:, 0]) ** 2)))

    # Plot 1: SINDy & PINN validation rollout
    fig, axes = plt.subplots(2, 1, figsize=(10.5, 6.2), sharex=True)
    axes[0].plot(t, x_val_true[:, 0], color="#58a6ff", lw=2.2, label="True Nonlinear Plant (Stribeck + Coulomb)")
    axes[0].plot(t, x_sindy_roll[:, 0], "--", color="#f0883e", lw=1.8, label=f"SINDy Symbolic Rollout (RMSE={sindy_rmse:.3f} rad/s)")
    axes[0].plot(t, x_pinn_roll[:, 0], ":", color="#3fb950", lw=2.2, label=f"PINN Digital Twin (RMSE={pinn_rmse:.3f} rad/s)")
    axes[0].set_ylabel("Angular Velocity ω [rad/s]")
    axes[0].set_title("Unseen Open-Loop Rollout: Symbolic SINDy vs. Physics-Informed Neural Twin", fontweight="bold")
    axes[0].grid(True, alpha=0.5)
    axes[0].legend(loc="upper right")

    axes[1].plot(t, x_val_true[:, 1], color="#58a6ff", lw=2.0, label="True Armature Current")
    axes[1].plot(t, x_pinn_roll[:, 1], "--", color="#3fb950", lw=1.8, label="PINN Predicted Current")
    axes[1].set_xlabel("Time [s]")
    axes[1].set_ylabel("Armature Current i [A]")
    axes[1].grid(True, alpha=0.5)
    axes[1].legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(ASSETS / "sindy_pinn_validation.png", dpi=150)
    plt.close(fig)

    # Plot 2: PINN Training Convergence
    fig, ax = plt.subplots(figsize=(8.5, 4.0))
    ax.semilogy(hist.total_loss, color="#a371f7", lw=2.0, label="Total Loss (Data + Physics Prior)")
    ax.semilogy(hist.data_loss, color="#58a6ff", lw=1.6, linestyle="--", label="RK4 Rollout MSE")
    ax.set_title("Physics-Informed Digital Twin Training Convergence", fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss (log scale)")
    ax.grid(True, alpha=0.5)
    ax.legend()
    fig.tight_layout()
    fig.savefig(ASSETS / "pinn_training_curve.png", dpi=150)
    plt.close(fig)

    return {
        "sindy_r2": round(sindy_res.r2_score, 5),
        "sindy_equations": sindy_res.equations,
        "sindy_val_omega_rmse": round(sindy_rmse, 4),
        "pinn_val_omega_rmse": round(pinn_rmse, 4),
        "pinn_final_loss": round(hist.total_loss[-1], 6),
    }


def run_pendulum_lqr_vs_mpc() -> dict:
    plant = InvertedPendulumCart()
    A, B = plant.linearize_upright()
    Q = np.diag([2.0, 0.5, 35.0, 3.0])
    R = np.array([[0.15]])
    u_max = 12.0
    dt = 0.02
    n_steps = 300
    t = np.arange(n_steps) * dt

    lqr = LQRController(A, B, Q, R, u_max=u_max)
    mpc = RecedingHorizonMPC(A, B, Q, float(R[0, 0]), dt=dt, horizon=22, u_max=u_max, terminal_weight=8.0)

    def simulate_closed_loop(controller) -> tuple[np.ndarray, np.ndarray]:
        x = np.zeros((n_steps, 4))
        u = np.zeros(n_steps)
        x[0] = np.array([0.0, 0.0, np.deg2rad(16.0), 0.0])
        for k in range(n_steps - 1):
            u[k] = controller.act(x[k])
            # External impulse kick at t = 2.6 s
            dist = 6.5 if 130 <= k < 136 else 0.0
            f = lambda st, act: plant.dynamics(st, act, disturbance=dist)
            k1 = f(x[k], u[k])
            k2 = f(x[k] + 0.5 * dt * k1, u[k])
            k3 = f(x[k] + 0.5 * dt * k2, u[k])
            k4 = f(x[k] + dt * k3, u[k])
            x[k + 1] = x[k] + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        u[-1] = controller.act(x[-1])
        return x, u

    x_lqr, u_lqr = simulate_closed_loop(lqr)
    x_mpc, u_mpc = simulate_closed_loop(mpc)

    m_lqr = compute_control_metrics(t, x_lqr[:, 2], u_lqr)
    m_mpc = compute_control_metrics(t, x_mpc[:, 2], u_mpc)

    fig, axes = plt.subplots(3, 1, figsize=(10.5, 7.5), sharex=True)
    axes[0].plot(t, np.rad2deg(x_lqr[:, 2]), color="#f0883e", lw=2.0, label=f"Saturated LQR (ITAE={m_lqr.itae:.3f})")
    axes[0].plot(t, np.rad2deg(x_mpc[:, 2]), color="#3fb950", lw=2.2, label=f"Constrained MPC (ITAE={m_mpc.itae:.3f})")
    axes[0].axvline(2.6, color="#f85149", linestyle=":", lw=1.4, label="Impulse Disturbance (+6.5 N)")
    axes[0].axhline(0.0, color="#8b949e", lw=0.8)
    axes[0].set_ylabel("Pendulum Angle θ [deg]")
    axes[0].set_title("Nonlinear Cart-Pole Stabilization & Disturbance Rejection (|u| ≤ 12 N)", fontweight="bold")
    axes[0].grid(True, alpha=0.5)
    axes[0].legend(loc="upper right")

    axes[1].plot(t, x_lqr[:, 0], color="#f0883e", lw=1.8, label="LQR Cart Position")
    axes[1].plot(t, x_mpc[:, 0], color="#3fb950", lw=2.0, label="MPC Cart Position")
    axes[1].set_ylabel("Cart Position x [m]")
    axes[1].grid(True, alpha=0.5)
    axes[1].legend(loc="upper right")

    axes[2].plot(t, u_lqr, color="#f0883e", lw=1.8, label=f"LQR Force (E={m_lqr.control_energy:.1f} N²·s)")
    axes[2].plot(t, u_mpc, color="#3fb950", lw=2.0, label=f"MPC Force (E={m_mpc.control_energy:.1f} N²·s)")
    axes[2].axhline(u_max, color="#f85149", linestyle="--", lw=1.0, alpha=0.8, label="Actuator Limits (±12 N)")
    axes[2].axhline(-u_max, color="#f85149", linestyle="--", lw=1.0, alpha=0.8)
    axes[2].set_xlabel("Time [s]")
    axes[2].set_ylabel("Control Force u [N]")
    axes[2].grid(True, alpha=0.5)
    axes[2].legend(loc="upper right")

    fig.tight_layout()
    fig.savefig(ASSETS / "lqr_vs_mpc_control.png", dpi=150)
    plt.close(fig)

    return {
        "lqr": m_lqr.__dict__,
        "mpc": m_mpc.__dict__,
    }


def main() -> None:
    set_plot_style()
    motor_metrics = run_motor_sindy_and_pinn()
    ctrl_metrics = run_pendulum_lqr_vs_mpc()
    summary = {"motor_sciml": motor_metrics, "pendulum_control": ctrl_metrics}
    (ASSETS / "benchmark_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
