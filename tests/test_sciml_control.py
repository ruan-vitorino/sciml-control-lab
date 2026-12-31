"""Unit tests for sciml-control-lab."""

from __future__ import annotations

from pathlib import Path
import sys
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sciml_control import (
    InvertedPendulumCart,
    LQRController,
    NonlinearDCMotor,
    PhysicsInformedTwin,
    RecedingHorizonMPC,
    SINDyIdentifier,
    simulate_rk4,
    train_pinn_twin,
)


def test_sindy_recovers_dc_motor_dynamics() -> None:
    motor = NonlinearDCMotor()
    dt = 0.005
    t = np.arange(1200) * dt
    u = 6.0 * np.sin(1.5 * t) + 3.0 * np.cos(3.7 * t)
    _, _, x_meas = simulate_rk4(motor.dynamics, np.array([0.0, 0.0]), u, dt, noise_std=0.005, seed=1)

    sindy = SINDyIdentifier(threshold=0.8, alpha=1e-3, include_trig=False, include_tanh=True, tanh_scale=4.0)
    res = sindy.fit(x_meas, u, dt, state_names=["omega", "i"])
    assert res.r2_score > 0.97
    assert len(res.equations) == 2


def test_pinn_reduces_rollout_loss() -> None:
    motor = NonlinearDCMotor()
    dt = 0.005
    t = np.arange(400) * dt
    u = 5.0 * np.sin(2.0 * t)
    _, _, x_meas = simulate_rk4(motor.dynamics, np.array([0.0, 0.0]), u, dt, noise_std=0.005, seed=2)

    A_nom = np.array([[-motor.b / motor.J, motor.Kt / motor.J], [-motor.Ke / motor.L, -motor.R / motor.L]])
    B_nom = np.array([[0.0], [1.0 / motor.L]])
    torch.manual_seed(0)
    pinn = PhysicsInformedTwin(state_dim=2, input_dim=1, hidden_dim=24, A_nom=A_nom, B_nom=B_nom)
    hist = train_pinn_twin(pinn, x_meas, u, dt, epochs=60, lr=5e-3, device="cpu")
    assert hist.total_loss[-1] < hist.total_loss[0]


def test_lqr_and_mpc_stabilize_inverted_pendulum() -> None:
    plant = InvertedPendulumCart()
    A, B = plant.linearize_upright()
    Q = np.diag([2.0, 0.5, 30.0, 3.0])
    R = np.array([[0.15]])
    dt = 0.02

    for ctrl in [
        LQRController(A, B, Q, R, u_max=15.0),
        RecedingHorizonMPC(A, B, Q, 0.15, dt=dt, horizon=18, u_max=15.0),
    ]:
        x = np.array([0.0, 0.0, np.deg2rad(12.0), 0.0])
        for _ in range(180):
            u = ctrl.act(x)
            assert abs(u) <= 15.0 + 1e-6
            k1 = plant.dynamics(x, u)
            k2 = plant.dynamics(x + 0.5 * dt * k1, u)
            k3 = plant.dynamics(x + 0.5 * dt * k2, u)
            k4 = plant.dynamics(x + dt * k3, u)
            x = x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        assert abs(np.rad2deg(x[2])) < 1.5
