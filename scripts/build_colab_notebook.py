"""Generate the self-contained Google Colab GPU notebook for sciml-control-lab."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NB_PATH = ROOT / "notebooks" / "SciML_Control_Lab_Colab.ipynb"
NB_PATH.parent.mkdir(parents=True, exist_ok=True)


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def code(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": text.splitlines(keepends=True),
    }


cells = [
    md(
        "# SciML Control Lab — SINDy + Physics-Informed Digital Twin + Constrained MPC\n\n"
        "[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]"
        "(https://colab.research.google.com/github/ruan-vitorino/sciml-control-lab/blob/main/notebooks/SciML_Control_Lab_Colab.ipynb)\n\n"
        "**Author:** Ruan Vitorino Souza — Control & Automation Engineering (IFMS)\n\n"
        "This notebook demonstrates an end-to-end **Scientific Machine Learning (SciML)** workflow for real-world electromechanical control:\n"
        "1. **Nonlinear Plant Telemetry**: Simulates a coupled DC motor with Coulomb + Stribeck friction under sensor noise.\n"
        "2. **Symbolic System Identification (SINDy)**: Discovers the governing ODEs directly from noisy measurements via Savitzky-Golay differentiation + STLSQ.\n"
        "3. **Physics-Informed Neural Twin (PyTorch GPU)**: Learns unmodeled nonlinear residuals on top of nominal physical laws using a differentiable RK4 integrator.\n"
        "4. **Optimal Control Benchmark (LQR vs. Constrained MPC)**: Stabilizes a nonlinear inverted pendulum under actuator limits and an external impulse disturbance."
    ),
    code(
        "# 1. Clone the repository & verify GPU availability in Google Colab\n"
        "import os, sys, torch\n\n"
        "if not os.path.exists('sciml-control-lab'):\n"
        "    !git clone -q https://github.com/ruan-vitorino/sciml-control-lab.git\n"
        "sys.path.insert(0, os.path.abspath('sciml-control-lab/src'))\n\n"
        "device = 'cuda' if torch.cuda.is_available() else 'cpu'\n"
        "print(f'PyTorch {torch.__version__} | Active compute device: {device}')\n"
        "if device == 'cuda':\n"
        "    print('GPU:', torch.cuda.get_device_name(0))"
    ),
    md("## 2. Generate Noisy Electromechanical Telemetry & Discover Governing ODEs with SINDy"),
    code(
        "import numpy as np\n"
        "import matplotlib.pyplot as plt\n"
        "from sciml_control import NonlinearDCMotor, SINDyIdentifier, simulate_rk4\n\n"
        "motor = NonlinearDCMotor()\n"
        "dt = 0.005\n"
        "t_grid = np.arange(1600) * dt\n"
        "u_train = 6.0 * np.sin(1.4 * t_grid) + 3.5 * np.sin(4.3 * t_grid + 0.5) + 2.5 * np.cos(0.7 * t_grid)\n\n"
        "t, x_true, x_meas = simulate_rk4(motor.dynamics, np.array([0.0, 0.0]), u_train, dt, noise_std=0.015, seed=7)\n\n"
        "sindy = SINDyIdentifier(threshold=0.8, alpha=1e-3, include_trig=False, include_tanh=True, tanh_scale=4.0)\n"
        "res = sindy.fit(x_meas, u_train, dt, state_names=['omega', 'i'])\n"
        "print(res.summary())"
    ),
    md("## 3. Train Physics-Informed Neural Digital Twin (GPU-Accelerated Differentiable RK4)"),
    code(
        "from sciml_control import PhysicsInformedTwin, train_pinn_twin\n\n"
        "A_nom = np.array([[-motor.b / motor.J, motor.Kt / motor.J], [-motor.Ke / motor.L, -motor.R / motor.L]])\n"
        "B_nom = np.array([[0.0], [1.0 / motor.L]])\n\n"
        "torch.manual_seed(42)\n"
        "pinn = PhysicsInformedTwin(state_dim=2, input_dim=1, hidden_dim=64, A_nom=A_nom, B_nom=B_nom)\n"
        "hist = train_pinn_twin(pinn, x_meas, u_train, dt, epochs=500, lr=4e-3, physics_weight=1e-3, device=device)\n"
        "print(f'Trained on {hist.device} | Final loss: {hist.total_loss[-1]:.6f}')\n\n"
        "# Validate on unseen square-plus-sine excitation\n"
        "u_val = 5.0 * np.sin(2.1 * t_grid) + 4.0 * np.sign(np.sin(0.9 * t_grid))\n"
        "_, x_val_true, _ = simulate_rk4(motor.dynamics, np.array([0.0, 0.0]), u_val, dt)\n"
        "_, x_sindy_roll, _ = simulate_rk4(sindy.predict_derivative, np.array([0.0, 0.0]), u_val, dt)\n\n"
        "x_pinn_roll = np.zeros_like(x_val_true)\n"
        "pinn_cpu = pinn.to('cpu').eval()\n"
        "with torch.no_grad():\n"
        "    st = torch.tensor(x_val_true[0:1], dtype=torch.float32)\n"
        "    for k in range(len(t_grid) - 1):\n"
        "        st = pinn_cpu.rk4_step(st, torch.tensor([[u_val[k]]], dtype=torch.float32), dt)\n"
        "        x_pinn_roll[k + 1] = st.numpy()[0]\n\n"
        "plt.figure(figsize=(10, 4))\n"
        "plt.plot(t, x_val_true[:, 0], label='True Nonlinear Plant', lw=2)\n"
        "plt.plot(t, x_sindy_roll[:, 0], '--', label='SINDy Symbolic Rollout', lw=1.8)\n"
        "plt.plot(t, x_pinn_roll[:, 0], ':', label='PINN Digital Twin', lw=2.2)\n"
        "plt.title('Open-Loop Validation on Unseen Excitation')\n"
        "plt.xlabel('Time [s]'); plt.ylabel('omega [rad/s]'); plt.grid(True, alpha=0.3); plt.legend(); plt.show()"
    ),
    md("## 4. Constrained Receding-Horizon MPC vs. LQR on Nonlinear Cart-Pole"),
    code(
        "from sciml_control import InvertedPendulumCart, LQRController, RecedingHorizonMPC, compute_control_metrics\n\n"
        "plant = InvertedPendulumCart()\n"
        "A, B = plant.linearize_upright()\n"
        "Q = np.diag([2.0, 0.5, 35.0, 3.0])\n"
        "R = np.array([[0.15]])\n"
        "u_max, dt_c, N_steps = 12.0, 0.02, 300\n"
        "t_c = np.arange(N_steps) * dt_c\n\n"
        "lqr = LQRController(A, B, Q, R, u_max=u_max)\n"
        "mpc = RecedingHorizonMPC(A, B, Q, float(R[0, 0]), dt=dt_c, horizon=22, u_max=u_max, terminal_weight=8.0)\n\n"
        "def run_sim(ctrl):\n"
        "    x = np.zeros((N_steps, 4)); u = np.zeros(N_steps)\n"
        "    x[0] = [0.0, 0.0, np.deg2rad(16.0), 0.0]\n"
        "    for k in range(N_steps - 1):\n"
        "        u[k] = ctrl.act(x[k])\n"
        "        dist = 6.5 if 130 <= k < 136 else 0.0\n"
        "        f = lambda st, act: plant.dynamics(st, act, disturbance=dist)\n"
        "        k1 = f(x[k], u[k]); k2 = f(x[k] + 0.5*dt_c*k1, u[k])\n"
        "        k3 = f(x[k] + 0.5*dt_c*k2, u[k]); k4 = f(x[k] + dt_c*k3, u[k])\n"
        "        x[k+1] = x[k] + (dt_c/6.0)*(k1 + 2*k2 + 2*k3 + k4)\n"
        "    return x, u\n\n"
        "x_lqr, u_lqr = run_sim(lqr)\n"
        "x_mpc, u_mpc = run_sim(mpc)\n"
        "print('LQR:', compute_control_metrics(t_c, x_lqr[:, 2], u_lqr))\n"
        "print('MPC:', compute_control_metrics(t_c, x_mpc[:, 2], u_mpc))\n\n"
        "plt.figure(figsize=(10, 4))\n"
        "plt.plot(t_c, np.rad2deg(x_lqr[:, 2]), label='Saturated LQR')\n"
        "plt.plot(t_c, np.rad2deg(x_mpc[:, 2]), label='Constrained MPC')\n"
        "plt.axvline(2.6, color='r', linestyle=':', label='Impulse Disturbance')\n"
        "plt.xlabel('Time [s]'); plt.ylabel('Angle [deg]'); plt.grid(True, alpha=0.3); plt.legend(); plt.show()"
    ),
]

notebook = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "colab": {"provenance": [], "gpuType": "T4"},
        "accelerator": "GPU",
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
    },
    "cells": cells,
}

NB_PATH.write_text(json.dumps(notebook, indent=2), encoding="utf-8")
print(f"Wrote {NB_PATH}")
