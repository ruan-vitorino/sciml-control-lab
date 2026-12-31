# SciML Control Lab

**Symbolic System Identification (SINDy), Physics-Informed Neural Digital Twins (PyTorch), and Constrained Receding-Horizon MPC for Nonlinear Electromechanical Systems.**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ruan-vitorino/sciml-control-lab/blob/main/notebooks/SciML_Control_Lab_Colab.ipynb)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## Why This Project Exists

Standard black-box machine learning ignores conservation laws and fails catastrophically under out-of-distribution excitation or actuator saturation. **SciML Control Lab** bridges classical **Control Theory** and **Scientific Machine Learning (SciML)** in a clean, testable Python codebase with GPU-ready Google Colab execution:

1. **Symbolic System Identification (`SINDyIdentifier`)**: Recovers parsimonious governing ODEs ($\dot{x} = \Theta(x, u)\Xi$) directly from noisy sensor measurements using Savitzky-Golay differentiation and Sequential Thresholded Least Squares (STLSQ).
2. **Physics-Informed Neural Digital Twin (`PhysicsInformedTwin`)**: Hybrid grey-box PyTorch model ($\dot{x} = f_{\text{nominal}}(x, u) + f_\theta(x, u)$) trained through a differentiable 4th-order Runge-Kutta (RK4) integrator with a physics-consistency prior.
3. **Optimal Control Synthesis (`LQRController` & `RecedingHorizonMPC`)**: Continuous-time CARE LQR and box-constrained Receding-Horizon MPC with exact ZOH discretization and infinite-horizon DARE terminal cost ($P_\infty$) guaranteeing closed-loop stability.

---

## Verified Benchmark Results

### 1. Nonlinear DC Motor (Coulomb + Stribeck Friction) — SINDy vs. PINN

Trained on noisy multi-sine telemetry ($\sigma = 0.015$) and validated in **open-loop rollout** on an unseen square-plus-sine voltage profile:

- **SINDy Derivative $R^2$:** `0.99228`
- **Discovered Equations:**
  ```text
  d(omega)/dt = -2.416*omega +43.219*i -9.972*tanh(4*omega)
  d(i)/dt     = -10.527*omega -30.000*i +16.264*u
  ```
- **Unseen Rollout $\omega$ RMSE:** `0.0951 rad/s` (SINDy) | `0.4678 rad/s` (PINN residual twin)

![SINDy vs PINN Validation](assets/sindy_pinn_validation.png)

![PINN Convergence](assets/pinn_training_curve.png)

### 2. Nonlinear Cart-Pole Stabilization — Saturated LQR vs. Constrained MPC

Initial tilt $\theta_0 = 16^\circ$, actuator force limit $|u| \le 12\,\text{N}$, and an external impulse kick ($+6.5\,\text{N}$) at $t = 2.6\,\text{s}$:

| Controller | ITAE | IAE | Control Energy ($\text{N}^2\cdot\text{s}$) | Settling Time ($1^\circ$ band) |
| :--- | :---: | :---: | :---: | :---: |
| **Saturated LQR** | 0.289 | 0.204 | 19.84 | 4.14 s |
| **Constrained MPC (DARE terminal)** | 0.314 | 0.213 | **19.15** | 4.20 s |

![LQR vs MPC Control](assets/lqr_vs_mpc_control.png)

---

## Quickstart

```bash
git clone https://github.com/ruan-vitorino/sciml-control-lab.git
cd sciml-control-lab
pip install -r requirements.txt

# Run full benchmark & regenerate figures
python scripts/run_benchmark.py

# Run unit tests
pytest -v
```

Or run directly on a free **T4 GPU** via the Google Colab badge at the top of this page.

---

## Repository Structure

```text
sciml-control-lab/
├── src/sciml_control/
│   ├── plants.py        # Nonlinear DC motor (Stribeck) & Cart-Pole + RK4
│   ├── sindy.py         # Savitzky-Golay + STLSQ symbolic discovery
│   ├── pinn.py          # PyTorch grey-box Physics-Informed Digital Twin
│   └── controllers.py   # Continuous LQR (CARE) & Constrained MPC (DARE)
├── notebooks/
│   └── SciML_Control_Lab_Colab.ipynb
├── scripts/
│   └── run_benchmark.py
├── tests/
│   └── test_sciml_control.py
└── assets/
```

## Author

**Ruan Vitorino Souza** — Control & Automation Engineering @ IFMS (Brazil).
