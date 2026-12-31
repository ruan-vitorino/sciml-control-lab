"""Physics-Informed Neural Digital Twin (PINN) with differentiable RK4 rollout in PyTorch."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import torch
import torch.nn as nn


class PhysicsInformedTwin(nn.Module):
    """Hybrid grey-box digital twin: dx/dt = f_linear_nominal(x, u) + f_neural_residual(x, u).

    Combines known linear electromechanical structure with a compact MLP that captures
    unmodeled nonlinearities (e.g., Stribeck/Coulomb friction, saturation, thermal drift).
    """

    def __init__(
        self,
        state_dim: int,
        input_dim: int = 1,
        hidden_dim: int = 48,
        A_nom: np.ndarray | None = None,
        B_nom: np.ndarray | None = None,
    ) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.input_dim = input_dim

        if A_nom is None:
            A_nom = np.zeros((state_dim, state_dim), dtype=np.float32)
        if B_nom is None:
            B_nom = np.zeros((state_dim, input_dim), dtype=np.float32)

        self.register_buffer("A_nom", torch.tensor(A_nom, dtype=torch.float32))
        self.register_buffer("B_nom", torch.tensor(B_nom, dtype=torch.float32))

        self.residual_net = nn.Sequential(
            nn.Linear(state_dim + input_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, state_dim),
        )
        # Initialize residual output near zero so training starts at nominal physics
        nn.init.zeros_(self.residual_net[-1].weight)
        nn.init.zeros_(self.residual_net[-1].bias)

    def forward(self, x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        """Predict state derivative dx/dt."""
        if u.ndim == 1:
            u = u.unsqueeze(-1)
        nominal = x @ self.A_nom.T + u @ self.B_nom.T
        residual = self.residual_net(torch.cat([x, u], dim=-1))
        return nominal + residual

    def rk4_step(self, x: torch.Tensor, u: torch.Tensor, dt: float) -> torch.Tensor:
        k1 = self.forward(x, u)
        k2 = self.forward(x + 0.5 * dt * k1, u)
        k3 = self.forward(x + 0.5 * dt * k2, u)
        k4 = self.forward(x + dt * k3, u)
        return x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


@dataclass
class PINNTrainHistory:
    total_loss: list[float]
    data_loss: list[float]
    physics_loss: list[float]
    device: str


def train_pinn_twin(
    model: PhysicsInformedTwin,
    X_meas: np.ndarray,
    U_seq: np.ndarray,
    dt: float,
    epochs: int = 350,
    lr: float = 3e-3,
    physics_weight: float = 0.05,
    device: str | None = None,
) -> PINNTrainHistory:
    """Train the Physics-Informed Digital Twin using 1-step RK4 consistency + residual regularization."""
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model.to(device)
    model.train()

    X_t = torch.tensor(X_meas, dtype=torch.float32, device=device)
    U_t = torch.tensor(U_seq, dtype=torch.float32, device=device).reshape(-1, model.input_dim)

    x_curr = X_t[:-1]
    u_curr = U_t[:-1]
    x_next = X_t[1:]

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    hist_total: list[float] = []
    hist_data: list[float] = []
    hist_phys: list[float] = []

    for _ in range(epochs):
        optimizer.zero_grad()
        x_pred = model.rk4_step(x_curr, u_curr, dt)
        data_loss = torch.mean((x_pred - x_next) ** 2)

        # Physics prior: encourage parsimonious residual correction over nominal equations
        res_out = model.residual_net(torch.cat([x_curr, u_curr], dim=-1))
        phys_loss = torch.mean(res_out ** 2)

        loss = data_loss + physics_weight * phys_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        optimizer.step()
        scheduler.step()

        hist_total.append(float(loss.item()))
        hist_data.append(float(data_loss.item()))
        hist_phys.append(float(phys_loss.item()))

    model.eval()
    return PINNTrainHistory(hist_total, hist_data, hist_phys, device)
