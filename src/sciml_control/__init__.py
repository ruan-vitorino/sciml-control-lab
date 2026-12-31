"""SciML Control Lab: Symbolic System ID (SINDy), Physics-Informed Twins & Optimal Control."""

from .plants import InvertedPendulumCart, NonlinearDCMotor, simulate_rk4
from .sindy import SINDyIdentifier, SINDyResult
from .pinn import PhysicsInformedTwin, train_pinn_twin
from .controllers import LQRController, RecedingHorizonMPC, compute_control_metrics

__all__ = [
    "InvertedPendulumCart",
    "NonlinearDCMotor",
    "simulate_rk4",
    "SINDyIdentifier",
    "SINDyResult",
    "PhysicsInformedTwin",
    "train_pinn_twin",
    "LQRController",
    "RecedingHorizonMPC",
    "compute_control_metrics",
]
