"""Hardware-available proprioceptive state packet for SILVER2 estimation and control."""

from dataclasses import dataclass
from typing import Optional
import torch
from src.scripts.estimation.imu_noise_model import ImuSample


@dataclass(frozen=True)
class ProprioceptiveState:
    """Strictly proprioceptive measurements"""
    sim_time_s: float
    q_canonical: torch.Tensor
    q_dot_canonical: torch.Tensor
    tau_canonical: torch.Tensor
    imu: ImuSample
    contact_probs: Optional[torch.Tensor] = None
    slip_probs: Optional[torch.Tensor] = None