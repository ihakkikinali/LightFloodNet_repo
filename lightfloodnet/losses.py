"""Loss functions used for LightFloodNet training."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class FocalTverskyLoss(nn.Module):
    """Weighted sum of focal loss and binary Tversky loss.

    Invalid pixels labelled as ``ignore_index`` are excluded from both terms.
    """

    def __init__(
        self,
        focal_weight: float = 0.5,
        tversky_weight: float = 0.5,
        focal_gamma: float = 2.0,
        tversky_alpha: float = 0.3,
        tversky_beta: float = 0.7,
        ignore_index: int = -1,
        eps: float = 1e-7,
    ) -> None:
        super().__init__()
        self.focal_weight = focal_weight
        self.tversky_weight = tversky_weight
        self.focal_gamma = focal_gamma
        self.tversky_alpha = tversky_alpha
        self.tversky_beta = tversky_beta
        self.ignore_index = ignore_index
        self.eps = eps

    def forward(self, logits: Tensor, target: Tensor) -> Tensor:
        valid = target != self.ignore_index
        safe_target = torch.where(valid, target, torch.zeros_like(target)).long()

        ce = F.cross_entropy(logits, safe_target, reduction="none")
        pt = torch.exp(-ce)
        focal = ((1.0 - pt) ** self.focal_gamma) * ce
        focal = focal[valid].mean()

        probs = torch.softmax(logits, dim=1)[:, 1]
        target_f = (safe_target == 1).float()
        valid_f = valid.float()
        probs = probs * valid_f
        target_f = target_f * valid_f

        tp = (probs * target_f).sum()
        fp = (probs * (1.0 - target_f) * valid_f).sum()
        fn = ((1.0 - probs) * target_f).sum()
        tversky_index = (tp + self.eps) / (
            tp + self.tversky_alpha * fp + self.tversky_beta * fn + self.eps
        )
        tversky = 1.0 - tversky_index

        return self.focal_weight * focal + self.tversky_weight * tversky
