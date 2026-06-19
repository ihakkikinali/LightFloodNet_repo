"""Segmentation metrics with invalid-pixel masking."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import torch
from torch import Tensor


@dataclass
class BinaryMetrics:
    iou: float
    f1: float
    precision: float
    recall: float
    tp: int
    fp: int
    fn: int
    tn: int

    def as_dict(self) -> Dict[str, float | int]:
        return self.__dict__.copy()


def compute_binary_metrics(pred: Tensor, target: Tensor, invalid_label: int = -1, eps: float = 1e-7) -> BinaryMetrics:
    """Compute IoU, F1, precision, and recall for flood class = 1."""

    pred = pred.detach().cpu().long()
    target = target.detach().cpu().long()
    valid = target != invalid_label
    pred = pred[valid]
    target = target[valid]

    tp = int(((pred == 1) & (target == 1)).sum().item())
    fp = int(((pred == 1) & (target == 0)).sum().item())
    fn = int(((pred == 0) & (target == 1)).sum().item())
    tn = int(((pred == 0) & (target == 0)).sum().item())

    iou = tp / (tp + fp + fn + eps)
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    f1 = 2.0 * precision * recall / (precision + recall + eps)
    return BinaryMetrics(iou=iou, f1=f1, precision=precision, recall=recall, tp=tp, fp=fp, fn=fn, tn=tn)
