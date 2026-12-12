"""Loss functions and metrics for binary weld edge segmentation."""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class BCEDiceLoss(nn.Module):
    """Combined BCEWithLogitsLoss + per-sample SoftDiceLoss with optional aux weight."""

    def __init__(self, bce_weight: float = 0.5, dice_weight: float = 0.5, aux_weight: float = 0.2, smooth: float = 1.0):
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.aux_weight = aux_weight
        self.smooth = smooth

    def _single_loss(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, target)
        probs = torch.sigmoid(logits)
        dims = (1, 2, 3)
        inter = (probs * target).sum(dim=dims)
        denom = probs.sum(dim=dims) + target.sum(dim=dims)
        dice_loss = 1.0 - ((2.0 * inter + self.smooth) / (denom + self.smooth)).mean()
        return self.bce_weight * bce + self.dice_weight * dice_loss

    def forward(self, pred, target: torch.Tensor) -> torch.Tensor:
        if isinstance(pred, tuple):
            main_logits, aux_logits = pred
            return self._single_loss(main_logits, target) + self.aux_weight * self._single_loss(aux_logits, target)
        return self._single_loss(pred, target)


def compute_dice_np(pred_bin: np.ndarray, gt_bin: np.ndarray, eps: float = 1e-6) -> float:
    inter = float(np.logical_and(pred_bin > 0, gt_bin > 0).sum())
    denom = float((pred_bin > 0).sum() + (gt_bin > 0).sum())
    return (2.0 * inter + eps) / (denom + eps)
