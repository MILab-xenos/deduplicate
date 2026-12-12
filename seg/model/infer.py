"""Reusable sliding-window + TTA inference utilities for wide X-ray weld images."""

import math
from typing import Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from seg.data.dataset import enhance_xray, normalize_imagenet, resize_keep_aspect_height


def _horizontal_blend_weights(win_w: int, device: torch.device) -> torch.Tensor:
    """1D triangular/cosine blending weights along width to avoid seam artifacts."""
    x = torch.linspace(0.0, math.pi, win_w, device=device)
    w = torch.sin(x).clamp(min=0.05)
    return w.view(1, 1, 1, win_w)


@torch.no_grad()
def predict_sliding_window(
    model: nn.Module,
    img_tensor: torch.Tensor,
    win_w: int = 1024,
    stride: int = 512,
    tta: bool = False,
    amp_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Run horizontal sliding-window inference on [1, 3, H, W] tensor -> [H, W] prob map."""
    device = next(model.parameters()).device
    _, _, h, w = img_tensor.shape

    def _run_once(x: torch.Tensor) -> torch.Tensor:
        # Pad width to at least win_w (and multiple of 32)
        pad_w = max(0, win_w - w)
        if pad_w > 0:
            x_pad = F.pad(x, (0, pad_w, 0, 0), mode="constant", value=0.0)
        else:
            x_pad = x
        wp = x_pad.shape[-1]

        if wp <= win_w:
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda"):
                logits = model(x_pad.to(device, non_blocking=True))
                if isinstance(logits, tuple):
                    logits = logits[0]
            probs = torch.sigmoid(logits.float())[0, 0, :h, :w]
            return probs

        # Build sliding-window x0 positions covering [0, wp]
        xs = list(range(0, wp - win_w + 1, stride))
        if xs[-1] != wp - win_w:
            xs.append(wp - win_w)

        # Batch all windows for fast GPU inference
        windows = torch.cat([x_pad[:, :, :, x0 : x0 + win_w] for x0 in xs], dim=0)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda"):
            logits = model(windows.to(device, non_blocking=True))
            if isinstance(logits, tuple):
                logits = logits[0]
        win_probs = torch.sigmoid(logits.float())  # [N, 1, H, win_w]

        weight_1d = _horizontal_blend_weights(win_w, device)
        acc = torch.zeros((1, 1, h, wp), device=device, dtype=torch.float32)
        wsum = torch.zeros((1, 1, 1, wp), device=device, dtype=torch.float32)
        for i, x0 in enumerate(xs):
            acc[:, :, :, x0 : x0 + win_w] += win_probs[i : i + 1] * weight_1d
            wsum[:, :, :, x0 : x0 + win_w] += weight_1d

        return (acc / wsum.clamp(min=1e-6))[0, 0, :h, :w]

    prob = _run_once(img_tensor)
    if tta:
        p_hf = _run_once(torch.flip(img_tensor, dims=[-1]))
        p_vf = _run_once(torch.flip(img_tensor, dims=[-2]))
        prob = (prob + torch.flip(p_hf, dims=[-1]) + torch.flip(p_vf, dims=[-2])) / 3.0
    return prob


@torch.no_grad()
def predict_full_mask(
    model: nn.Module,
    img_bgr: np.ndarray,
    target_h: int = 384,
    win_w: int = 1024,
    stride: int = 512,
    tta: bool = True,
    threshold: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """End-to-end helper: raw BGR image -> (binary_mask uint8 [H, W], prob float32 [H, W])."""
    orig_h, orig_w = img_bgr.shape[:2]
    enh = enhance_xray(img_bgr)
    enh_r = resize_keep_aspect_height(enh, target_h=target_h, is_mask=False)
    x = normalize_imagenet(enh_r).unsqueeze(0)
    prob_r = predict_sliding_window(model, x, win_w=win_w, stride=stride, tta=tta)
    prob_full = F.interpolate(
        prob_r.unsqueeze(0).unsqueeze(0),
        size=(orig_h, orig_w),
        mode="bilinear",
        align_corners=False,
    )[0, 0].cpu().numpy()
    mask_bin = (prob_full >= threshold).astype(np.uint8)
    return mask_bin, prob_full
