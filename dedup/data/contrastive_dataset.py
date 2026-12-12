"""Self-supervised contrastive dataset on DATASETS/data_clean for weld fingerprint learning."""

import csv
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from seg.data.dataset import enhance_xray, normalize_imagenet


def _random_photometric(img: np.ndarray) -> np.ndarray:
    """Simulate X-ray exposure, contrast, gamma, blur, and noise differences."""
    if random.random() < 0.8:
        alpha = random.uniform(0.70, 1.35)
        beta = random.uniform(-28.0, 28.0)
        img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
    if random.random() < 0.6:
        gamma = random.uniform(0.65, 1.50)
        lut = np.clip(((np.arange(256, dtype=np.float32) / 255.0) ** gamma) * 255.0, 0, 255).astype(np.uint8)
        img = cv2.LUT(img, lut)
    if random.random() < 0.4:
        k = random.choice([3, 5])
        img = cv2.GaussianBlur(img, (k, k), 0)
    if random.random() < 0.4:
        sigma = random.uniform(2.0, 14.0)
        noise = np.random.normal(0.0, sigma, img.shape).astype(np.float32)
        img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return img


def _crop_view(
    img_bgr: np.ndarray,
    y1: int,
    y2: int,
    out_h: int,
    out_w: int,
    x_start_frac: float,
    x_len_frac: float,
) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    wh = max(40, y2 - y1)
    # Random vertical crop jitter mimicking loose vs tight film crops in data_duplicate
    vy1 = max(0, int(y1 + random.uniform(-0.35, 0.15) * wh))
    vy2 = min(h, int(y2 + random.uniform(-0.15, 0.35) * wh))
    if vy2 - vy1 < 32:
        vy1, vy2 = max(0, y1), min(h, y2)

    vx1 = max(0, min(w - 32, int(round(x_start_frac * w))))
    vx2 = max(vx1 + 32, min(w, int(round((x_start_frac + x_len_frac) * w))))
    crop = img_bgr[vy1:vy2, vx1:vx2]
    crop = cv2.resize(crop, (out_w, out_h), interpolation=cv2.INTER_AREA)
    enh = enhance_xray(crop)
    return _random_photometric(enh)


class WeldContrastiveDataset(Dataset):
    """Generates shifted/re-cropped/exposure-jittered positive weld pairs from DATASETS/data_clean."""

    def __init__(
        self,
        datasets_root: Path,
        split_csv: Path,
        out_h: int = 128,
        out_w: int = 768,
        cache_workers: int = 16,
    ):
        self.datasets_root = Path(datasets_root)
        self.out_h = out_h
        self.out_w = out_w

        records = []
        with open(split_csv, "r", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                records.append(row)

        def _load_one(row):
            img_bgr = cv2.imread(str(self.datasets_root / row["image_path"]), cv2.IMREAD_COLOR)
            mask = cv2.imread(str(self.datasets_root / row["mask_path"]), cv2.IMREAD_GRAYSCALE)
            h, w = img_bgr.shape[:2]
            # Downscale huge images to max width 2048 for fast RAM caching
            sc = min(1.0, 2048.0 / float(w))
            if sc < 1.0:
                nw, nh = int(round(w * sc)), int(round(h * sc))
                img_bgr = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_AREA)
                mask = cv2.resize(mask, (nw, nh), interpolation=cv2.INTER_NEAREST)
                h, w = nh, nw
            ys = np.where(mask > 0)[0]
            if len(ys) > 20:
                y1 = int(np.percentile(ys, 2))
                y2 = int(np.percentile(ys, 98))
            else:
                y1, y2 = 0, h
            return img_bgr, y1, y2

        with ThreadPoolExecutor(max_workers=cache_workers) as ex:
            self.cache = list(ex.map(_load_one, records))

    def __len__(self) -> int:
        return len(self.cache)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img_bgr, y1, y2 = self.cache[idx]

        # Random shared orientation so encoder stays orientation-discriminative
        if random.random() < 0.5:
            img_bgr = np.ascontiguousarray(img_bgr[:, ::-1])
        if random.random() < 0.5:
            h = img_bgr.shape[0]
            img_bgr = np.ascontiguousarray(img_bgr[::-1, :])
            y1, y2 = h - y2, h - y1

        # Generate two overlapping horizontal windows (overlap >= 35%)
        len1 = random.uniform(0.60, 1.0)
        len2 = random.uniform(0.60, 1.0)
        s1 = random.uniform(0.0, 1.0 - len1)
        shift = random.uniform(-0.30, 0.30)
        s2 = min(max(0.0, s1 + shift), 1.0 - len2)

        v1 = _crop_view(img_bgr, y1, y2, self.out_h, self.out_w, s1, len1)
        v2 = _crop_view(img_bgr, y1, y2, self.out_h, self.out_w, s2, len2)
        spans = torch.tensor([s1, s1 + len1, s2, s2 + len2], dtype=torch.float32)
        return normalize_imagenet(v1), normalize_imagenet(v2), spans
