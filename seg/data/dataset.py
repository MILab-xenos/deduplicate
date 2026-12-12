"""Dataset and X-ray preprocessing for weld edge segmentation."""

import csv
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def enhance_xray(img_bgr_or_gray: np.ndarray) -> np.ndarray:
    """Convert X-ray image to 3-channel enhanced uint8:
    Ch0: percentile-stretched grayscale [1%, 99%]
    Ch1: CLAHE (clip=2.0, grid=8x8)
    Ch2: CLAHE (clip=4.0, grid=16x16)
    """
    if img_bgr_or_gray.ndim == 3:
        gray = cv2.cvtColor(img_bgr_or_gray, cv2.COLOR_BGR2GRAY)
    else:
        gray = img_bgr_or_gray

    p1, p99 = np.percentile(gray, (1.0, 99.0))
    if p99 > p1 + 1.0:
        norm = np.clip((gray.astype(np.float32) - p1) / (p99 - p1), 0.0, 1.0)
        ch0 = (norm * 255.0).astype(np.uint8)
    else:
        ch0 = gray.copy()

    clahe2 = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    clahe4 = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(16, 16))
    ch1 = clahe2.apply(ch0)
    ch2 = clahe4.apply(ch0)
    return np.stack([ch0, ch1, ch2], axis=-1)


def resize_keep_aspect_height(img: np.ndarray, target_h: int, is_mask: bool = False) -> np.ndarray:
    """Resize image/mask to target_h while preserving aspect ratio."""
    h, w = img.shape[:2]
    if h == target_h:
        return img
    new_w = max(32, int(round(w * (target_h / float(h)))))
    interp = cv2.INTER_NEAREST if is_mask else cv2.INTER_LINEAR
    return cv2.resize(img, (new_w, target_h), interpolation=interp)


def normalize_imagenet(img_u8: np.ndarray) -> torch.Tensor:
    """[H, W, 3] uint8 -> [3, H, W] float32 ImageNet-normalized tensor."""
    x = img_u8.astype(np.float32) / 255.0
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(x.transpose(2, 0, 1)).contiguous()


def _augment_pair(
    img: np.ndarray,
    mask: np.ndarray,
    crop_h: int,
    crop_w: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Random scale jitter, horizontal/vertical flip, photometric/blur aug, and crop/pad."""
    h, w = img.shape[:2]

    # 1. Random scale jitter (0.85 ~ 1.15)
    if random.random() < 0.7:
        scale = random.uniform(0.85, 1.15)
        nh = max(64, int(round(h * scale)))
        nw = max(64, int(round(w * scale)))
        img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        mask = cv2.resize(mask, (nw, nh), interpolation=cv2.INTER_NEAREST)
        h, w = nh, nw

    # 2. Pad if smaller than crop size
    pad_h = max(0, crop_h - h)
    pad_w = max(0, crop_w - w)
    if pad_h > 0 or pad_w > 0:
        img = cv2.copyMakeBorder(img, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=(0, 0, 0))
        mask = cv2.copyMakeBorder(mask, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=0)
        h, w = img.shape[:2]

    # 3. Random crop (80% foreground-biased horizontally when width > crop_w)
    y0 = random.randint(0, h - crop_h) if h > crop_h else 0
    if w > crop_w:
        if random.random() < 0.8:
            fg_cols = np.where(mask[y0 : y0 + crop_h].any(axis=0))[0]
            if len(fg_cols) > 0:
                cx = int(random.choice(fg_cols))
                x0 = min(max(0, cx - random.randint(0, crop_w - 1)), w - crop_w)
            else:
                x0 = random.randint(0, w - crop_w)
        else:
            x0 = random.randint(0, w - crop_w)
    else:
        x0 = 0

    img = img[y0 : y0 + crop_h, x0 : x0 + crop_w]
    mask = mask[y0 : y0 + crop_h, x0 : x0 + crop_w]

    # 4. Flips
    if random.random() < 0.5:
        img = np.ascontiguousarray(img[:, ::-1])
        mask = np.ascontiguousarray(mask[:, ::-1])
    if random.random() < 0.5:
        img = np.ascontiguousarray(img[::-1, :])
        mask = np.ascontiguousarray(mask[::-1, :])

    # 5. Photometric & blur/noise augmentations (robustness to blurry/overexposed X-rays)
    if random.random() < 0.5:
        alpha = random.uniform(0.82, 1.18)
        beta = random.uniform(-18.0, 18.0)
        img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

    if random.random() < 0.35:
        gamma = random.uniform(0.75, 1.35)
        lut = np.clip(((np.arange(256, dtype=np.float32) / 255.0) ** gamma) * 255.0, 0, 255).astype(np.uint8)
        img = cv2.LUT(img, lut)

    if random.random() < 0.25:
        k = random.choice([3, 5])
        img = cv2.GaussianBlur(img, (k, k), 0)

    if random.random() < 0.25:
        sigma = random.uniform(3.0, 12.0)
        noise = np.random.normal(0.0, sigma, img.shape).astype(np.float32)
        img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    return img, mask


class WeldSegDataset(Dataset):
    """RAM-cached aspect-ratio-preserving X-ray weld segmentation dataset."""

    def __init__(
        self,
        datasets_root: Path,
        split_csv: Path,
        split: int,
        target_h: int = 384,
        crop_w: int = 1024,
        is_train: bool = True,
        cache_workers: int = 16,
    ):
        self.datasets_root = Path(datasets_root)
        self.target_h = target_h
        self.crop_w = crop_w
        self.is_train = is_train

        self.records: List[Dict] = []
        with open(split_csv, "r", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                if int(row["split"]) == split:
                    self.records.append(row)

        def _load_one(row: Dict):
            img_path = self.datasets_root / row["image_path"]
            mask_path = self.datasets_root / row["mask_path"]
            img_bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            if img_bgr is None:
                raise FileNotFoundError(f"Failed to read {img_path}")
            enh = enhance_xray(img_bgr)
            enh_r = resize_keep_aspect_height(enh, target_h, is_mask=False)

            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            if mask is None:
                raise FileNotFoundError(f"Failed to read {mask_path}")
            mask_bin = (mask > 0).astype(np.uint8)
            if is_train:
                mask_r = resize_keep_aspect_height(mask_bin, target_h, is_mask=True)
                return enh_r, mask_r
            return enh_r, mask_bin

        with ThreadPoolExecutor(max_workers=cache_workers) as ex:
            self.cache = list(ex.map(_load_one, self.records))

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        img_r, mask = self.cache[idx]
        if self.is_train:
            img_c, mask_c = _augment_pair(img_r, mask, self.target_h, self.crop_w)
            return normalize_imagenet(img_c), torch.from_numpy(mask_c.astype(np.float32)).unsqueeze(0)

        rec = self.records[idx]
        return {
            "sample_id": rec["sample_id"],
            "subset": rec["subset"],
            "image": normalize_imagenet(img_r),  # [3, target_h, W_r]
            "mask_full": torch.from_numpy(mask.astype(np.uint8)),  # [H_orig, W_orig]
            "orig_h": int(rec["height"]),
            "orig_w": int(rec["width"]),
        }
