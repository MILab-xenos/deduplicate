"""Dataset loader and ground-truth pair parser for DATASETS/data_duplicate."""

import os
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple

import cv2
import numpy as np


def load_gray_clahe(img_bgr: np.ndarray, max_w: int = 1600) -> Tuple[np.ndarray, float]:
    """Resize preserving aspect ratio (width <= max_w) and apply percentile + CLAHE."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr
    h, w = gray.shape[:2]
    scale = min(1.0, float(max_w) / float(max(w, h)))
    if scale < 1.0:
        nw, nh = max(32, int(round(w * scale))), max(32, int(round(h * scale)))
        gray = cv2.resize(gray, (nw, nh), interpolation=cv2.INTER_AREA)

    p1, p99 = np.percentile(gray, (1.0, 99.0))
    if p99 > p1 + 1.0:
        gray = np.clip((gray.astype(np.float32) - p1) / (p99 - p1) * 255.0, 0, 255).astype(np.uint8)

    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    return clahe.apply(gray), scale


def build_gt_pairs(records: List[Dict]) -> Set[Tuple[int, int]]:
    """Build set of ground-truth duplicate index pairs (i < j) sharing the same group_id."""
    by_group = defaultdict(list)
    for idx, r in enumerate(records):
        if r["group_id"] is not None:
            by_group[r["group_id"]].append(idx)
    pairs: Set[Tuple[int, int]] = set()
    for idxs in by_group.values():
        idxs = sorted(idxs)
        for a in range(len(idxs)):
            for b in range(a + 1, len(idxs)):
                pairs.add((idxs[a], idxs[b]))
    return pairs


class DuplicateDataset:
    """Loader for DATASETS/data_duplicate images and ground-truth groups."""

    def __init__(self, data_dir: Path):
        self.data_dir = Path(data_dir)
        self.records: List[Dict] = []
        for fn in sorted(os.listdir(self.data_dir)):
            if not fn.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            p = self.data_dir / fn
            m = re.match(r"^(\d+)-(\d+)\.", fn)
            gid = int(m.group(1)) if m else None
            self.records.append({
                "idx": len(self.records),
                "filename": fn,
                "path": str(p),
                "group_id": gid,
            })
        self.gt_pairs = build_gt_pairs(self.records)

    def __len__(self) -> int:
        return len(self.records)
