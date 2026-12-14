#!/usr/bin/env python3
"""
Build the fixed background reference gallery (`dedup/outputs/baseline.pt`)
from the 1,089 clean weld images in `DATASETS/data_clean/`.

Each image stores its single `orig` weld-strip embedding (`g [512]` + `s [48, 256]`, float16).
During online 1-by-1 deduplication, comparing a query's 4 orientations against
each baseline image's `orig` view gives exact 4-symmetry similarity for CSLS.
"""

import argparse
import csv
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dedup.model import WeldEmbedder
from seg.data import enhance_xray, normalize_imagenet


def _resolve(p: str) -> Path:
    path = Path(p)
    return path if path.is_absolute() else PROJECT_ROOT / path


@torch.no_grad()
def main():
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=str, default=str(PROJECT_ROOT / "config.yaml"))
    pre_args, _ = pre.parse_known_args()
    with open(pre_args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    p_cfg, d_cfg = cfg["paths"], cfg["dedup"]

    parser = argparse.ArgumentParser(parents=[pre])
    parser.add_argument("--datasets_root", type=str, default=str(_resolve(p_cfg.get("datasets_root", "DATASETS"))))
    parser.add_argument("--split_csv", type=str, default=str(_resolve(p_cfg.get("seg_split_csv", "DATASETS/data_clean/split.csv"))))
    parser.add_argument("--embedder_ckpt", type=str, default=str(_resolve(d_cfg["embedder_ckpt"])))
    parser.add_argument("--out_path", type=str, default=str(_resolve(d_cfg["baseline_pt"])))
    parser.add_argument("--batch_size", type=int, default=32)
    args = parser.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    datasets_root = Path(args.datasets_root)
    out_path = Path(args.out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    ckpt = torch.load(args.embedder_ckpt, map_location="cpu", weights_only=False)
    out_h = ckpt.get("out_h", 160)
    out_w = ckpt.get("out_w", 1024)
    seq_len = ckpt.get("seq_len", 48)

    model = WeldEmbedder(
        backbone_name=ckpt["backbone"],
        pretrained=False,
        seq_len=seq_len,
    ).to(device).eval()
    model.load_state_dict(ckpt["model_state_dict"])

    with open(args.split_csv, "r", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    sample_ids = []
    g_list, s_list = [], []
    batch_tensors = []

    def _flush():
        if not batch_tensors:
            return
        x = torch.stack(batch_tensors, dim=0).to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            g, s = model(x)
        g_list.append(g.cpu().to(torch.float16))
        s_list.append(s.cpu().to(torch.float16))
        batch_tensors.clear()

    for r in rows:
        img_bgr = cv2.imread(str(datasets_root / r["image_path"]), cv2.IMREAD_COLOR)
        mask = cv2.imread(str(datasets_root / r["mask_path"]), cv2.IMREAD_GRAYSCALE)
        h, _ = img_bgr.shape[:2]
        ys = np.where(mask > 0)[0]
        if len(ys) > 100:
            y1 = max(0, int(np.percentile(ys, 2)) - 15)
            y2 = min(h, int(np.percentile(ys, 98)) + 15)
            if y2 - y1 < 40:
                y1, y2 = 0, h
        else:
            y1, y2 = 0, h

        strip = cv2.resize(img_bgr[y1:y2, :], (out_w, out_h), interpolation=cv2.INTER_AREA)
        batch_tensors.append(normalize_imagenet(enhance_xray(strip)))
        sample_ids.append(r["sample_id"])
        if len(batch_tensors) >= args.batch_size:
            _flush()
    _flush()

    g_all = torch.cat(g_list, dim=0)  # [N, 512] float16
    s_all = torch.cat(s_list, dim=0)  # [N, 48, 256] float16

    torch.save(
        {
            "num_samples": len(sample_ids),
            "sample_ids": sample_ids,
            "out_h": out_h,
            "out_w": out_w,
            "seq_len": seq_len,
            "g_base": g_all,
            "s_base": s_all,
        },
        out_path,
    )
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(
        f"[build_baseline] Saved {out_path} ({size_mb:.2f} MB) | "
        f"N={len(sample_ids)}, g={tuple(g_all.shape)}, s={tuple(s_all.shape)} in {time.time() - t0:.1f}s"
    )


if __name__ == "__main__":
    main()
