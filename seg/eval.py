#!/usr/bin/env python3
"""Evaluate trained weld edge segmentation checkpoint with sliding window + TTA."""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from seg.data import WeldSegDataset
from seg.model import ConvNeXtFPN, predict_sliding_window
from seg.optimization import compute_dice_np


def _resolve(p: str) -> Path:
    path = Path(p)
    return path if path.is_absolute() else PROJECT_ROOT / path


def main():
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=str, default=str(PROJECT_ROOT / "config.yaml"))
    pre_args, _ = pre.parse_known_args()
    with open(pre_args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    p_cfg, s_cfg = cfg["paths"], cfg["seg"]

    parser = argparse.ArgumentParser(parents=[pre])
    parser.add_argument("--ckpt", type=str, default=str(_resolve(s_cfg["ckpt_path"])))
    parser.add_argument("--datasets_root", type=str, default=str(_resolve(p_cfg.get("datasets_root", "DATASETS"))))
    parser.add_argument("--split_csv", type=str, default=str(_resolve(p_cfg.get("seg_split_csv", "DATASETS/data_clean/split.csv"))))
    parser.add_argument("--out_dir", type=str, default=str(_resolve(s_cfg.get("out_dir", "seg/outputs"))))
    parser.add_argument("--tta", action="store_true", default=s_cfg.get("tta", True))
    parser.add_argument("--no_tta", action="store_false", dest="tta")
    parser.add_argument("--threshold", type=float, default=s_cfg.get("threshold", 0.5))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    target_h = ckpt.get("target_h", 384)
    crop_w = ckpt.get("crop_w", 1024)
    backbone = ckpt.get("backbone", "convnext_small.fb_in22k_ft_in1k_384")

    model = ConvNeXtFPN(backbone_name=backbone, pretrained=False).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    val_ds = WeldSegDataset(
        datasets_root=Path(args.datasets_root),
        split_csv=Path(args.split_csv),
        split=1,
        target_h=target_h,
        crop_w=crop_w,
        is_train=False,
    )

    per_sample = []
    per_sub = defaultdict(list)
    for i in range(len(val_ds)):
        s = val_ds[i]
        prob_r = predict_sliding_window(model, s["image"].unsqueeze(0), win_w=crop_w, stride=crop_w // 2, tta=args.tta)
        prob_full = F.interpolate(
            prob_r.unsqueeze(0).unsqueeze(0),
            size=(s["orig_h"], s["orig_w"]),
            mode="bilinear",
            align_corners=False,
        )[0, 0].cpu().numpy()
        pred_bin = (prob_full >= args.threshold).astype(np.uint8)
        gt_bin = s["mask_full"].numpy()
        d = compute_dice_np(pred_bin, gt_bin)
        per_sample.append({"sample_id": s["sample_id"], "subset": s["subset"], "dice": round(d, 5)})
        per_sub[s["subset"]].append(d)

    all_dices = [x["dice"] for x in per_sample]
    per_sample.sort(key=lambda x: x["dice"])
    metrics = {
        "ckpt": args.ckpt,
        "epoch": ckpt.get("epoch"),
        "tta": args.tta,
        "threshold": args.threshold,
        "val_count": len(all_dices),
        "mean_dice": round(float(np.mean(all_dices)), 5),
        "median_dice": round(float(np.median(all_dices)), 5),
        "min_dice": round(float(np.min(all_dices)), 5),
        "per_subset_mean_dice": {k: round(float(np.mean(v)), 5) for k, v in sorted(per_sub.items())},
        "worst_10": per_sample[:10],
    }

    out_path = Path(args.out_dir) / "eval_metrics.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
