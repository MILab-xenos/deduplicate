#!/usr/bin/env python3
"""Train ConvNeXt-Small FPN for X-ray weld edge segmentation (target Dice >= 95%)."""

import argparse
import json
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from seg.data import WeldSegDataset
from seg.model import ConvNeXtFPN, predict_sliding_window
from seg.optimization import (
    BCEDiceLoss,
    ModelEMA,
    build_cosine_scheduler,
    build_optimizer,
    compute_dice_np,
)


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate_val(model, val_ds, win_w: int = 1024, stride: int = 512, tta: bool = False):
    model.eval()
    dices = []
    per_sub = defaultdict(list)
    for i in range(len(val_ds)):
        sample = val_ds[i]
        x = sample["image"].unsqueeze(0)
        prob_r = predict_sliding_window(model, x, win_w=win_w, stride=stride, tta=tta)
        prob_full = F.interpolate(
            prob_r.unsqueeze(0).unsqueeze(0),
            size=(sample["orig_h"], sample["orig_w"]),
            mode="bilinear",
            align_corners=False,
        )[0, 0].cpu().numpy()
        pred_bin = (prob_full >= 0.5).astype(np.uint8)
        gt_bin = sample["mask_full"].numpy()
        d = compute_dice_np(pred_bin, gt_bin)
        dices.append(d)
        per_sub[sample["subset"]].append(d)

    mean_dice = float(np.mean(dices))
    sub_dice = {k: round(float(np.mean(v)), 5) for k, v in sorted(per_sub.items())}
    return mean_dice, sub_dice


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
    parser.add_argument("--datasets_root", type=str, default=str(_resolve(p_cfg.get("datasets_root", "DATASETS"))))
    parser.add_argument("--split_csv", type=str, default=str(_resolve(p_cfg.get("seg_split_csv", "DATASETS/data_clean/split.csv"))))
    parser.add_argument("--out_dir", type=str, default=str(_resolve(s_cfg.get("out_dir", "seg/outputs"))))
    parser.add_argument("--backbone", type=str, default=s_cfg.get("backbone", "convnext_small.fb_in22k_ft_in1k_384"))
    parser.add_argument("--target_h", type=int, default=s_cfg.get("target_h", 512))
    parser.add_argument("--crop_w", type=int, default=s_cfg.get("crop_w", 1280))
    parser.add_argument("--epochs", type=int, default=s_cfg.get("epochs", 40))
    parser.add_argument("--batch_size", type=int, default=s_cfg.get("batch_size", 12))
    parser.add_argument("--backbone_lr", type=float, default=s_cfg.get("backbone_lr", 6e-5))
    parser.add_argument("--head_lr", type=float, default=s_cfg.get("head_lr", 2.5e-4))
    parser.add_argument("--eval_every", type=int, default=s_cfg.get("eval_every", 2))
    parser.add_argument("--seed", type=int, default=s_cfg.get("seed", 42))
    args = parser.parse_args()

    seed_everything(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    t0 = time.time()
    print(f"[seg/train] Loading & caching datasets (target_h={args.target_h}, crop_w={args.crop_w})...", flush=True)
    train_ds = WeldSegDataset(
        datasets_root=Path(args.datasets_root),
        split_csv=Path(args.split_csv),
        split=0,
        target_h=args.target_h,
        crop_w=args.crop_w,
        is_train=True,
    )
    val_ds = WeldSegDataset(
        datasets_root=Path(args.datasets_root),
        split_csv=Path(args.split_csv),
        split=1,
        target_h=args.target_h,
        crop_w=args.crop_w,
        is_train=False,
    )
    print(f"[seg/train] Cached train={len(train_ds)}, val={len(val_ds)} in {time.time() - t0:.1f}s", flush=True)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=8,
        pin_memory=True,
        drop_last=True,
        persistent_workers=True,
    )

    model = ConvNeXtFPN(backbone_name=args.backbone, pretrained=True).to(device)
    ema = ModelEMA(model, decay=0.995)
    criterion = BCEDiceLoss(bce_weight=0.5, dice_weight=0.5, aux_weight=0.2)
    optimizer = build_optimizer(model, backbone_lr=args.backbone_lr, head_lr=args.head_lr)
    scheduler = build_cosine_scheduler(optimizer, total_epochs=args.epochs, warmup_epochs=3)

    best_dice = 0.0
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        ep_t0 = time.time()
        loss_sum = 0.0
        n_steps = 0

        for imgs, masks in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                preds = model(imgs)
                loss = criterion(preds, masks)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            ema.update(model)

            loss_sum += float(loss.item())
            n_steps += 1

        scheduler.step()
        avg_loss = loss_sum / max(1, n_steps)
        lr_now = optimizer.param_groups[1]["lr"]

        do_eval = (epoch % args.eval_every == 0) or (epoch == args.epochs) or (epoch == 1)
        if do_eval:
            val_dice, sub_dice = evaluate_val(ema.ema, val_ds, win_w=args.crop_w, stride=args.crop_w // 2, tta=False)
            is_best = val_dice > best_dice
            if is_best:
                best_dice = val_dice
                torch.save(
                    {
                        "epoch": epoch,
                        "best_dice": best_dice,
                        "sub_dice": sub_dice,
                        "backbone": args.backbone,
                        "target_h": args.target_h,
                        "crop_w": args.crop_w,
                        "model_state_dict": ema.ema.state_dict(),
                    },
                    out_dir / "best.pt",
                )
            record = {
                "epoch": epoch,
                "train_loss": round(avg_loss, 5),
                "val_dice": round(val_dice, 5),
                "sub_dice": sub_dice,
                "best_dice": round(best_dice, 5),
                "lr": round(lr_now, 7),
                "sec": round(time.time() - ep_t0, 1),
            }
            history.append(record)
            mark = " *BEST*" if is_best else ""
            print(
                f"Epoch {epoch:02d}/{args.epochs} | loss={avg_loss:.4f} | val_dice={val_dice*100:.2f}% "
                f"(Ding={sub_dice['Ding']*100:.2f}%, small={sub_dice['small']*100:.2f}%, normal={sub_dice['normal']*100:.2f}%) "
                f"| best={best_dice*100:.2f}% | {record['sec']}s{mark}",
                flush=True,
            )
        else:
            print(
                f"Epoch {epoch:02d}/{args.epochs} | loss={avg_loss:.4f} | lr={lr_now:.6f} | {time.time() - ep_t0:.1f}s",
                flush=True,
            )

    with open(out_dir / "train_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    print(f"[seg/train] Finished! Best val_dice (no TTA) = {best_dice*100:.2f}% -> {out_dir / 'best.pt'}", flush=True)


if __name__ == "__main__":
    main()
