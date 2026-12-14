#!/usr/bin/env python3
"""Train self-supervised contrastive WeldEmbedder with global + token-aligned local InfoNCE."""

import argparse
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dedup.data import WeldContrastiveDataset
from dedup.model import WeldEmbedder
from dedup.optimization import SymmetricInfoNCELoss


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def gather_aligned_tokens(s1: torch.Tensor, s2: torch.Tensor, spans: torch.Tensor, num_samples: int = 8):
    """Sample M matched physical positions inside the horizontal overlap of view1 & view2."""
    b, L, d = s1.shape
    device = s1.device
    q1_list, q2_list = [], []
    u = torch.linspace(0.08, 0.92, num_samples, device=device)

    for i in range(b):
        a1, b1, a2, b2 = spans[i]
        ov_l = torch.maximum(a1, a2)
        ov_r = torch.minimum(b1, b2)
        if (ov_r - ov_l) < 0.15:
            continue
        xs = ov_l + u * (ov_r - ov_l)  # [M]
        idx1 = ((xs - a1) / (b1 - a1).clamp(min=1e-4) * (L - 1)).round().long().clamp(0, L - 1)
        idx2 = ((xs - a2) / (b2 - a2).clamp(min=1e-4) * (L - 1)).round().long().clamp(0, L - 1)
        q1_list.append(s1[i, idx1])  # [M, D]
        q2_list.append(s2[i, idx2])  # [M, D]

    if not q1_list:
        return None, None
    return torch.cat(q1_list, dim=0), torch.cat(q2_list, dim=0)


def _resolve(p: str) -> Path:
    path = Path(p)
    return path if path.is_absolute() else PROJECT_ROOT / path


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
    parser.add_argument("--out_dir", type=str, default=str(_resolve(d_cfg.get("out_dir", "dedup/outputs"))))
    parser.add_argument("--backbone", type=str, default=d_cfg.get("backbone", "convnext_small.fb_in22k_ft_in1k_384"))
    parser.add_argument("--out_h", type=int, default=d_cfg.get("out_h", 160))
    parser.add_argument("--out_w", type=int, default=d_cfg.get("out_w", 1024))
    parser.add_argument("--seq_len", type=int, default=d_cfg.get("seq_len", 48))
    parser.add_argument("--epochs", type=int, default=d_cfg.get("epochs", 45))
    parser.add_argument("--batch_size", type=int, default=d_cfg.get("batch_size", 36))
    parser.add_argument("--lr", type=float, default=d_cfg.get("lr", 1.5e-4))
    parser.add_argument("--temperature", type=float, default=d_cfg.get("temperature", 0.05))
    parser.add_argument("--seed", type=int, default=d_cfg.get("seed", 42))
    args = parser.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    seed_everything(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    t0 = time.time()
    ds = WeldContrastiveDataset(
        datasets_root=Path(args.datasets_root),
        split_csv=Path(args.split_csv),
        out_h=args.out_h,
        out_w=args.out_w,
    )
    print(f"[dedup/train] Cached {len(ds)} clean weld images in {time.time() - t0:.1f}s", flush=True)

    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=8,
        pin_memory=True,
        drop_last=True,
        persistent_workers=True,
    )

    model = WeldEmbedder(backbone_name=args.backbone, pretrained=True, seq_len=args.seq_len).to(device)
    criterion = SymmetricInfoNCELoss(temperature=args.temperature)

    backbone_p, head_p = [], []
    for n, p in model.named_parameters():
        (backbone_p if n.startswith("encoder.") else head_p).append(p)
    optimizer = torch.optim.AdamW(
        [{"params": backbone_p, "lr": args.lr * 0.35}, {"params": head_p, "lr": args.lr}],
        weight_decay=1e-2,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    best_loss = 1e9
    for epoch in range(1, args.epochs + 1):
        model.train()
        ep_t0 = time.time()
        loss_sum = 0.0
        steps = 0
        for v1, v2, spans in loader:
            v1 = v1.to(device, non_blocking=True)
            v2 = v2.to(device, non_blocking=True)
            spans = spans.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                g1, s1 = model(v1)
                g2, s2 = model(v2)
                loss_g = criterion(g1, g2)
                q1, q2 = gather_aligned_tokens(s1, s2, spans, num_samples=8)
                loss_local = criterion(q1, q2) if q1 is not None else torch.tensor(0.0, device=device)
                loss = 0.5 * loss_g + 1.0 * loss_local
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            loss_sum += float(loss.item())
            steps += 1

        scheduler.step()
        avg_loss = loss_sum / max(1, steps)
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(
                {
                    "epoch": epoch,
                    "loss": best_loss,
                    "backbone": args.backbone,
                    "out_h": args.out_h,
                    "out_w": args.out_w,
                    "seq_len": args.seq_len,
                    "model_state_dict": model.state_dict(),
                },
                out_dir / "best_embedder.pt",
            )
        if epoch % 5 == 0 or epoch == 1 or epoch == args.epochs:
            print(f"Epoch {epoch:02d}/{args.epochs} | loss={avg_loss:.4f} | best={best_loss:.4f} | {time.time() - ep_t0:.1f}s", flush=True)

    print(f"[dedup/train] Saved {out_dir / 'best_embedder.pt'} (best_loss={best_loss:.4f})", flush=True)


if __name__ == "__main__":
    main()
