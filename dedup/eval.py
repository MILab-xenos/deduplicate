#!/usr/bin/env python3
"""Evaluate zero-shot duplicate weld detection on DATASETS/data_duplicate (4-symmetry + diagonal alignment + CSLS + Mutual Top-1)."""

import argparse
import csv
import json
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

from dedup.data import DuplicateDataset
from dedup.model import WeldEmbedder
from dedup.optimization import evaluate_predictions
from seg.data import enhance_xray, normalize_imagenet
from seg.model import ConvNeXtFPN, predict_full_mask


@torch.no_grad()
def extract_weld_strips(ds: DuplicateDataset, seg_ckpt: Path, device: torch.device, strip_cache: Path = None):
    if strip_cache is not None and strip_cache.exists() and len(list(strip_cache.glob("*.png"))) == len(ds):
        return [cv2.imread(str(strip_cache / f"{i:03d}.png"), cv2.IMREAD_COLOR) for i in range(len(ds))]

    ckpt = torch.load(seg_ckpt, map_location="cpu", weights_only=False)
    seg_model = ConvNeXtFPN(backbone_name=ckpt.get("backbone", "convnext_small.fb_in22k_ft_in1k_384"), pretrained=False).to(device)
    seg_model.load_state_dict(ckpt["model_state_dict"])
    seg_model.eval()
    target_h = ckpt.get("target_h", 512)
    crop_w = ckpt.get("crop_w", 1280)

    strips = []
    if strip_cache is not None:
        strip_cache.mkdir(parents=True, exist_ok=True)
    for i, r in enumerate(ds.records):
        img_bgr = cv2.imread(r["path"], cv2.IMREAD_COLOR)
        h, w = img_bgr.shape[:2]
        mask_bin, _ = predict_full_mask(seg_model, img_bgr, target_h=target_h, win_w=crop_w, stride=crop_w // 2, tta=False, threshold=0.45)
        ys = np.where(mask_bin > 0)[0]
        if len(ys) > 100:
            y1 = max(0, int(np.percentile(ys, 2)) - 15)
            y2 = min(h, int(np.percentile(ys, 98)) + 15)
            if y2 - y1 < 40:
                y1, y2 = 0, h
        else:
            y1, y2 = 0, h
        crop = cv2.resize(img_bgr[y1:y2, :], (1024, 160), interpolation=cv2.INTER_AREA)
        if strip_cache is not None:
            cv2.imwrite(str(strip_cache / f"{i:03d}.png"), crop)
        strips.append(crop)
    return strips


@torch.no_grad()
def compute_similarity_matrix(model: WeldEmbedder, strips, out_h: int, out_w: int, w_global: float, device: torch.device):
    """Compute 4-symmetry (orig, hflip, vflip, rot180) global + diagonal-aligned sequence similarity."""
    N = len(strips)

    def _encode_view(img_bgr):
        im = cv2.resize(img_bgr, (out_w, out_h), interpolation=cv2.INTER_AREA)
        x = normalize_imagenet(enhance_xray(im)).unsqueeze(0).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            g, s = model(x)
        return g[0].float(), s[0].float()

    G = [[] for _ in range(4)]
    S = [[] for _ in range(4)]
    for st in strips:
        views = [st, st[:, ::-1].copy(), st[::-1, :].copy(), cv2.rotate(st, cv2.ROTATE_180)]
        for k, v in enumerate(views):
            g, s = _encode_view(v)
            G[k].append(g)
            S[k].append(s)

    G = [torch.stack(x) for x in G]  # 4 x [N, D]
    S = [torch.stack(x) for x in S]  # 4 x [N, L, Ds]
    L = S[0].shape[1]

    g_sim = torch.full((N, N), -1.0, device=device)
    for k in range(4):
        g_sim = torch.maximum(g_sim, G[0] @ G[k].t())

    min_ov = max(10, int(round(L * 0.30)))
    shifts = list(range(-(L - min_ov), (L - min_ov) + 1))
    s_sim = torch.full((N, N), -1.0, device=device)
    for k in range(4):
        Fa, Fb = S[0], S[k]
        for sh in shifts:
            a = Fa[:, : L - sh] if sh >= 0 else Fa[:, -sh:]
            b = Fb[:, sh:] if sh >= 0 else Fb[:, : L + sh]
            sim = torch.einsum("imd,jmd->ij", a, b) / float(a.shape[1])
            s_sim = torch.maximum(s_sim, sim)

    comb = w_global * g_sim + (1.0 - w_global) * s_sim
    comb.fill_diagonal_(-1.0)
    comb = torch.maximum(comb, comb.t())
    return comb.cpu().numpy()


def _resolve(p: str) -> Path:
    path = Path(p)
    return path if path.is_absolute() else PROJECT_ROOT / path


def main():
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=str, default=str(PROJECT_ROOT / "config.yaml"))
    pre_args, _ = pre.parse_known_args()
    with open(pre_args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    p_cfg, s_cfg, d_cfg = cfg["paths"], cfg["seg"], cfg["dedup"]

    parser = argparse.ArgumentParser(parents=[pre])
    parser.add_argument("--data_dir", type=str, default=str(_resolve(p_cfg.get("dup_data_dir", "DATASETS/data_duplicate"))))
    parser.add_argument("--seg_ckpt", type=str, default=str(_resolve(s_cfg["ckpt_path"])))
    parser.add_argument("--embedder_ckpt", type=str, default=str(_resolve(d_cfg["embedder_ckpt"])))
    parser.add_argument("--strip_cache", type=str, default=str(_resolve(p_cfg.get("strip_cache_dir", "ai_cache/dup_strips"))))
    parser.add_argument("--out_dir", type=str, default=str(_resolve(d_cfg.get("out_dir", "dedup/outputs"))))
    parser.add_argument("--w_global", type=float, default=d_cfg["w_global"])
    parser.add_argument("--csls_k", type=int, default=d_cfg["csls_k"])
    parser.add_argument("--mutual_top1", action="store_true", default=d_cfg.get("mutual_top1", True))
    parser.add_argument("--no_mutual_top1", action="store_false", dest="mutual_top1")
    parser.add_argument("--target_precision", type=float, default=d_cfg.get("target_precision", 0.80))
    args = parser.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    ds = DuplicateDataset(Path(args.data_dir))
    N = len(ds)

    strips = extract_weld_strips(ds, Path(args.seg_ckpt), device, strip_cache=Path(args.strip_cache) if args.strip_cache else None)

    ckpt = torch.load(args.embedder_ckpt, map_location="cpu", weights_only=False)
    model = WeldEmbedder(
        backbone_name=ckpt["backbone"],
        pretrained=False,
        seq_len=ckpt.get("seq_len", 32),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    sim = compute_similarity_matrix(model, strips, ckpt.get("out_h", 160), ckpt.get("out_w", 1024), args.w_global, device)

    eye = np.eye(N, dtype=bool)
    sim_masked = np.where(eye, -99.0, sim)
    rk = np.sort(sim_masked, axis=1)[:, -args.csls_k :].mean(axis=1)
    csls = 2.0 * sim - rk[:, None] - rk[None, :]
    np.fill_diagonal(csls, -99.0)

    order = np.argsort(-csls, axis=1)
    top1 = {i: int(order[i, 0]) for i in range(N)}

    best_th = 0.0
    best_m = None
    for th in np.linspace(0.0, 0.70, 141):
        pred = set()
        for i in range(N):
            for j in range(i + 1, N):
                if csls[i, j] >= th:
                    if not args.mutual_top1 or (top1[i] == j and top1[j] == i):
                        pred.add((i, j))
        m = evaluate_predictions(pred, ds.gt_pairs)
        if m["precision"] >= args.target_precision:
            if best_m is None or (m["recall"], m["precision"]) > (best_m["recall"], best_m["precision"]):
                best_m = m
                best_th = float(th)

    pred_pairs = set()
    for i in range(N):
        for j in range(i + 1, N):
            if csls[i, j] >= best_th:
                if not args.mutual_top1 or (top1[i] == j and top1[j] == i):
                    pred_pairs.add((i, j))

    with open(out_dir / "pred_pairs.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["file_i", "file_j", "is_tp", "sim", "csls"])
        w.writeheader()
        for i, j in sorted(pred_pairs):
            w.writerow({
                "file_i": ds.records[i]["filename"],
                "file_j": ds.records[j]["filename"],
                "is_tp": int((i, j) in ds.gt_pairs),
                "sim": round(float(sim[i, j]), 4),
                "csls": round(float(csls[i, j]), 4),
            })

    result = {
        "embedder_ckpt": args.embedder_ckpt,
        "w_global": args.w_global,
        "csls_k": args.csls_k,
        "mutual_top1": args.mutual_top1,
        "best_csls_th": round(best_th, 4),
        "metrics": best_m,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with open(out_dir / "eval_metrics.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
