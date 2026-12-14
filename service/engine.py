"""Inference engine: weld segmentation, feature extraction (.npz), batch CSLS dedup, and 3-point SIFT matching."""

import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dedup.model import WeldEmbedder
from seg.data import enhance_xray, normalize_imagenet
from seg.model import ConvNeXtFPN, predict_full_mask


def load_xray_bgr(path: Path) -> Tuple[np.ndarray, bool]:
    """Read 8-bit/16-bit X-ray image as landscape BGR uint8. Returns (img_bgr, rotated_90)."""
    im = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if im is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    if im.dtype != np.uint8:
        im_f = im.astype(np.float32)
        p1, p99 = np.percentile(im_f, (1.0, 99.0))
        im = np.clip((im_f - p1) / max(p99 - p1, 1e-3) * 255.0, 0, 255).astype(np.uint8)
    if im.ndim == 2:
        im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
    elif im.shape[2] == 4:
        im = cv2.cvtColor(im, cv2.COLOR_BGRA2BGR)
    rotated = False
    if im.shape[0] > im.shape[1]:
        im = cv2.rotate(im, cv2.ROTATE_90_COUNTERCLOCKWISE)
        rotated = True
    return im, rotated


def _to_rootsift(desc: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    desc = desc.astype(np.float32)
    desc /= desc.sum(axis=1, keepdims=True) + eps
    desc = np.sqrt(np.maximum(desc, 0.0))
    desc /= np.linalg.norm(desc, axis=1, keepdims=True) + eps
    return desc


def _fallback_top3_points(gray: np.ndarray, mask_u8: np.ndarray, scale: float) -> List[List[int]]:
    """Fallback: pick top-3 spatially distinct highest-response SIFT keypoints inside weld mask."""
    sift = cv2.SIFT_create(nfeatures=500, contrastThreshold=0.01)
    kps = sift.detect(gray, mask_u8)
    if kps:
        kps = sorted(kps, key=lambda kp: kp.response, reverse=True)
        picked = []
        for kp in kps:
            if all(np.hypot(kp.pt[0] - p[0], kp.pt[1] - p[1]) >= 20.0 for p in picked):
                picked.append(kp.pt)
            if len(picked) == 3:
                return [[int(round(p[0] / scale)), int(round(p[1] / scale))] for p in picked]

    ys, xs = np.where(mask_u8 > 0)
    if len(xs) >= 3:
        order = np.argsort(xs)
        picks = [order[int(len(order) * q)] for q in (0.25, 0.50, 0.75)]
        return [[int(round(xs[i] / scale)), int(round(ys[i] / scale))] for i in picks]

    h, w = gray.shape[:2]
    return [[int(round(w * q / scale)), int(round(h * 0.5 / scale))] for q in (0.25, 0.50, 0.75)]


def extract_paired_keypoints(
    src_img_path: Path,
    src_mask_path: Path,
    tgt_img_path: Path,
    tgt_mask_path: Path,
    max_w: int = 1600,
) -> Dict[str, List[List[int]]]:
    """Extract top-3 highest-response matched SIFT keypoints inside segmented weld regions."""

    def _prep(img_p: Path, mask_p: Path):
        im_bgr, _ = load_xray_bgr(img_p)
        gray = cv2.cvtColor(im_bgr, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape[:2]
        scale = min(1.0, float(max_w) / float(max(w, h)))
        nw, nh = max(32, int(round(w * scale))), max(32, int(round(h * scale)))
        if scale < 1.0:
            gray = cv2.resize(gray, (nw, nh), interpolation=cv2.INTER_AREA)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)

        mask = cv2.imread(str(mask_p), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            mask_u8 = np.full((nh, nw), 255, dtype=np.uint8)
        else:
            mask_u8 = cv2.resize((mask > 0).astype(np.uint8) * 255, (nw, nh), interpolation=cv2.INTER_NEAREST)
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
            mask_u8 = cv2.dilate(mask_u8, kernel)
            if (mask_u8 > 0).sum() < 100:
                mask_u8 = np.full((nh, nw), 255, dtype=np.uint8)
        return gray, mask_u8, scale

    g1, m1, sc1 = _prep(src_img_path, src_mask_path)
    g2, m2, sc2 = _prep(tgt_img_path, tgt_mask_path)

    sift = cv2.SIFT_create(nfeatures=1200, contrastThreshold=0.015, edgeThreshold=15)
    kp1, d1 = sift.detectAndCompute(g1, m1)

    best_matches = []
    if kp1 and d1 is not None and len(kp1) >= 3:
        rd1 = _to_rootsift(d1)
        bf = cv2.BFMatcher(cv2.NORM_L2)
        w2_cur = g2.shape[1]

        # Try original and horizontally flipped target to handle mirror-flipped duplicate films
        for flip in (False, True):
            g2_v = np.ascontiguousarray(g2[:, ::-1]) if flip else g2
            m2_v = np.ascontiguousarray(m2[:, ::-1]) if flip else m2
            kp2, d2 = sift.detectAndCompute(g2_v, m2_v)
            if not kp2 or d2 is None or len(kp2) < 3:
                continue
            rd2 = _to_rootsift(d2)
            knn = bf.knnMatch(rd1, rd2, k=2)
            good = [m for pair in knn if len(pair) == 2 for m, n in [pair] if m.distance < 0.80 * n.distance]
            if len(good) < 3:
                continue

            pts1 = np.float32([kp1[m.queryIdx].pt for m in good])
            pts2 = np.float32([kp2[m.trainIdx].pt for m in good])
            inlier_matches = good
            if len(good) >= 4:
                _, inl = cv2.estimateAffinePartial2D(pts1, pts2, method=cv2.RANSAC, ransacReprojThreshold=12.0)
                if inl is not None and int(inl.sum()) >= 3:
                    inlier_matches = [m for m, ok in zip(good, inl.ravel()) if ok]

            if len(inlier_matches) > len(best_matches):
                # Sort by combined keypoint response descending, pick top 3 spatially distinct points
                inlier_matches.sort(
                    key=lambda m: (kp1[m.queryIdx].response + kp2[m.trainIdx].response),
                    reverse=True,
                )
                picked = []
                for m in inlier_matches:
                    p1 = kp1[m.queryIdx].pt
                    if all(np.hypot(p1[0] - prev[0][0], p1[1] - prev[0][1]) >= 20.0 for prev in picked):
                        p2_raw = kp2[m.trainIdx].pt
                        p2 = (w2_cur - 1.0 - p2_raw[0], p2_raw[1]) if flip else p2_raw
                        picked.append((p1, p2))
                    if len(picked) == 3:
                        break
                if len(picked) == 3:
                    best_matches = picked

    if len(best_matches) == 3:
        src_pts = [[int(round(p1[0] / sc1)), int(round(p1[1] / sc1))] for p1, _ in best_matches]
        tgt_pts = [[int(round(p2[0] / sc2)), int(round(p2[1] / sc2))] for _, p2 in best_matches]
        return {"source": src_pts, "target": tgt_pts}

    return {
        "source": _fallback_top3_points(g1, m1, sc1),
        "target": _fallback_top3_points(g2, m2, sc2),
    }


def cluster_complete_linkage(
    csls: np.ndarray,
    sim: np.ndarray,
    csls_thresh: float = 0.15,
    min_sim: float = 0.43,
) -> Tuple[List[Tuple[int, int]], List[List[int]]]:
    """Greedy complete-linkage clustering on pairs passing csls >= csls_thresh and sim >= min_sim."""
    N = csls.shape[0]
    valid = (csls >= csls_thresh) & (sim >= min_sim)
    np.fill_diagonal(valid, False)

    edges = [
        (float(csls[i, j]), i, j)
        for i in range(N)
        for j in range(i + 1, N)
        if valid[i, j]
    ]
    edges.sort(reverse=True)

    clusters = {i: [i] for i in range(N)}
    owner = {i: i for i in range(N)}
    for _, i, j in edges:
        ci, cj = owner[i], owner[j]
        if ci == cj:
            continue
        if all(valid[u, v] for u in clusters[ci] for v in clusters[cj]):
            clusters[ci].extend(clusters[cj])
            for v in clusters[cj]:
                owner[v] = ci
            del clusters[cj]

    groups = [sorted(m) for m in clusters.values() if len(m) >= 2]
    groups.sort()
    pairs = [
        (u, v)
        for g in groups
        for idx, u in enumerate(g)
        for v in g[idx + 1 :]
    ]
    pairs.sort()
    return pairs, groups


class WeldRetrievalEngine:
    """Loads seg + dedup models once and runs preprocessing, batch CSLS dedup, and keypoint matching."""

    def __init__(self, cfg: Dict, project_root: Path):
        os.environ["HF_HUB_OFFLINE"] = "1"
        self.cfg = cfg
        self.project_root = project_root
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        s_cfg = cfg["seg"]
        d_cfg = cfg["dedup"]
        self.d_cfg = d_cfg
        self.kp_max_w = cfg.get("service", {}).get("keypoint_max_w", 1600)

        seg_ckpt = project_root / s_cfg["ckpt_path"]
        seg_state = torch.load(seg_ckpt, map_location="cpu", weights_only=False)
        self.seg_model = ConvNeXtFPN(backbone_name=seg_state["backbone"], pretrained=False).to(self.device).eval()
        self.seg_model.load_state_dict(seg_state["model_state_dict"])
        self.seg_target_h = seg_state.get("target_h", s_cfg["target_h"])
        self.seg_crop_w = seg_state.get("crop_w", s_cfg["crop_w"])

        emb_ckpt = project_root / d_cfg["embedder_ckpt"]
        emb_state = torch.load(emb_ckpt, map_location="cpu", weights_only=False)
        self.emb_model = WeldEmbedder(
            backbone_name=emb_state["backbone"],
            pretrained=False,
            seq_len=emb_state.get("seq_len", d_cfg["seq_len"]),
        ).to(self.device).eval()
        self.emb_model.load_state_dict(emb_state["model_state_dict"])
        self.out_h = emb_state.get("out_h", d_cfg["out_h"])
        self.out_w = emb_state.get("out_w", d_cfg["out_w"])

        # Pre-load optional baseline gallery and run dummy GPU warmup so first request has zero cold-start latency
        base_pt = project_root / d_cfg["baseline_pt"]
        self.baseline = torch.load(base_pt, map_location="cpu", weights_only=False) if base_pt.exists() else None
        self._warmup()

    @torch.no_grad()
    def _warmup(self) -> None:
        if self.device.type != "cuda":
            return
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _ = self.seg_model(torch.zeros((1, 3, self.seg_target_h, self.seg_crop_w), device=self.device))
            _ = self.emb_model(torch.zeros((4, 3, self.out_h, self.out_w), device=self.device))
        torch.cuda.synchronize()

    @torch.no_grad()
    def preprocess_image(self, img_path: Path, seg_path: Path, feat_path: Path) -> None:
        """Segment weld mask -> save PNG to segmentation/ -> extract 4-view features -> save .npz to features/."""
        img_bgr, _ = load_xray_bgr(img_path)
        h, w = img_bgr.shape[:2]

        mask_bin, _ = predict_full_mask(
            self.seg_model,
            img_bgr,
            target_h=self.seg_target_h,
            win_w=self.seg_crop_w,
            stride=self.seg_crop_w // 2,
            tta=False,
            threshold=self.d_cfg["seg_threshold"],
        )
        cv2.imwrite(str(seg_path), (mask_bin > 0).astype(np.uint8) * 255)

        ys = np.where(mask_bin > 0)[0]
        pad_px = self.d_cfg["strip_pad_px"]
        if len(ys) > 100:
            y1 = max(0, int(np.percentile(ys, 2)) - pad_px)
            y2 = min(h, int(np.percentile(ys, 98)) + pad_px)
            if y2 - y1 < 40:
                y1, y2 = 0, h
        else:
            y1, y2 = 0, h

        st = cv2.resize(img_bgr[y1:y2, :], (self.out_w, self.out_h), interpolation=cv2.INTER_AREA)
        views = [st, st[:, ::-1].copy(), st[::-1, :].copy(), cv2.rotate(st, cv2.ROTATE_180)]
        x = torch.stack([normalize_imagenet(enhance_xray(v)) for v in views], dim=0).to(self.device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            g4, s4 = self.emb_model(x)

        np.savez_compressed(
            str(feat_path),
            image_name=img_path.name,
            g4=g4.cpu().to(torch.float16).numpy(),
            s4=s4.cpu().to(torch.float16).numpy(),
            orig_w=w,
            orig_h=h,
        )

    @torch.no_grad()
    def batch_dedup_db(self, db_dir: Path) -> List[Dict]:
        """Run batch CSLS + Complete-Linkage clustering across all .npz features in db_dir/features/."""
        feat_dir = db_dir / "features"
        img_dir = db_dir / "images"
        seg_dir = db_dir / "segmentation"

        npz_files = sorted(feat_dir.glob("*.npz"))
        N = len(npz_files)
        if N < 2:
            return []

        names, g4_list, s4_list = [], [], []
        for f in npz_files:
            data = np.load(str(f), allow_pickle=False)
            names.append(str(data["image_name"]))
            g4_list.append(torch.from_numpy(data["g4"]).to(self.device, dtype=torch.float32))
            s4_list.append(torch.from_numpy(data["s4"]).to(self.device, dtype=torch.float32))

        G = torch.stack(g4_list, dim=0)  # [N, 4, 512]
        S = torch.stack(s4_list, dim=0)  # [N, 4, L, 256]
        G0, S0 = G[:, 0], S[:, 0]
        L = S.shape[2]

        g_sim = torch.full((N, N), -1.0, device=self.device)
        for k in range(4):
            g_sim = torch.maximum(g_sim, G0 @ G[:, k].t())

        min_ov = max(10, int(round(L * self.d_cfg["min_overlap"])))
        shifts = list(range(-(L - min_ov), (L - min_ov) + 1))
        s_sim = torch.full((N, N), -1.0, device=self.device)
        for k in range(4):
            Fb = S[:, k]
            for sh in shifts:
                a = S0[:, : L - sh] if sh >= 0 else S0[:, -sh:]
                b = Fb[:, sh:] if sh >= 0 else Fb[:, : L + sh]
                s_sim = torch.maximum(s_sim, torch.einsum("imd,jmd->ij", a, b) / float(a.shape[1]))

        w_g = self.d_cfg["w_global"]
        sim = (w_g * g_sim + (1.0 - w_g) * s_sim).cpu().numpy()
        np.fill_diagonal(sim, -99.0)
        sim = np.maximum(sim, sim.T)

        k_eff = min(self.d_cfg["csls_k"], N - 1)
        rk = np.sort(sim, axis=1)[:, -k_eff:].mean(axis=1)
        csls = 2.0 * sim - rk[:, None] - rk[None, :]
        np.fill_diagonal(csls, -99.0)

        th = float(self.d_cfg.get("csls_thresh", 0.15))
        min_sim = float(self.d_cfg.get("min_sim", 0.43))
        clustering = self.d_cfg.get("clustering", "complete_linkage")

        if clustering == "complete_linkage":
            matched_pairs, _ = cluster_complete_linkage(csls, sim, csls_thresh=th, min_sim=min_sim)
        else:
            top1 = {i: int(np.argmax(csls[i])) for i in range(N)}
            use_mut = self.d_cfg.get("mutual_top1", True)
            matched_pairs = [
                (i, j)
                for i in range(N)
                for j in range(i + 1, N)
                if csls[i, j] >= th and (not use_mut or (top1[i] == j and top1[j] == i))
            ]

        retrieval_rows = []
        for i, j in matched_pairs:
            src_name, tgt_name = names[i], names[j]
            coords = extract_paired_keypoints(
                img_dir / src_name,
                seg_dir / f"{Path(src_name).stem}.png",
                img_dir / tgt_name,
                seg_dir / f"{Path(tgt_name).stem}.png",
                max_w=self.kp_max_w,
            )
            retrieval_rows.append({
                "source_name": src_name,
                "target_name": tgt_name,
                "paired_coordinates": coords,
            })
        return retrieval_rows
