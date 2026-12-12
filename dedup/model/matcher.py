"""Weld-mask-guided RootSIFT + GPU all-pairs mutual matching + RANSAC similarity verification."""

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dedup.data.dataset import load_gray_clahe


def _to_rootsift(desc: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    """Convert SIFT descriptors to L2-normalized RootSIFT."""
    desc = desc.astype(np.float32)
    desc /= desc.sum(axis=1, keepdims=True) + eps
    desc = np.sqrt(np.maximum(desc, 0.0))
    desc /= np.linalg.norm(desc, axis=1, keepdims=True) + eps
    return desc


def _verify_pair_ransac(
    pts1: np.ndarray,
    pts2: np.ndarray,
    w1: int,
    w2: int,
    ransac_thresh: float = 8.0,
) -> Tuple[int, float, float, float]:
    """Verify tentative keypoint matches with 4-DOF similarity transform (estimateAffinePartial2D).
    Returns: (num_inliers, inlier_ratio, x_span_ratio, estimated_scale)
    """
    n = len(pts1)
    if n < 4:
        return 0, 0.0, 0.0, 0.0

    M, inliers = cv2.estimateAffinePartial2D(
        pts1,
        pts2,
        method=cv2.RANSAC,
        ransacReprojThreshold=ransac_thresh,
        maxIters=2000,
        confidence=0.995,
    )
    if M is None or inliers is None:
        return 0, 0.0, 0.0, 0.0

    inl_mask = inliers.ravel().astype(bool)
    n_inl = int(inl_mask.sum())
    if n_inl < 4:
        return n_inl, n_inl / float(n), 0.0, 0.0

    # Estimated uniform scale from similarity matrix M = [a, -b, tx; b, a, ty]
    scale = float(np.hypot(M[0, 0], M[1, 0]))
    if scale < 0.65 or scale > 1.55:
        return 0, 0.0, 0.0, scale

    # Measure horizontal spread of inliers so matches aren't all clustered on one lead number
    in_pts1 = pts1[inl_mask]
    in_pts2 = pts2[inl_mask]
    span1 = float(in_pts1[:, 0].max() - in_pts1[:, 0].min()) / max(1.0, float(w1))
    span2 = float(in_pts2[:, 0].max() - in_pts2[:, 0].min()) / max(1.0, float(w2))
    span_x = min(span1, span2)
    return n_inl, n_inl / float(n), span_x, scale


class WeldDuplicateMatcher:
    """
    Two-stage coarse-to-fine duplicate weld detector:
    1. Optional weld-edge segmentation mask (from Task 1 `seg`) to suppress border/lead-text distractors
    2. CLAHE + RootSIFT feature extraction (both original and horizontally flipped views)
    3. Fast GPU all-pairs Lowe-ratio mutual nearest-neighbor screening
    4. CPU parallel 4-DOF similarity RANSAC geometric verification
    """

    def __init__(
        self,
        seg_ckpt: Optional[str] = None,
        max_w: int = 1600,
        n_features: int = 1800,
        ratio_thresh: float = 0.80,
        min_tentative: int = 10,
        ransac_thresh: float = 10.0,
        mask_dilate_px: int = 18,
        use_hflip: bool = True,
        device: str = "cuda",
    ):
        self.seg_ckpt = seg_ckpt
        self.max_w = max_w
        self.n_features = n_features
        self.ratio_thresh = ratio_thresh
        self.min_tentative = min_tentative
        self.ransac_thresh = ransac_thresh
        self.mask_dilate_px = mask_dilate_px
        self.use_hflip = use_hflip
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.seg_model = None
        self.seg_cfg = {}

        if seg_ckpt and Path(seg_ckpt).exists():
            from seg.model import ConvNeXtFPN

            ckpt = torch.load(seg_ckpt, map_location="cpu", weights_only=False)
            self.seg_cfg = {
                "target_h": ckpt.get("target_h", 384),
                "crop_w": ckpt.get("crop_w", 1024),
                "backbone": ckpt.get("backbone", "convnext_small.fb_in22k_ft_in1k_384"),
            }
            self.seg_model = ConvNeXtFPN(backbone_name=self.seg_cfg["backbone"], pretrained=False).to(self.device)
            self.seg_model.load_state_dict(ckpt["model_state_dict"])
            self.seg_model.eval()

    def _extract_single(self, img_path: str) -> Dict:
        img_bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise FileNotFoundError(f"Failed to read {img_path}")
        gray, _ = load_gray_clahe(img_bgr, max_w=self.max_w)
        gh, gw = gray.shape[:2]

        roi_mask = None
        if self.seg_model is not None:
            from seg.model import predict_full_mask

            mask_bin, _ = predict_full_mask(
                self.seg_model,
                img_bgr,
                target_h=self.seg_cfg["target_h"],
                win_w=self.seg_cfg["crop_w"],
                stride=self.seg_cfg["crop_w"] // 2,
                tta=False,
                threshold=0.45,
            )
            mask_r = cv2.resize(mask_bin, (gw, gh), interpolation=cv2.INTER_NEAREST)
            if self.mask_dilate_px > 0:
                k = self.mask_dilate_px * 2 + 1
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
                mask_r = cv2.dilate(mask_r, kernel)
            if mask_r.sum() > 200:
                roi_mask = (mask_r > 0).astype(np.uint8) * 255

        sift = cv2.SIFT_create(nfeatures=self.n_features, contrastThreshold=0.02, edgeThreshold=15)
        kps, desc = sift.detectAndCompute(gray, roi_mask)
        if desc is None or len(kps) < 4:
            # Fallback without mask if ROI yielded too few keypoints
            kps, desc = sift.detectAndCompute(gray, None)

        pts = np.array([kp.pt for kp in kps], dtype=np.float32) if kps else np.zeros((0, 2), dtype=np.float32)
        rdesc = _to_rootsift(desc) if (desc is not None and len(desc) > 0) else np.zeros((0, 128), dtype=np.float32)

        # Horizontally flipped keypoints/descriptors to catch mirror-flipped duplicate films
        pts_hf = np.zeros((0, 2), dtype=np.float32)
        rdesc_hf = np.zeros((0, 128), dtype=np.float32)
        if self.use_hflip:
            gray_hf = np.ascontiguousarray(gray[:, ::-1])
            mask_hf = np.ascontiguousarray(roi_mask[:, ::-1]) if roi_mask is not None else None
            kps_hf, desc_hf = sift.detectAndCompute(gray_hf, mask_hf)
            if desc_hf is not None and len(kps_hf) >= 4:
                pts_hf = np.array([kp.pt for kp in kps_hf], dtype=np.float32)
                rdesc_hf = _to_rootsift(desc_hf)

        return {
            "w": gw,
            "h": gh,
            "pts": pts,
            "desc": rdesc,
            "pts_hf": pts_hf,
            "desc_hf": rdesc_hf,
            "used_seg_mask": int(roi_mask is not None),
        }

    def extract_all(self, records: List[Dict]) -> List[Dict]:
        """Extract features for all images (sequential when GPU seg_model is used, parallel otherwise)."""
        if self.seg_model is not None:
            return [self._extract_single(r["path"]) for r in records]
        with ThreadPoolExecutor(max_workers=12) as ex:
            return list(ex.map(lambda r: self._extract_single(r["path"]), records))

    @torch.no_grad()
    def _match_descriptors_gpu(
        self, d1: torch.Tensor, d2: torch.Tensor
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Mutual Lowe-ratio test on L2-normalized RootSIFT descriptors on GPU."""
        if d1.shape[0] < 4 or d2.shape[0] < 4:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
        # Cosine similarity -> Euclidean distance^2 = 2 - 2*sim
        sim = torch.matmul(d1, d2.t())  # [N1, N2]
        top2_12 = torch.topk(sim, k=2, dim=1)
        dist1_sq = (2.0 - 2.0 * top2_12.values[:, 0]).clamp(min=1e-8)
        dist2_sq = (2.0 - 2.0 * top2_12.values[:, 1]).clamp(min=1e-8)
        ratio_ok_12 = dist1_sq < (self.ratio_thresh ** 2) * dist2_sq
        nn_12 = top2_12.indices[:, 0]

        nn_21 = torch.argmax(sim, dim=0)
        idx1 = torch.arange(d1.shape[0], device=d1.device)
        mutual = (nn_21[nn_12] == idx1) & ratio_ok_12
        i1 = idx1[mutual].cpu().numpy()
        i2 = nn_12[mutual].cpu().numpy()
        return i1, i2

    def score_all_pairs(self, records: List[Dict], feats: List[Dict]) -> List[Dict]:
        """Score all candidate pairs using GPU RootSIFT matching + RANSAC verification."""
        n = len(records)
        desc_gpu = [torch.from_numpy(f["desc"]).to(self.device, dtype=torch.float16) for f in feats]
        desc_hf_gpu = (
            [torch.from_numpy(f["desc_hf"]).to(self.device, dtype=torch.float16) for f in feats]
            if self.use_hflip
            else None
        )

        # Stage 1: GPU all-pairs tentative match screening
        candidates = []
        for i in range(n):
            for j in range(i + 1, n):
                m1, m2 = self._match_descriptors_gpu(desc_gpu[i], desc_gpu[j])
                best_pair = (len(m1), 0, m1, m2)
                if self.use_hflip:
                    mf1, mf2 = self._match_descriptors_gpu(desc_gpu[i], desc_hf_gpu[j])
                    if len(mf1) > best_pair[0]:
                        best_pair = (len(mf1), 1, mf1, mf2)

                if best_pair[0] >= self.min_tentative:
                    candidates.append((i, j, best_pair[1], best_pair[2], best_pair[3]))

        # Stage 2: Parallel RANSAC geometric verification on shortlisted candidates
        def _verify_one(cand):
            i, j, is_flip, idx1, idx2 = cand
            p1 = feats[i]["pts"][idx1]
            p2 = (feats[j]["pts_hf"] if is_flip else feats[j]["pts"])[idx2]
            n_inl, inl_ratio, span_x, scale = _verify_pair_ransac(
                p1, p2, feats[i]["w"], feats[j]["w"], ransac_thresh=self.ransac_thresh
            )
            return {
                "i": i,
                "j": j,
                "file_i": records[i]["filename"],
                "file_j": records[j]["filename"],
                "flipped": is_flip,
                "n_tentative": int(len(idx1)),
                "n_inliers": int(n_inl),
                "inlier_ratio": round(float(inl_ratio), 4),
                "span_x": round(float(span_x), 4),
                "scale": round(float(scale), 4),
            }

        with ThreadPoolExecutor(max_workers=16) as ex:
            verified = list(ex.map(_verify_one, candidates))

        return verified
