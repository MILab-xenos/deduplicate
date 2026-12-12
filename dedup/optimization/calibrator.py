"""Threshold calibration and pair-level evaluation for weld deduplication."""

from typing import Dict, List, Set, Tuple


def filter_pairs(
    scored_pairs: List[Dict],
    min_inliers: int = 12,
    min_inlier_ratio: float = 0.25,
    min_span_x: float = 0.08,
) -> Set[Tuple[int, int]]:
    """Select predicted duplicate pairs passing geometric verification thresholds."""
    pred: Set[Tuple[int, int]] = set()
    for p in scored_pairs:
        if (
            p["n_inliers"] >= min_inliers
            and p["inlier_ratio"] >= min_inlier_ratio
            and p["span_x"] >= min_span_x
        ):
            pred.add((p["i"], p["j"]))
    return pred


def evaluate_predictions(
    pred_pairs: Set[Tuple[int, int]],
    gt_pairs: Set[Tuple[int, int]],
) -> Dict[str, float]:
    tp = len(pred_pairs & gt_pairs)
    fp = len(pred_pairs - gt_pairs)
    fn = len(gt_pairs - pred_pairs)
    precision = tp / float(tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / float(tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "gt_total": len(gt_pairs),
        "pred_total": len(pred_pairs),
        "precision": round(precision, 5),
        "recall": round(recall, 5),
        "f1": round(f1, 5),
    }


def calibrate_thresholds(
    scored_pairs: List[Dict],
    gt_pairs: Set[Tuple[int, int]],
    target_precision: float = 0.85,
) -> Tuple[Dict, Dict]:
    """Grid-search thresholds maximizing Recall subject to Precision >= target_precision."""
    best_cfg = {"min_inliers": 12, "min_inlier_ratio": 0.25, "min_span_x": 0.08}
    best_metrics = evaluate_predictions(filter_pairs(scored_pairs, **best_cfg), gt_pairs)
    best_score = (-1.0, -1.0)

    for min_inl in [6, 7, 8, 9, 10, 12, 14, 16, 18, 20, 25]:
        for min_ratio in [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45]:
            for min_span in [0.02, 0.05, 0.08, 0.12, 0.15]:
                pred = filter_pairs(scored_pairs, min_inl, min_ratio, min_span)
                m = evaluate_predictions(pred, gt_pairs)
                if m["precision"] >= target_precision:
                    score = (m["recall"], m["precision"])
                    if score > best_score:
                        best_score = score
                        best_cfg = {
                            "min_inliers": min_inl,
                            "min_inlier_ratio": min_ratio,
                            "min_span_x": min_span,
                        }
                        best_metrics = m
    return best_cfg, best_metrics
