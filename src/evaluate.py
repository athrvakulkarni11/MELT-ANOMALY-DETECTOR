import json
import numpy as np
import pandas as pd
from typing import Dict


def compute_pr(y_true: np.ndarray, y_scores: np.ndarray, threshold: float) -> Dict[str, float]:
    y_pred = (y_scores >= threshold).astype(int)
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    precision = tp / (tp + fp + 1e-9)
    recall = tp / (tp + fn + 1e-9)
    f1 = 2 * precision * recall / (precision + recall + 1e-9)
    return {"precision": precision, "recall": recall, "f1": f1}


def compute_best_f1(y_true: np.ndarray, y_scores: np.ndarray) -> Dict[str, float]:
    if len(y_scores) == 0:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0, "threshold": 0.0}
    # Sanitize scores
    scores = np.nan_to_num(y_scores, nan=0.0, posinf=np.nanmax(y_scores[np.isfinite(y_scores)]) if np.any(np.isfinite(y_scores)) else 0.0, neginf=0.0)
    if np.all(scores == scores[0]):
        # All equal - choose top 1% as anomalies by index
        thr = float(scores[0])
        m = compute_pr(y_true, scores, thr)
        return {"precision": m["precision"], "recall": m["recall"], "f1": m["f1"], "threshold": thr}
    # Sweep percentiles to find best F1
    percentiles = list(range(60, 100)) + [995, 999]
    base_thr = float(np.percentile(scores, 95))
    best = {"precision": 0.0, "recall": 0.0, "f1": 0.0, "threshold": base_thr}
    for p in percentiles:
        thr = float(np.percentile(scores, p if p < 100 else p / 10))
        m = compute_pr(y_true, scores, thr)
        if m["f1"] > best["f1"]:
            best = {"precision": m["precision"], "recall": m["recall"], "f1": m["f1"], "threshold": thr}
    if not np.isfinite(best["threshold"]):
        best["threshold"] = base_thr if np.isfinite(base_thr) else float(np.mean(scores) + np.std(scores))
    return best


