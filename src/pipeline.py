import os
import json
import math
import random
import pandas as pd
import numpy as np
import logging
from typing import Dict, List

from .config import Config
from .utils.io_chunks import iter_csv_chunks, ensure_dir
from .detectors.base import AnomalyDetector
from .detectors.iso_forest import IsolationForestDetector
from .detectors.ocsvm import OneClassSVMDetector
from .detectors.stats import StatisticalThresholdDetector
from .detectors.lstm_autoencoder import LSTMAutoencoderDetector
from .queue_sim import FifoQueue
from .candidate_gen import generate_candidates_from_metadata, candidates_to_json
from .evaluate import compute_pr, compute_best_f1
from .monitor import PerfMonitor
from sklearn.preprocessing import StandardScaler
from .utils.logging import get_logger


logger = get_logger(__name__)


def _sample_for_training(X: np.ndarray, fraction: float, rng: random.Random) -> np.ndarray:
    if fraction >= 1.0 or len(X) == 0:
        return X
    n = max(1000, int(len(X) * fraction))
    idx = rng.sample(range(len(X)), k=min(n, len(X)))
    return X[idx]


def run_pipeline(cfg: Config) -> Dict[str, float]:
    ensure_dir(cfg.workdir)
    data_path = os.path.join(cfg.workdir, "melt_data.csv")
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset not found at {data_path}; run generate first")

    rng = random.Random(cfg.random_seed)
    monitor = PerfMonitor()
    logger.info("Pipeline start", extra={"workdir": cfg.workdir})

    # Initialize detectors
    det_if = IsolationForestDetector(n_estimators=cfg.iso_forest_trees, random_state=cfg.random_seed)
    det_oc = OneClassSVMDetector(nu=cfg.ocsvm_nu, kernel=cfg.ocsvm_kernel)
    det_st = StatisticalThresholdDetector(z_threshold=cfg.stats_z_threshold, ma_window=cfg.ma_window)
    det_lstm = LSTMAutoencoderDetector(
        window=cfg.lstm_window,
        hidden=cfg.lstm_hidden,
        layers=cfg.lstm_layers,
        lr=cfg.lstm_lr,
        epochs=cfg.lstm_epochs,
        stride=cfg.lstm_stride,
        score_batch_size=cfg.lstm_score_batch_size,
        max_windows_per_chunk=cfg.lstm_max_windows_per_chunk,
    )
    detectors: List[AnomalyDetector] = [det_if, det_oc, det_st, det_lstm]

    # First pass: partial training using sampled data from each chunk and fit scaler
    total_rows = 0
    scaler = StandardScaler()
    scaler_fitted = False
    for chunk_idx, chunk in enumerate(iter_csv_chunks(data_path, cfg.chunk_rows)):
        X = chunk[["value1", "value2", "value3"]].to_numpy(dtype=float)
        Xs = _sample_for_training(X, cfg.training_fraction_per_chunk, rng)
        if len(Xs) == 0:
            continue
        # fit scaler incrementally
        if not scaler_fitted:
            scaler.partial_fit(Xs)
            scaler_fitted = True
        else:
            scaler.partial_fit(Xs)
        Xs_scaled = scaler.transform(Xs)
        for d in detectors:
            # keep stats detector on raw, others on scaled
            if isinstance(d, StatisticalThresholdDetector):
                d.fit_partial(Xs)
            else:
                d.fit_partial(Xs_scaled)
        total_rows += len(chunk)
        if (chunk_idx + 1) % 10 == 0:
            snap = monitor.snapshot(total_rows)
            logger.info("Training progress", extra={"chunks": chunk_idx + 1, **snap})
    _ = monitor.snapshot(total_rows)

    # Second pass: scoring, queueing, aggregating by time windows
    window_ms = 60_000
    agg_map: Dict[tuple, Dict[str, any]] = {}
    y_true_all: List[int] = []
    y_score_all: List[float] = []

    q = FifoQueue()
    for chunk_idx, chunk in enumerate(iter_csv_chunks(data_path, cfg.chunk_rows)):
        X = chunk[["value1", "value2", "value3"]].to_numpy(dtype=float)
        X_scaled = scaler.transform(X) if scaler_fitted else X
        scores = []
        for d in detectors:
            try:
                s = d.score(X if isinstance(d, StatisticalThresholdDetector) else X_scaled)
                if not np.all(np.isfinite(s)):
                    s = np.nan_to_num(s, nan=0.0, posinf=np.nanmax(s[np.isfinite(s)]) if np.any(np.isfinite(s)) else 0.0, neginf=0.0)
                scores.append(s)
            except Exception as e:
                logger.exception("Detector scoring failed", extra={"detector": type(d).__name__, "chunk": chunk_idx})
                scores.append(np.zeros(len(X)))
        # Ensemble: max across detectors for sensitivity
        score = np.max(np.stack(scores, axis=1), axis=1)
        chunk_out = chunk.copy()
        chunk_out["anomaly_score"] = score

        # Enqueue records in batches
        records = chunk_out.to_dict(orient="records")
        for i in range(0, len(records), cfg.queue_batch_size):
            q.put_batch(records[i:i+cfg.queue_batch_size])

        # Dequeue and aggregate immediately to simulate streaming
        batch = q.get_batch(cfg.queue_batch_size)
        for rec in batch:
            y_true_all.append(int(rec["is_anomaly"]))
            y_score_all.append(float(rec["anomaly_score"]))
            t = int(rec["timestamp_ms"]) // window_ms * window_ms
            key = (t, rec["service"], rec["region"])  # metadata only
            agg = agg_map.setdefault(key, {
                "window_start_ms": t,
                "window_end_ms": t + window_ms,
                "service": rec["service"],
                "region": rec["region"],
                "endpoint_count": 0,
                "count": 0,
                "anomaly_count": 0,
                "metrics": {"value1": 0.0, "value2": 0.0, "value3": 0.0},
            })
            agg["endpoint_count"] += 1
            agg["count"] += 1
            agg["anomaly_count"] += 1 if rec["anomaly_score"] > 3.0 else 0
            agg["metrics"]["value1"] += float(rec["value1"])  # aggregated sums
            agg["metrics"]["value2"] += float(rec["value2"])  # metadata only
            agg["metrics"]["value3"] += float(rec["value3"])  # metadata only

    # Finalize aggregates
    aggregates: List[Dict[str, any]] = []
    for (_, _, _), agg in agg_map.items():
        if agg["count"] > 0:
            for k in list(agg["metrics"].keys()):
                agg["metrics"][k] = agg["metrics"][k] / agg["count"]
            agg["anomaly_ratio"] = agg["anomaly_count"] / agg["count"]
            aggregates.append(agg)

    # Candidate generation (metadata only)
    logger.info("Generating candidates", extra={"aggregates": len(aggregates)})
    candidates = generate_candidates_from_metadata(aggregates, cfg)
    cand_json = candidates_to_json(candidates)
    with open(os.path.join(cfg.workdir, "candidate_root_causes.json"), "w", encoding="utf-8") as f:
        json.dump(cand_json, f, ensure_ascii=False, indent=2)

    # Evaluation
    y_true_np = np.array(y_true_all, dtype=int)
    y_score_np = np.array(y_score_all, dtype=float)
    best = compute_best_f1(y_true_np, y_score_np)
    metrics = {"precision": best["precision"], "recall": best["recall"], "f1": best["f1"], "threshold": best["threshold"]}
    with open(os.path.join(cfg.workdir, "evaluation.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    # Export detected anomalies at chosen threshold
    thr = best["threshold"]
    # Third pass: write anomalies only to CSV to keep file small
    out_path = os.path.join(cfg.workdir, "detected_anomalies.csv")
    header = True
    logger.info("Exporting anomalies", extra={"threshold": thr})
    for chunk_idx, chunk in enumerate(iter_csv_chunks(data_path, cfg.chunk_rows)):
        X = chunk[["value1", "value2", "value3"]].to_numpy(dtype=float)
        try:
            scores = [d.score(X) for d in detectors]
        except Exception:
            logger.exception("Scoring failed during export", extra={"chunk": chunk_idx})
            scores = [np.zeros(len(X)) for _ in detectors]
        score = np.max(np.stack(scores, axis=1), axis=1)
        mask = score >= thr
        if mask.any():
            c = chunk.loc[mask].copy()
            c["anomaly_score"] = score[mask]
            c.to_csv(out_path, mode="a", header=header, index=False)
            header = False
    logger.info("Pipeline finished", extra={"metrics": metrics})
    return metrics


