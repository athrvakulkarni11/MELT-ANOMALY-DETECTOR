import os
import math
import numpy as np
import pandas as pd
import logging
from typing import Tuple
from .utils.io_chunks import ensure_dir
from .utils.logging import get_logger


SERVICES = ["payments", "orders", "catalog", "auth"]
ENDPOINTS = ["/create", "/update", "/get", "/list"]
REGIONS = ["us-east-1", "us-west-2", "eu-central-1"]
SIGNALS = ["metric", "log", "trace", "event"]
logger = get_logger(__name__)

def _generate_chunk(num_rows: int, start_ts_ms: int, step_ms: int, rng: np.random.Generator) -> pd.DataFrame:
    ts = start_ts_ms + np.arange(num_rows) * step_ms
    service = rng.choice(SERVICES, size=num_rows)
    endpoint = rng.choice(ENDPOINTS, size=num_rows)
    region = rng.choice(REGIONS, size=num_rows)
    signal = rng.choice(SIGNALS, size=num_rows, p=[0.5, 0.2, 0.2, 0.1])

    # Base values
    value1 = rng.normal(100, 10, size=num_rows)  # latency
    value2 = rng.beta(2, 50, size=num_rows) * 0.2  # error rate
    value3 = rng.normal(50, 5, size=num_rows)  # span count or load

    is_anomaly = np.zeros(num_rows, dtype=int)

    # Inject anomalies: stronger and more frequent to ensure detection
    num_events = max(50, num_rows // 1000)
    for _ in range(num_events):
        i = int(rng.integers(0, num_rows))
        value1[i:i+1] += rng.normal(120, 25, size=1)
        is_anomaly[i:i+1] = 1
    for _ in range(num_events):
        i = int(rng.integers(0, num_rows))
        value2[i:i+1] += rng.uniform(0.4, 0.9, size=1)
        is_anomaly[i:i+1] = 1
    for _ in range(num_events):
        i = int(rng.integers(0, num_rows))
        value3[i:i+1] -= rng.uniform(25, 45, size=1)
        is_anomaly[i:i+1] = 1

    df = pd.DataFrame({
        "timestamp_ms": ts,
        "service": service,
        "endpoint": endpoint,
        "region": region,
        "signal_type": signal,
        "value1": value1,
        "value2": value2,
        "value3": value3,
        "is_anomaly": is_anomaly,
    })
    return df


def generate_synthetic_dataset(workdir: str, dataset_size_gb: float, chunk_rows: int, seed: int = 42) -> str:
    ensure_dir(workdir)
    path = os.path.join(workdir, "melt_data.csv")
    rng = np.random.default_rng(seed)

    # Approximate rows needed; write in chunks
    target_bytes = int(dataset_size_gb * (1024**3))
    # Use ~200 bytes/row heuristic (configurable externally if needed)
    rows_total = math.floor(target_bytes / 200)
    if rows_total < chunk_rows:
        chunk_rows = rows_total

    start_ts_ms = 1_700_000_000_000
    step_ms = 100

    written = 0
    header = True
    logger.info("Starting dataset generation", extra={"target_gb": dataset_size_gb, "rows_total": rows_total, "chunk_rows": chunk_rows})
    while written < rows_total:
        n = min(chunk_rows, rows_total - written)
        df = _generate_chunk(n, start_ts_ms + written * step_ms, step_ms, rng)
        df.to_csv(path, mode="a", header=header, index=False)
        header = False
        written += n
        if written % (chunk_rows * 10) == 0 or written == rows_total:
            logger.info("Generation progress", extra={"written_rows": written, "of": rows_total})
    return path


