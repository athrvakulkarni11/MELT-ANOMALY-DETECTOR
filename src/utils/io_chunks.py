import os
import math
import pandas as pd
from typing import Iterator


def iter_csv_chunks(path: str, chunksize: int) -> Iterator[pd.DataFrame]:
    return pd.read_csv(path, chunksize=chunksize)


def estimate_rows_for_size_bytes(target_bytes: int, avg_row_bytes: int = 200) -> int:
    return math.floor(target_bytes / max(1, avg_row_bytes))


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


