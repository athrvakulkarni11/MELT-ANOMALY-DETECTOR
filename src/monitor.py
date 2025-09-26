import time
import psutil
from typing import Dict


class PerfMonitor:
    def __init__(self):
        self._start = time.time()

    def snapshot(self, processed_rows: int) -> Dict[str, float]:
        elapsed = time.time() - self._start
        mem = psutil.Process().memory_info().rss / (1024 ** 2)
        return {"elapsed_sec": elapsed, "rss_mb": mem, "rows_per_sec": processed_rows / max(1e-6, elapsed)}


