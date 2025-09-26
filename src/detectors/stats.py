import numpy as np
import pandas as pd
from .base import AnomalyDetector
from ..utils.logging import get_logger


class StatisticalThresholdDetector(AnomalyDetector):
    def __init__(self, z_threshold: float = 3.0, ma_window: int = 50):
        self.z_threshold = z_threshold
        self.ma_window = ma_window
        self._fitted = True  # no training needed
        self._logger = get_logger(self.__class__.__name__)

    def fit_partial(self, X: np.ndarray) -> None:
        return

    def score(self, X: np.ndarray) -> np.ndarray:
        df = pd.DataFrame(X, columns=["value1", "value2", "value3"]).reset_index(drop=True)
        scores = []
        for col in df.columns:
            series = df[col]
            mean = series.rolling(self.ma_window, min_periods=5).mean().fillna(series.expanding().mean())
            std = series.rolling(self.ma_window, min_periods=5).std().fillna(series.expanding().std().replace(0, 1e-6))
            z = (series - mean) / (std.replace(0, 1e-6))
            scores.append(np.abs(z.to_numpy()))
        # combine across features
        combined = np.max(np.stack(scores, axis=1), axis=1)
        return combined


