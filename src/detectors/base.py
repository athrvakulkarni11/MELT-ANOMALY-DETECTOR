from abc import ABC, abstractmethod
import numpy as np
import pandas as pd
from typing import Tuple


class AnomalyDetector(ABC):
    @abstractmethod
    def fit_partial(self, X: np.ndarray) -> None:
        ...

    @abstractmethod
    def score(self, X: np.ndarray) -> np.ndarray:
        ...

    @staticmethod
    def select_features(df: pd.DataFrame) -> np.ndarray:
        return df[["value1", "value2", "value3"]].to_numpy(dtype=float)


