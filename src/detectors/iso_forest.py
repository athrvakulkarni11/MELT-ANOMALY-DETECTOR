import numpy as np
from sklearn.ensemble import IsolationForest
from .base import AnomalyDetector
from ..utils.logging import get_logger


class IsolationForestDetector(AnomalyDetector):
    def __init__(self, n_estimators: int = 200, random_state: int = 42):
        self.model = IsolationForest(
            n_estimators=n_estimators, contamination="auto", random_state=random_state
        )
        self._trained = False
        self._logger = get_logger(self.__class__.__name__)

    def fit_partial(self, X: np.ndarray) -> None:
        # Full fit; call multiple times with sampled batches
        self._logger.debug("Fitting batch", extra={"rows": len(X)})
        self.model.fit(X)
        self._trained = True

    def score(self, X: np.ndarray) -> np.ndarray:
        if not self._trained:
            raise RuntimeError("IsolationForestDetector must be trained before scoring")
        # Higher score = more anomalous, invert decision_function
        s = -self.model.decision_function(X)
        return s


