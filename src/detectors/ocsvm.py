import numpy as np
from sklearn.svm import OneClassSVM
from .base import AnomalyDetector
from ..utils.logging import get_logger


class OneClassSVMDetector(AnomalyDetector):
    def __init__(self, nu: float = 0.05, kernel: str = "rbf", gamma: str = "scale"):
        self.model = OneClassSVM(nu=nu, kernel=kernel, gamma=gamma)
        self._trained = False
        self._logger = get_logger(self.__class__.__name__)

    def fit_partial(self, X: np.ndarray) -> None:
        self._logger.debug("Fitting batch", extra={"rows": len(X)})
        self.model.fit(X)
        self._trained = True

    def score(self, X: np.ndarray) -> np.ndarray:
        if not self._trained:
            raise RuntimeError("OneClassSVMDetector must be trained before scoring")
        # decision_function: positive for inliers; invert for anomalies
        s = -self.model.decision_function(X)
        return s


