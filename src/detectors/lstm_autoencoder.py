import numpy as np
import torch
from torch import nn
from typing import Optional
from .base import AnomalyDetector
from ..utils.logging import get_logger


class LSTMAutoencoderModel(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, num_layers: int):
        super().__init__()
        self.encoder = nn.LSTM(input_size, hidden_size, num_layers=num_layers, batch_first=True)
        self.decoder = nn.LSTM(hidden_size, input_size, num_layers=num_layers, batch_first=True)

    def forward(self, x):
        z, _ = self.encoder(x)
        y, _ = self.decoder(z)
        return y


class LSTMAutoencoderDetector(AnomalyDetector):
    def __init__(self, window: int = 30, hidden: int = 32, layers: int = 1, lr: float = 1e-3, epochs: int = 2, stride: int = 10, score_batch_size: int = 256, max_windows_per_chunk: int = 50_000):
        self.window = window
        self.model = LSTMAutoencoderModel(input_size=3, hidden_size=hidden, num_layers=layers)
        self.lr = lr
        self.epochs = epochs
        self.stride = max(1, stride)
        self.score_batch_size = max(16, score_batch_size)
        self.max_windows_per_chunk = max_windows_per_chunk
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self._trained = False
        self._logger = get_logger(self.__class__.__name__)

    def _iter_windows(self, X: np.ndarray):
        w = self.window
        s = self.stride
        if len(X) < w:
            return
        count = 0
        for i in range(0, len(X) - w + 1, s):
            yield X[i:i+w]
            count += 1
            if self.max_windows_per_chunk and count >= self.max_windows_per_chunk:
                break

    def fit_partial(self, X: np.ndarray) -> None:
        # Stream windows in small batches to limit memory
        windows_list = list(self._iter_windows(X))
        if len(windows_list) == 0:
            return
        self._logger.debug("Training windows", extra={"windows": len(windows_list)})
        ds = torch.tensor(np.stack(windows_list, axis=0), dtype=torch.float32, device=self.device)
        opt = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        loss_fn = nn.MSELoss()
        self.model.train()
        for _ in range(self.epochs):
            for i in range(0, len(ds), 128):
                batch = ds[i:i+128]
                opt.zero_grad()
                recon = self.model(batch)
                loss = loss_fn(recon, batch)
                loss.backward()
                opt.step()
        self._trained = True

    def score(self, X: np.ndarray) -> np.ndarray:
        if not self._trained:
            raise RuntimeError("LSTMAutoencoderDetector must be trained before scoring")
        # Iterate windows in batches to avoid holding all windows in memory
        w = self.window
        s = self.stride
        if len(X) < w:
            return np.zeros(len(X))
        scores = np.zeros(len(X))
        self.model.eval()
        batch_buf = []
        idx_buf = []
        with torch.no_grad():
            for i in range(0, len(X) - w + 1, s):
                batch_buf.append(X[i:i+w])
                idx_buf.append(i)
                if len(batch_buf) >= self.score_batch_size:
                    ds = torch.tensor(np.stack(batch_buf, axis=0), dtype=torch.float32, device=self.device)
                    recon = self.model(ds)
                    err = ((recon - ds) ** 2).mean(dim=(1, 2)).detach().cpu().numpy()
                    for j, e in zip(idx_buf, err):
                        scores[j:j+w] = np.maximum(scores[j:j+w], e)
                    batch_buf.clear()
                    idx_buf.clear()
            if batch_buf:
                ds = torch.tensor(np.stack(batch_buf, axis=0), dtype=torch.float32, device=self.device)
                recon = self.model(ds)
                err = ((recon - ds) ** 2).mean(dim=(1, 2)).detach().cpu().numpy()
                for j, e in zip(idx_buf, err):
                    scores[j:j+w] = np.maximum(scores[j:j+w], e)
        return scores


