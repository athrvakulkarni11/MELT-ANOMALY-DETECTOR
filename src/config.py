from dataclasses import dataclass
from typing import Optional


@dataclass
class Config:
    workdir: str = "./work"
    dataset_size_gb: float = 1.0
    chunk_rows: int = 1_000_000
    random_seed: int = 42

    # Detector settings
    iso_forest_trees: int = 200
    ocsvm_nu: float = 0.05
    ocsvm_kernel: str = "rbf"
    stats_z_threshold: float = 3.0
    ma_window: int = 50

    # LSTM Autoencoder
    lstm_window: int = 30
    lstm_hidden: int = 32
    lstm_layers: int = 1
    lstm_lr: float = 1e-3
    lstm_epochs: int = 2
    lstm_stride: int = 10
    lstm_score_batch_size: int = 256
    lstm_max_windows_per_chunk: int = 50000

    # Queue
    queue_batch_size: int = 5000

    # Training sampling to keep memory bounded
    training_fraction_per_chunk: float = 0.02

    # Provider
    llm_provider: Optional[str] = None  # "openai" or "bedrock"; None uses local heuristic
    llm_model: str = "gpt-4o-mini"
    llm_batch_size: int = 50


