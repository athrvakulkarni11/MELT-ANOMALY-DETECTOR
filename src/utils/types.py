from dataclasses import dataclass
from typing import Literal, Dict, Any, List


SignalType = Literal["metric", "log", "trace", "event"]


@dataclass
class MeltRecord:
    timestamp_ms: int
    service: str
    endpoint: str
    region: str
    signal_type: SignalType
    value1: float
    value2: float
    value3: float
    is_anomaly: int


@dataclass
class CandidateRootCause:
    time_window_start_ms: int
    time_window_end_ms: int
    service: str
    region: str
    suspected_metric: str
    confidence: float
    contributing_factors: List[str]


JSONDict = Dict[str, Any]


