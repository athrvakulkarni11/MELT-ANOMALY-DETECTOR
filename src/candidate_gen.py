import os
import json
import time
import logging
from typing import List, Dict, Any
from .utils.types import CandidateRootCause, JSONDict
from .utils.logging import get_logger
from .config import Config
logger = get_logger(__name__)
try:
    from openai import OpenAI
except Exception:  # pragma: no cover
    OpenAI = None  # type: ignore

try:
    from groq import Groq
except Exception:  # pragma: no cover
    Groq = None  # type: ignore


def _heuristic_candidates(aggregates: List[JSONDict]) -> List[CandidateRootCause]:
    out: List[CandidateRootCause] = []
    for agg in aggregates:
        metric = max([(k, v) for k, v in agg["metrics"].items()], key=lambda kv: kv[1])[0]
        out.append(CandidateRootCause(
            time_window_start_ms=agg["window_start_ms"],
            time_window_end_ms=agg["window_end_ms"],
            service=agg["service"],
            region=agg["region"],
            suspected_metric=metric,
            confidence=min(0.95, 0.5 + agg["anomaly_ratio"]),
            contributing_factors=[f"endpoint_count={agg['endpoint_count']}"]
        ))
    return out


def _openai_client() -> Any:
    if OpenAI is None:
        return None
    if not os.getenv("OPENAI_API_KEY"):
        return None
    try:
        return OpenAI()
    except Exception:
        return None


def _openai_prompt_for_batch(batch: List[JSONDict]) -> List[Dict[str, Any]]:
    system = (
        "You are an SRE assistant generating candidate root causes based on MELT metadata only. "
        "Do not request raw logs. For each input, return a JSON object with fields: "
        "time_window_start_ms, time_window_end_ms, service, region, suspected_metric, confidence, contributing_factors (array of short strings)."
    )
    examples = [
        {
            "window_start_ms": 1700000000000,
            "window_end_ms": 1700000060000,
            "service": "payments",
            "region": "us-east-1",
            "endpoint_count": 1200,
            "anomaly_ratio": 0.42,
            "metrics": {"value1": 180.2, "value2": 0.12, "value3": 25.1},
        }
    ]
    content = {
        "task": "Generate candidate root causes for each aggregate using only provided metadata.",
        "schema": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "time_window_start_ms": {"type": "integer"},
                    "time_window_end_ms": {"type": "integer"},
                    "service": {"type": "string"},
                    "region": {"type": "string"},
                    "suspected_metric": {"type": "string", "enum": ["value1", "value2", "value3"]},
                    "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                    "contributing_factors": {"type": "array", "items": {"type": "string"}},
                },
                "required": [
                    "time_window_start_ms",
                    "time_window_end_ms",
                    "service",
                    "region",
                    "suspected_metric",
                    "confidence",
                    "contributing_factors",
                ],
                "additionalProperties": False,
            },
        },
        "examples": examples,
        "inputs": batch,
    }
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(content)},
    ]


def _parse_openai_json(s: str) -> List[Dict[str, Any]]:
    try:
        obj = json.loads(s)
        if isinstance(obj, list):
            return obj
        return [obj]
    except Exception:
        return []


def _generate_via_openai(aggregates: List[JSONDict], cfg: Config) -> List[CandidateRootCause]:
    client = _openai_client()
    if client is None:
        return _heuristic_candidates(aggregates)
    all_out: List[CandidateRootCause] = []
    for i in range(0, len(aggregates), cfg.llm_batch_size):
        batch = aggregates[i : i + cfg.llm_batch_size]
        msgs = _openai_prompt_for_batch(batch)
        tries = 0
        while tries < 3:
            tries += 1
            try:
                resp = client.chat.completions.create(
                    model=cfg.llm_model,
                    messages=msgs,
                    temperature=0.1,
                    response_format={"type": "json_object"} if cfg.llm_model.endswith("-mini") else None,
                )
                text = resp.choices[0].message.content or "[]"
                arr = _parse_openai_json(text)
                for item in arr:
                    all_out.append(
                        CandidateRootCause(
                            time_window_start_ms=int(item.get("time_window_start_ms")),
                            time_window_end_ms=int(item.get("time_window_end_ms")),
                            service=str(item.get("service")),
                            region=str(item.get("region")),
                            suspected_metric=str(item.get("suspected_metric")),
                            confidence=float(item.get("confidence", 0.5)),
                            contributing_factors=[str(x) for x in item.get("contributing_factors", [])],
                        )
                    )
                break
            except Exception as e:
                logger.exception("OpenAI batch failed", extra={"try": tries, "batch_start": i})
                time.sleep(1.0 * tries)
                if tries >= 3:
                    all_out.extend(_heuristic_candidates(batch))
    return all_out


def _generate_via_groq(aggregates: List[JSONDict], cfg: Config) -> List[CandidateRootCause]:
    if Groq is None or not os.getenv("GROQ_API_KEY"):
        return _heuristic_candidates(aggregates)
    all_out: List[CandidateRootCause] = []
    client = Groq()

    system = (
        "You are an SRE assistant generating candidate root causes based on MELT metadata only. "
        "Return a pure JSON array, no prose. Each item must contain: "
        "time_window_start_ms, time_window_end_ms, service, region, suspected_metric, confidence, contributing_factors."
    )
    for i in range(0, len(aggregates), cfg.llm_batch_size):
        batch = aggregates[i : i + cfg.llm_batch_size]
        user = json.dumps({
            "task": "Generate candidate root causes for each aggregate using only provided metadata.",
            "schema_hint": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "time_window_start_ms": {"type": "integer"},
                        "time_window_end_ms": {"type": "integer"},
                        "service": {"type": "string"},
                        "region": {"type": "string"},
                        "suspected_metric": {"type": "string", "enum": ["value1", "value2", "value3"]},
                        "confidence": {"type": "number"},
                        "contributing_factors": {"type": "array", "items": {"type": "string"}},
                    }
                }
            },
            "inputs": batch,
        })
        tries = 0
        while tries < 3:
            tries += 1
            try:
                resp = client.chat.completions.create(
                    model=os.getenv("GROQ_MODEL", "llama-3.1-70b-versatile"),
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                    temperature=0.1,
                )
                text = resp.choices[0].message.content or "[]"
                arr = _parse_openai_json(text)
                for item in arr:
                    all_out.append(
                        CandidateRootCause(
                            time_window_start_ms=int(item.get("time_window_start_ms")),
                            time_window_end_ms=int(item.get("time_window_end_ms")),
                            service=str(item.get("service")),
                            region=str(item.get("region")),
                            suspected_metric=str(item.get("suspected_metric")),
                            confidence=float(item.get("confidence", 0.5)),
                            contributing_factors=[str(x) for x in item.get("contributing_factors", [])],
                        )
                    )
                break
            except Exception:
                logger.exception("Groq batch failed", extra={"try": tries, "batch_start": i})
                time.sleep(1.0 * tries)
                if tries >= 3:
                    all_out.extend(_heuristic_candidates(batch))
    return all_out


def generate_candidates_from_metadata(aggregates: List[JSONDict], cfg: Config | None = None) -> List[CandidateRootCause]:
    cfg = cfg or Config()
    provider = cfg.llm_provider or os.getenv("LLM_PROVIDER")
    logger.info("Candidate generation provider decision", extra={"provider": provider})
    if provider == "openai" and os.getenv("OPENAI_API_KEY"):
        return _generate_via_openai(aggregates, cfg)
    if provider == "groq" and os.getenv("GROQ_API_KEY"):
        return _generate_via_groq(aggregates, cfg)
    logger.info("Falling back to heuristic candidates")
    return _heuristic_candidates(aggregates)


def candidates_to_json(cands: List[CandidateRootCause]) -> List[Dict[str, Any]]:
    return [
        {
            "time_window_start_ms": c.time_window_start_ms,
            "time_window_end_ms": c.time_window_end_ms,
            "service": c.service,
            "region": c.region,
            "suspected_metric": c.suspected_metric,
            "confidence": round(float(c.confidence), 4),
            "contributing_factors": c.contributing_factors,
        }
        for c in cands
    ]


