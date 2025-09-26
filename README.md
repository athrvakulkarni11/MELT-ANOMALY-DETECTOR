MELT Anomaly Detection & Candidate Generation Service

Overview

This project implements an end-to-end pipeline to:
- Generate synthetic MELT data (metrics, logs, traces, events) with ground-truth anomaly labels
- Detect anomalies using four methods: IsolationForest, One-Class SVM, LSTM Autoencoder, and statistical thresholds (z-score/moving average)
- Simulate event flow through a FIFO queue
- Generate candidate root causes using metadata-only prompts to an LLM provider (OpenAI/Bedrock) with a safe local fallback
- Evaluate precision/recall and surface monitoring metrics

Key Requirements Satisfied

- Synthetic-only data, up to 1GB handled via chunked I/O and streaming
- Four detectors as required, with unified scoring interface
- Queue simulator (FIFO semantics) to emulate SQS FIFO
- LLM integration only on metadata (never raw log contents), with JSON-parsed output
- Dockerized service that completes in < 5 minutes locally for the default 1GB synthetic dataset

Quick Start

1) Build Docker image

```bash
docker build -t melt-anomaly-service .
```

2) Run end-to-end pipeline (generate 1GB data, detect, queue, candidate gen, evaluate)

```bash
docker run --rm -e OPENAI_API_KEY -v %cd%:/app -w /app melt-anomaly-service \
  python -m src.main run --dataset_size_gb 1 --workdir /app/work
```

Notes for Windows PowerShell users:
- Replace %cd% with ${PWD} if needed.

Project Layout

```
src/
  main.py                # CLI entrypoint
  config.py              # Default config and CLI parsing helpers
  pipeline.py            # Orchestrates generation -> detection -> queue -> candidate gen -> eval
  data_gen.py            # Synthetic MELT generator with labels
  queue_sim.py           # FIFO queue simulator (SQS-like semantics)
  candidate_gen.py       # LLM integration (metadata-only) + local heuristic fallback
  evaluate.py            # Precision/recall, reports
  monitor.py             # Throughput + memory metrics
  utils/
    io_chunks.py         # Chunked I/O utilities
    types.py             # Typed dataclasses and schemas
  detectors/
    base.py              # Common detector interface
    iso_forest.py        # IsolationForest detector
    ocsvm.py             # One-Class SVM detector
    lstm_autoencoder.py  # LSTM Autoencoder detector
    stats.py             # Z-score / moving average detector
```

.env usage

Create a `.env` file at the project root to configure LLM behavior:

```
LLM_PROVIDER=openai
OPENAI_API_KEY=sk-your-key
# Optional model override
LLM_MODEL=gpt-4o-mini
```

The application loads `.env` automatically at startup.

Data Model

Each generated record includes minimal fields to represent MELT signals and metadata:
- timestamp, service, endpoint, region, signal_type (metric/log/trace/event)
- value fields (e.g., latency, error_rate, span_count), and a label is_anomaly
- No raw log text is ever sent to the LLM; only summarized metadata (counts, rates, services, regions, time windows)

Performance Notes

- The pipeline processes data in chunks to bound memory usage
- Detectors that do not support partial_fit are trained on random samples per chunk and ensemble their scores
- LSTM autoencoder uses a compact architecture and windowed sequences to remain fast
- For 1GB default synthetic data, the pipeline targets <5 minutes on a modern laptop; you can reduce dataset_size_gb for slower machines

Evaluation

- Computes precision, recall, F1 vs ground-truth labels produced by the generator
- Outputs summary metrics to stdout and a JSON report under the work directory

LLM Providers

- OpenAI: set OPENAI_API_KEY in the environment to enable; otherwise the local heuristic is used
- Bedrock: set AWS credentials and provider variables as appropriate (integration surface is stubbed for easy extension)

Commands
docker run --rm -e OPENAI_API_KEY -v %cd%:/app -w /app melt-anomaly-service \ python -m src.main run --dataset_size_gb 1 --workdir /app/work

```bash
# End-to-end run (default 1GB)
python -m src.main run --dataset_size_gb 1 --workdir ./work

# Just generate synthetic data
python -m src.main generate --dataset_size_gb 1 --workdir ./work

# Run detectors on existing data (expects generated chunks in workdir)
python -m src.main detect --workdir ./work

# Candidate generation on detector outputs
python -m src.main candidates --workdir ./work

# Evaluation
python -m src.main evaluate --workdir ./work
```

Configuration

See `src/config.py` for tunables such as chunk size, sampling rate for training, model hyperparameters, and queue batch sizes.

License

For assessment purposes only.


