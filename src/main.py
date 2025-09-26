import os
import time
import typer
import logging
from dotenv import load_dotenv
from rich import print
from .config import Config
from .data_gen import generate_synthetic_dataset
from .pipeline import run_pipeline
from .utils.io_chunks import ensure_dir
from .utils.logging import setup_logging, get_logger


load_dotenv()
setup_logging()
logger = get_logger(__name__)
app = typer.Typer(add_completion=False)


@app.command()
def generate(dataset_size_gb: float = 1.0, workdir: str = "./work"):
    ensure_dir(workdir)
    t0 = time.time()
    try:
        logger.info("Generating dataset", extra={"workdir": workdir, "gb": dataset_size_gb})
        path = generate_synthetic_dataset(workdir, dataset_size_gb, chunk_rows=1_000_000)
        dt = time.time() - t0
        logger.info("Generation complete", extra={"seconds": round(dt, 2), "path": path})
        print({"generated_path": path, "seconds": round(dt, 2)})
    except Exception:
        logger.exception("Failed to generate dataset", extra={"workdir": workdir, "gb": dataset_size_gb})
        raise


@app.command()
def run(dataset_size_gb: float = 1.0, workdir: str = "./work"):
    ensure_dir(workdir)
    t0 = time.time()
    dataset = os.path.join(workdir, "melt_data.csv")
    try:
        logger.info("Starting run", extra={"workdir": workdir, "gb": dataset_size_gb})
        if not os.path.exists(dataset):
            logger.warning("Dataset missing, generating", extra={"dataset": dataset})
            generate_synthetic_dataset(workdir, dataset_size_gb, chunk_rows=1_000_000)
        cfg = Config(workdir=workdir, dataset_size_gb=dataset_size_gb)
        metrics = run_pipeline(cfg)
        dt = time.time() - t0
        logger.info("Run complete", extra={"seconds": round(dt, 2), "metrics": metrics})
        print({"metrics": metrics, "seconds": round(dt, 2)})
    except Exception:
        logger.exception("Run failed", extra={"workdir": workdir})
        raise


@app.command()
def detect(workdir: str = "./work"):
    try:
        logger.info("Detect invoked", extra={"workdir": workdir})
        cfg = Config(workdir=workdir)
        metrics = run_pipeline(cfg)
        print({"metrics": metrics})
    except Exception:
        logger.exception("Detect failed", extra={"workdir": workdir})
        raise


@app.command()
def candidates(workdir: str = "./work"):
    try:
        logger.info("Candidates invoked", extra={"workdir": workdir})
        cfg = Config(workdir=workdir)
        metrics = run_pipeline(cfg)
        print({"metrics": metrics})
    except Exception:
        logger.exception("Candidates failed", extra={"workdir": workdir})
        raise


@app.command()
def evaluate(workdir: str = "./work"):
    try:
        logger.info("Evaluate invoked", extra={"workdir": workdir})
        cfg = Config(workdir=workdir)
        metrics = run_pipeline(cfg)
        print({"metrics": metrics})
    except Exception:
        logger.exception("Evaluate failed", extra={"workdir": workdir})
        raise


if __name__ == "__main__":
    app()


