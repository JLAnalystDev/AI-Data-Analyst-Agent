from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path


def configure_logging(log_dir: str | Path | None = None) -> logging.Logger:
    """Configure rotating application logs for operational visibility and troubleshooting."""
    base_dir = Path(log_dir) if log_dir is not None else Path(__file__).resolve().parent
    base_dir.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("ai_data_analyst")
    logger.setLevel(logging.INFO)
    logger.propagate = False

    if any(isinstance(handler, RotatingFileHandler) for handler in logger.handlers):
        return logger

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")

    app_handler = RotatingFileHandler(base_dir / "app.log", maxBytes=2 * 1024 * 1024, backupCount=5, encoding="utf-8")
    app_handler.setLevel(logging.INFO)
    app_handler.setFormatter(formatter)
    logger.addHandler(app_handler)

    error_handler = RotatingFileHandler(base_dir / "error.log", maxBytes=1 * 1024 * 1024, backupCount=5, encoding="utf-8")
    error_handler.setLevel(logging.ERROR)
    error_handler.setFormatter(formatter)
    logger.addHandler(error_handler)

    analysis_handler = RotatingFileHandler(base_dir / "analysis.log", maxBytes=2 * 1024 * 1024, backupCount=5, encoding="utf-8")
    analysis_handler.setLevel(logging.INFO)
    analysis_handler.setFormatter(formatter)
    logger.addHandler(analysis_handler)

    return logger


def get_logger(name: str | None = None) -> logging.Logger:
    configure_logging()
    return logging.getLogger("ai_data_analyst" if name is None else f"ai_data_analyst.{name}")
