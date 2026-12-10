"""Central logging configuration (console + optional rotating log file)."""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
_ROOT_NAME = "conveyor"
_configured = False


def setup_logging(level: str | int = "INFO", log_dir: str | Path | None = None,
                  filename: str = "conveyor_monitor.log") -> logging.Logger:
    """Configure the package logger once and return it.

    Args:
        level: Logging level name or number.
        log_dir: Directory for a rotating log file; ``None`` logs to the console only.
        filename: Log file name inside ``log_dir``.
    """
    global _configured
    logger = logging.getLogger(_ROOT_NAME)
    logger.setLevel(level if isinstance(level, int) else level.upper())
    if _configured:
        return logger

    formatter = logging.Formatter(_FORMAT, datefmt="%H:%M:%S")
    console = logging.StreamHandler()
    console.setFormatter(formatter)
    logger.addHandler(console)

    if log_dir is not None:
        path = Path(log_dir)
        path.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(path / filename, maxBytes=5_000_000, backupCount=3,
                                           encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    logger.propagate = False
    _configured = True
    return logger


def get_logger(name: str) -> logging.Logger:
    """Return a child logger of the package logger (e.g. ``get_logger(__name__)``)."""
    short = name.split(".")[-1] if name.startswith("src.") else name
    return logging.getLogger(f"{_ROOT_NAME}.{short}")
