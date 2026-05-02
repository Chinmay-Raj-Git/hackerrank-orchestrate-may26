"""
logger.py — Structured reasoning logger for the triage pipeline.

Writes per-ticket reasoning traces to logs/triage_reasoning.log
so every decision is fully auditable.
"""

import logging
import os
from datetime import datetime

LOG_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "logs")
LOG_FILE = os.path.join(LOG_DIR, "triage_reasoning.log")


def get_logger(name: str = "triage") -> logging.Logger:
    """Return a configured logger. Safe to call multiple times — same instance returned."""
    os.makedirs(LOG_DIR, exist_ok=True)

    logger = logging.getLogger(name)
    if logger.handlers:
        return logger  # already configured

    logger.setLevel(logging.DEBUG)

    # File handler — full detail
    fh = logging.FileHandler(LOG_FILE, encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(
        logging.Formatter(
            fmt="%(asctime)s [%(levelname)s] %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )

    # Console handler — INFO and above only
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(logging.Formatter("%(levelname)s | %(message)s"))

    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger


def log_ticket_reasoning(
    logger: logging.Logger,
    ticket_id: str,
    product: str,
    product_area: str,
    request_type: str,
    status: str,
    confidence: float,
    snippets: list,
) -> None:
    """Write a structured reasoning block for one ticket."""
    sep = "-" * 60
    logger.debug(sep)
    logger.debug(f"TICKET  : {ticket_id}")
    logger.debug(f"PRODUCT : {product}")
    logger.debug(f"AREA    : {product_area}")
    logger.debug(f"TYPE    : {request_type}")
    logger.debug(f"STATUS  : {status}")
    logger.debug(f"CONF    : {confidence:.2f}")
    logger.debug(f"SNIPPETS: {len(snippets)} retrieved")
    for i, s in enumerate(snippets[:2], 1):
        preview = s[:120].replace("\n", " ")
        logger.debug(f"  [{i}] {preview}…")
    logger.debug(sep)
