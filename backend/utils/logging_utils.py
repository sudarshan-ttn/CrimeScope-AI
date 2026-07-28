"""CrimeScope AI – Logging utilities."""

from __future__ import annotations

import logging
import sys
from typing import Optional

from backend.config import get_config


_CONFIGURED = False


def setup_logging(level: Optional[str] = None) -> None:
    """Configure root logging once."""
    global _CONFIGURED
    if _CONFIGURED:
        return

    cfg = get_config()
    log_level = (level or cfg.logging.level).upper()
    logging.basicConfig(
        level=getattr(logging, log_level, logging.INFO),
        format=cfg.logging.format,
        handlers=[logging.StreamHandler(sys.stdout)],
        force=True,
    )
    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    """Return a named logger, ensuring logging is configured."""
    setup_logging()
    return logging.getLogger(name)
