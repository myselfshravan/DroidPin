"""Centralized logging configuration.

Call :func:`setup_logging` once from the application entry points (CLI and the
Streamlit app). Library modules should only do ``logger = logging.getLogger(__name__)``
and never call ``logging.basicConfig`` themselves.
"""

from __future__ import annotations

import logging
import sys

_CONFIGURED = False


def setup_logging(level: str | int = "INFO") -> logging.Logger:
    """Configure root logging exactly once.

    Args:
        level: Logging level name (``"DEBUG"``, ``"INFO"``, ...) or numeric value.

    Returns:
        The application logger (``droid_pin``).
    """
    global _CONFIGURED

    if not _CONFIGURED:
        logging.basicConfig(
            level=level,
            format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
            stream=sys.stderr,
        )
        _CONFIGURED = True
    else:
        logging.getLogger().setLevel(level)

    return logging.getLogger("droid_pin")
