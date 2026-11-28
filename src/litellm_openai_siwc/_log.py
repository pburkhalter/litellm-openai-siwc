"""Logging for the package: one logger, one stderr handler added by the entry points.

Nothing logged here may contain a token, an authorization URL with a token hint or a prompt.
"""

from __future__ import annotations

import logging
import os
import sys

LOGGER_NAME = "litellm_openai_siwc"
log = logging.getLogger(LOGGER_NAME)


def setup_logging() -> logging.Logger:
    """Attach a stderr handler once (level from OPENAI_SIWC_LOG_LEVEL, default INFO).

    Called by the provider, the server and the login CLI. A host application that configured this logger itself
    (a handler on ``litellm_openai_siwc``) keeps its own setup.
    """
    if not log.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s openai-siwc: %(message)s"))
        log.addHandler(handler)
        log.propagate = False
        name = os.environ.get("OPENAI_SIWC_LOG_LEVEL", "INFO").strip().upper()
        log.setLevel(logging.getLevelNamesMapping().get(name, logging.INFO))
    return log
