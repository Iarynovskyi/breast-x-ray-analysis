"""Логування замість print: консоль + файл, завжди UTF-8.

На Windows консоль часто в cp1251/cp866, тому кирилиця або емодзі в print дають UnicodeEncodeError.
Тут консольний потік переводиться в UTF-8 з errors="replace", а файл пишеться в UTF-8.
"""

from __future__ import annotations

import io
import logging
import sys
from pathlib import Path

ROOT_LOGGER = "mediscan"
_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
_DATEFMT = "%Y-%m-%d %H:%M:%S"
_HANDLER_TAG = "_mediscan_handler"


def _utf8_stream(stream):
    """Повертає потік, який не падає на символах поза кодуванням консолі."""
    reconfigure = getattr(stream, "reconfigure", None)
    if callable(reconfigure):
        try:
            reconfigure(encoding="utf-8", errors="replace")
            return stream
        except (ValueError, io.UnsupportedOperation):
            pass
    buffer = getattr(stream, "buffer", None)
    if buffer is not None:
        return io.TextIOWrapper(buffer, encoding="utf-8", errors="replace", line_buffering=True)
    return stream


def setup_logging(
    level: str | int = "INFO",
    log_file: str | Path | None = None,
    console: bool = True,
) -> logging.Logger:
    """Налаштовує логер `mediscan`. Повторний виклик замінює наші хендлери, а не дублює їх."""
    logger = logging.getLogger(ROOT_LOGGER)
    logger.setLevel(level if isinstance(level, int) else level.upper())
    logger.propagate = False

    for h in list(logger.handlers):
        if getattr(h, _HANDLER_TAG, False):
            logger.removeHandler(h)
            h.close()

    formatter = logging.Formatter(_FORMAT, datefmt=_DATEFMT)
    if console:
        ch = logging.StreamHandler(_utf8_stream(sys.stderr))
        ch.setFormatter(formatter)
        setattr(ch, _HANDLER_TAG, True)
        logger.addHandler(ch)
    if log_file is not None:
        path = Path(log_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(path, encoding="utf-8")
        fh.setFormatter(formatter)
        setattr(fh, _HANDLER_TAG, True)
        logger.addHandler(fh)
    return logger


def get_logger(name: str | None = None) -> logging.Logger:
    """`get_logger(__name__)` у модулях пакета -> дочірній логер `mediscan.*`."""
    if not name or name == ROOT_LOGGER:
        return logging.getLogger(ROOT_LOGGER)
    if name.startswith(ROOT_LOGGER + "."):
        return logging.getLogger(name)
    return logging.getLogger(f"{ROOT_LOGGER}.{name}")
