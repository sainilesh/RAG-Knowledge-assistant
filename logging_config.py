from __future__ import annotations

import json
import logging
from datetime import datetime
import os
import sys
import time
import uuid
from contextlib import contextmanager
from logging.handlers import RotatingFileHandler
from pathlib import Path


LOG_DIR = Path(os.getenv("RAG_LOG_DIR", "logs"))
LOG_LEVEL = os.getenv("RAG_LOG_LEVEL", "INFO").upper()
LOG_TO_FILE = os.getenv("RAG_LOG_TO_FILE", "true").lower() == "true"
MAX_BYTES = int(os.getenv("RAG_LOG_MAX_BYTES", str(10 * 1024 * 1024)))
BACKUP_COUNT = int(os.getenv("RAG_LOG_BACKUP_COUNT", "5"))
JSON_LOGS = os.getenv("RAG_JSON_LOGS", "false").lower() == "true"


class RequestContextFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = getattr(record, "request_id", get_request_id())
        return True


class CompactFormatter(logging.Formatter):
    def formatTime(self, record, datefmt=None):
        dt = datetime.fromtimestamp(record.created)

        if datefmt:
            return dt.strftime(datefmt)

        return dt.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]

    def format(self, record):
        timestamp = self.formatTime(record)

        request_id = getattr(record, "request_id", "-")

        return (
            f"{timestamp} "
            f"{record.levelname:<7} "
            f"[{request_id}] "
            f"{record.name}: "
            f"{record.getMessage()}"
        )


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "timestamp": self.formatTime(record, "%Y-%m-%dT%H:%M:%S%z"),
            "level": record.levelname,
            "logger": record.name,
            "request_id": getattr(record, "request_id", "-"),
            "message": record.getMessage(),
        }
        return json.dumps(payload, ensure_ascii=False, default=str)


class _RequestContext:
    request_id: str | None = None


_context = _RequestContext()


def get_request_id() -> str:
    return _context.request_id or "-"


def new_request_id() -> str:
    _context.request_id = uuid.uuid4().hex[:12]
    return _context.request_id


def set_request_id(request_id: str | None = None) -> str:
    _context.request_id = request_id or uuid.uuid4().hex[:12]
    return _context.request_id


def clear_request_id() -> None:
    _context.request_id = None


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)


def setup_logging() -> None:
    logger = logging.getLogger()
    if getattr(logger, "_rag_configured", False):
        return

    logger.setLevel(getattr(logging, LOG_LEVEL, logging.INFO))
    logger.handlers.clear()

    formatter = JsonFormatter() if JSON_LOGS else CompactFormatter()
    context_filter = RequestContextFilter()

    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(formatter)
    console.addFilter(context_filter)
    logger.addHandler(console)

    if LOG_TO_FILE:
        LOG_DIR.mkdir(parents=True, exist_ok=True)

        file_handler = RotatingFileHandler(
            LOG_DIR / "rag.log",
            maxBytes=MAX_BYTES,
            backupCount=BACKUP_COUNT,
            encoding="utf-8",
        )
        file_handler.setFormatter(formatter)
        file_handler.addFilter(context_filter)
        logger.addHandler(file_handler)

        performance_handler = RotatingFileHandler(
            LOG_DIR / "rag_performance.log",
            maxBytes=MAX_BYTES,
            backupCount=BACKUP_COUNT,
            encoding="utf-8",
        )
        performance_handler.setFormatter(formatter)
        performance_handler.addFilter(context_filter)
        performance_handler.addFilter(PerformanceFilter())
        logger.addHandler(performance_handler)

    logger._rag_configured = True


class PerformanceFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        return getattr(record, "performance", False) is True


@contextmanager
def timed_stage(logger: logging.Logger, stage: str, **fields):
    start = time.perf_counter()
    logger.info(
        "stage_start stage=%s%s",
        stage,
        _format_fields(fields),
    )
    try:
        yield
    except Exception:
        elapsed_ms = (time.perf_counter() - start) * 1000
        logger.exception(
            "stage_error stage=%s duration_ms=%.2f%s",
            stage,
            elapsed_ms,
            _format_fields(fields),
            extra={"performance": True},
        )
        raise
    else:
        elapsed_ms = (time.perf_counter() - start) * 1000
        logger.info(
            "stage_end stage=%s duration_ms=%.2f%s",
            stage,
            elapsed_ms,
            _format_fields(fields),
            extra={"performance": True},
        )


def log_metric(logger: logging.Logger, metric: str, **fields) -> None:
    logger.info(
        "metric=%s%s",
        metric,
        _format_fields(fields),
        extra={"performance": True},
    )


def _format_fields(fields: dict) -> str:
    if not fields:
        return ""
    return " " + " ".join(
        f"{key}={value!r}" for key, value in fields.items()
    )


setup_logging()
