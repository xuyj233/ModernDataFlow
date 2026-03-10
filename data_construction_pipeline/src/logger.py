# Copyright 2026 Bizcompass Team

"""Structured logging: JSON file output + colored console output."""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class _JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        entry: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for key in ("domain", "step", "paper", "duration_sec", "tokens", "error"):
            value = getattr(record, key, None)
            if value is not None:
                entry[key] = value
        if record.exc_info and record.exc_info[1]:
            entry["exception"] = self.formatException(record.exc_info)
        return json.dumps(entry, ensure_ascii=False)


class _ConsoleFormatter(logging.Formatter):
    COLORS = {
        "DEBUG": "\033[90m", "INFO": "\033[36m", "WARNING": "\033[33m",
        "ERROR": "\033[31m", "CRITICAL": "\033[41m",
    }
    RESET = "\033[0m"

    def format(self, record: logging.LogRecord) -> str:
        color = self.COLORS.get(record.levelname, "")
        parts: list[str] = []
        for attr in ("domain", "step", "paper"):
            val = getattr(record, attr, None)
            if val:
                parts.append(str(val))
        prefix = f"[{'/'.join(parts)}] " if parts else ""
        ts = datetime.now().strftime("%H:%M:%S")
        return f"{color}{ts} {record.levelname:<7}{self.RESET} {prefix}{record.getMessage()}"


def setup_logging(
    level: str = "INFO",
    log_dir: str | Path = "logs",
    structured: bool = True,
) -> None:
    """Initialize root logger with console and optional JSON file handlers."""
    root = logging.getLogger()
    root.setLevel(getattr(logging, level.upper(), logging.INFO))
    root.handlers.clear()

    console = logging.StreamHandler(sys.stderr)
    console.setFormatter(_ConsoleFormatter())
    root.addHandler(console)

    if structured:
        log_path = Path(log_dir)
        log_path.mkdir(parents=True, exist_ok=True)
        date_str = datetime.now().strftime("%Y-%m-%d")
        fh = logging.FileHandler(log_path / f"pipeline_{date_str}.jsonl", encoding="utf-8")
        fh.setFormatter(_JsonFormatter())
        root.addHandler(fh)


def get_logger(step: str, domain: str = "") -> logging.LoggerAdapter:
    """Get a logger adapter pre-bound with step and domain context."""
    base = logging.getLogger(f"pipeline.{step}")
    return logging.LoggerAdapter(base, {"step": step, "domain": domain})
