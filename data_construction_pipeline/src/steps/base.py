# Copyright 2026 Bizcompass Team

"""Abstract base class for all pipeline steps.

Provides shared infrastructure: prompt loading, LLM client, batch execution
with concurrency, progress tracking, and structured logging.
"""

from __future__ import annotations

import json
import threading
import time
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.config import PipelineConfig, StepConfig
from src.llm_client import LLMClient
from src.logger import get_logger


class BaseStep(ABC):
    """Base class for a single pipeline step.

    Subclasses define ``step_id``, ``step_name``, ``depends_on``
    and implement ``process_paper()``.
    """

    step_id: str = ""
    step_name: str = ""
    depends_on: list[str] = []

    @property
    def step_number(self) -> int:
        return int(self.step_id.lstrip("s"))

    def __init__(self, config: PipelineConfig, domain: str) -> None:
        self.config = config
        self.domain = domain
        self.logger = get_logger(self.step_id, domain)

        step_cfg_key = self._resolve_step_config_key()
        self.step_config: StepConfig = config.get_step(step_cfg_key)

        domain_cfg = config.get_domain(domain)
        self.llm = LLMClient(
            api_key=domain_cfg.api_key,
            base_url=config.llm.base_url,
            model=config.llm.default_model,
            max_retries=config.llm.default_max_retries,
            retry_delay=config.llm.default_retry_delay,
        )
        self._progress_lock = threading.Lock()

    # -- Abstract interface --------------------------------------------------

    @abstractmethod
    def process_paper(
        self, paper_name: str, input_data: Any, step1_md: str | None = None,
    ) -> Any:
        """Process a single paper and return the step output."""
        ...

    # -- Prompt handling -----------------------------------------------------

    def load_prompt_template(self) -> str:
        """Load prompt template and inject domain-specific variables."""
        prompt_path = Path(self.step_config.prompt_file)
        if not prompt_path.exists():
            raise FileNotFoundError(
                f"Prompt template not found: {prompt_path} "
                f"(step={self.step_id}, domain={self.domain})"
            )
        template = prompt_path.read_text(encoding="utf-8")
        domain_cfg = self.config.get_domain(self.domain)
        for key, value in domain_cfg.prompt_vars.items():
            template = template.replace(f"{{{key}}}", str(value))
        return template

    # -- I/O helpers ---------------------------------------------------------

    def input_dir(self) -> Path:
        if not self.depends_on:
            return self.config.data_path(self.domain, self.config.data.raw_subdir)
        prev = int(self.depends_on[0].lstrip("s"))
        return self.config.data_path(self.domain, f"{self.config.data.intermediate_subdir}/part{prev}")

    def output_dir(self) -> Path:
        if self.step_id == "s8":
            return self.config.data_path(self.domain, self.config.data.sft_subdir)
        return self.config.data_path(
            self.domain, f"{self.config.data.intermediate_subdir}/part{self.step_number}"
        )

    def step1_dir(self) -> Path:
        return self.config.data_path(self.domain, f"{self.config.data.intermediate_subdir}/part1")

    def output_path(self, paper_name: str) -> Path:
        n = self.step_number
        ext = "md" if n == 1 else ("jsonl" if n <= 5 else "json")
        return self.output_dir() / f"{paper_name}_s{n}.{ext}"

    # -- Progress tracking ---------------------------------------------------

    def _progress_path(self) -> Path:
        return self.config.data_path(self.domain) / "progress.json"

    def _load_progress(self) -> dict[str, Any]:
        path = self._progress_path()
        if not path.exists():
            return {}
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return {}

    def _update_progress(self, paper_name: str, status: str, duration: float) -> None:
        with self._progress_lock:
            progress = self._load_progress()
            progress.setdefault(paper_name, {})[self.step_id] = {
                "status": status,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "duration_sec": round(duration, 2),
            }
            path = self._progress_path()
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("w", encoding="utf-8") as f:
                json.dump(progress, f, ensure_ascii=False, indent=2)

    def _is_done_in_progress(self, paper_name: str) -> bool:
        progress = self._load_progress()
        entry = progress.get(paper_name, {}).get(self.step_id, {})
        return entry.get("status") == "done" and self.output_path(paper_name).exists()

    # -- Batch execution -----------------------------------------------------

    def run_all_papers(
        self, resume: bool = False, paper_filter: list[str] | None = None,
    ) -> dict[str, bool]:
        """Run this step for every paper in the domain."""
        self.output_dir().mkdir(parents=True, exist_ok=True)
        paper_names = self._discover_papers()
        if paper_filter is not None:
            filter_set = set(paper_filter)
            paper_names = [p for p in paper_names if p in filter_set]
        if not paper_names:
            self.logger.warning("No papers found in %s", self.input_dir())
            return {}

        self.logger.info("Starting %s for %d papers (domain=%s, resume=%s)",
                         self.step_name, len(paper_names), self.domain, resume)

        max_workers = self.config.llm.max_workers
        if max_workers > 1 and len(paper_names) > 1:
            results = self._run_concurrent(paper_names, resume, max_workers)
        else:
            results = self._run_sequential(paper_names, resume)

        ok = sum(1 for v in results.values() if v)
        fail = sum(1 for v in results.values() if not v)
        self.logger.info("%s complete: %d succeeded, %d failed (domain=%s)",
                         self.step_name, ok, fail, self.domain)
        return results

    def _run_sequential(self, paper_names: list[str], resume: bool) -> dict[str, bool]:
        results: dict[str, bool] = {}
        total = len(paper_names)
        for i, name in enumerate(paper_names, 1):
            results[name] = self._process_one(name, i, total, resume)
        return results

    def _run_concurrent(
        self, paper_names: list[str], resume: bool, max_workers: int,
    ) -> dict[str, bool]:
        self.logger.info("Running with %d concurrent workers", max_workers)
        results: dict[str, bool] = {}
        total = len(paper_names)
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = {
                pool.submit(self._process_one, name, idx, total, resume): name
                for idx, name in enumerate(paper_names, 1)
            }
            for fut in as_completed(futs):
                name = futs[fut]
                try:
                    results[name] = fut.result()
                except Exception as exc:
                    self.logger.error("Unexpected error for '%s': %s", name, str(exc))
                    results[name] = False
        return results

    def _process_one(self, paper_name: str, idx: int, total: int, resume: bool) -> bool:
        out_path = self.output_path(paper_name)
        if resume and (out_path.exists() or self._is_done_in_progress(paper_name)):
            self.logger.info("[%d/%d] Skipping '%s' (already done)", idx, total, paper_name)
            return True

        self.logger.info("[%d/%d] Processing '%s'", idx, total, paper_name,
                         extra={"paper": paper_name})
        t0 = time.perf_counter()
        try:
            input_data = self._load_input(paper_name)
            step1_md = self._load_step1_md(paper_name)
            output = self.process_paper(paper_name, input_data, step1_md)
            self._save_output(paper_name, output)
            elapsed = time.perf_counter() - t0
            self.logger.info("[%d/%d] OK '%s' (%.1fs)", idx, total, paper_name, elapsed,
                             extra={"paper": paper_name, "duration_sec": round(elapsed, 2)})
            self._update_progress(paper_name, "done", elapsed)
            return True
        except Exception as exc:
            elapsed = time.perf_counter() - t0
            self.logger.error("[%d/%d] FAILED '%s' (%.1fs): %s",
                              idx, total, paper_name, elapsed, str(exc),
                              extra={"paper": paper_name, "error": str(exc)}, exc_info=True)
            self._update_progress(paper_name, "failed", elapsed)
            return False

    # -- Private helpers -----------------------------------------------------

    def _resolve_step_config_key(self) -> str:
        if self.step_id in self.config.steps:
            return self.step_id
        for key in self.config.steps:
            if key.startswith(self.step_id):
                return key
        raise KeyError(f"No config entry for step '{self.step_id}'. "
                       f"Available: {', '.join(self.config.steps)}")

    def _discover_papers(self) -> list[str]:
        input_path = self.input_dir()
        if not input_path.exists():
            return []
        if self.step_id == "s1":
            return [f.stem for f in sorted(input_path.glob("*.md"))]
        prev_num = int(self.depends_on[0].lstrip("s"))
        files: list[Path] = []
        for ext in ("jsonl", "json", "md"):
            files.extend(input_path.glob(f"*_s{prev_num}.{ext}"))
        suffix = f"_s{prev_num}"
        return [f.stem[: -len(suffix)] for f in sorted(files) if f.stem.endswith(suffix)]

    def _load_input(self, paper_name: str) -> Any:
        if self.step_id == "s1":
            return (self.input_dir() / f"{paper_name}.md").read_text(encoding="utf-8")
        prev_num = int(self.depends_on[0].lstrip("s"))
        for ext in ("jsonl", "json", "md"):
            candidate = self.input_dir() / f"{paper_name}_s{prev_num}.{ext}"
            if candidate.exists():
                content = candidate.read_text(encoding="utf-8")
                if ext == "json":
                    return json.loads(content)
                return content
        raise FileNotFoundError(f"No input for '{paper_name}' in {self.input_dir()}")

    def _load_step1_md(self, paper_name: str) -> str | None:
        if self.step_id in ("s1", "s2"):
            if self.step_id == "s2":
                p = self.input_dir() / f"{paper_name}_s1.md"
                return p.read_text(encoding="utf-8") if p.exists() else None
            return None
        p = self.step1_dir() / f"{paper_name}_s1.md"
        if p.exists():
            return p.read_text(encoding="utf-8")
        self.logger.warning("S1 companion file not found: %s", p)
        return None

    def _save_output(self, paper_name: str, output: Any) -> None:
        out_path = self.output_path(paper_name)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(output, str):
            out_path.write_text(output, encoding="utf-8")
        elif isinstance(output, list):
            with out_path.open("w", encoding="utf-8") as f:
                for item in output:
                    f.write(json.dumps(item, ensure_ascii=False) + "\n")
        elif isinstance(output, dict):
            with out_path.open("w", encoding="utf-8") as f:
                json.dump(output, f, ensure_ascii=False, indent=2)
        else:
            raise TypeError(f"Unsupported output type {type(output).__name__} for {self.step_id}")
