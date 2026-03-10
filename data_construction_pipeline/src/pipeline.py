# Copyright 2026 Bizcompass Team

"""Pipeline orchestrator: step registry, execution, dry-run, status."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from src.config import PipelineConfig, load_config
from src.logger import get_logger, setup_logging
from src.steps.base import BaseStep
from src.steps.s1_preprocess import S1Preprocess
from src.steps.s2_editor import S2Editor
from src.steps.s3_query_gen import S3QueryGen
from src.steps.s4_retriever import S4Retriever
from src.steps.s5_refiner import S5Refiner
from src.steps.s6_merger import S6Merger
from src.steps.s7_converter import S7Converter
from src.steps.s8_sft_formatter import S8SFTFormatter

# Step registry: canonical execution order (s1 -> s8).
STEP_REGISTRY: list[tuple[str, type[BaseStep]]] = [
    ("s1", S1Preprocess),
    ("s2", S2Editor),
    ("s3", S3QueryGen),
    ("s4", S4Retriever),
    ("s5", S5Refiner),
    ("s6", S6Merger),
    ("s7", S7Converter),
    ("s8", S8SFTFormatter),
]
_VALID_STEP_IDS: set[str] = {sid for sid, _ in STEP_REGISTRY}


class Pipeline:
    """Top-level pipeline orchestrator."""

    def __init__(self, config_path: str | Path) -> None:
        self.config: PipelineConfig = load_config(config_path)
        setup_logging(
            level=self.config.logging.level,
            log_dir=self.config.logging.log_dir,
            structured=self.config.logging.structured,
        )
        self.logger = get_logger("pipeline")

    def run(
        self,
        domains: list[str] | None = None,
        steps: list[str] | None = None,
        papers: list[str] | None = None,
        resume: bool = False,
    ) -> dict[str, dict[str, dict[str, bool]]]:
        """Execute the pipeline.

        Args:
            domains: Domains to process. Defaults to all enabled domains.
            steps: Step IDs to execute (e.g. ``["s5", "s6", "s7"]``).
                Defaults to all steps (s1-s8).  Steps are always
                executed in canonical order regardless of input order.
            papers: Paper name stems to process.  Defaults to all papers
                found in the input directory for each step.
            resume: If ``True``, skip papers whose output already exists.

        Returns:
            Nested dict: ``{domain: {step_id: {paper: success_bool}}}``.
        """
        target_domains = self._resolve_domains(domains)
        target_steps = self._resolve_steps(steps)

        step_ids = [sid for sid, _ in target_steps]
        self.logger.info(
            "Pipeline starting: domains=%s, steps=%s, resume=%s",
            target_domains,
            step_ids,
            resume,
        )

        all_results: dict[str, dict[str, dict[str, bool]]] = {}

        for domain in target_domains:
            self.logger.info("--- Domain: %s ---", domain)
            domain_results = self._run_domain(
                domain, target_steps, papers, resume
            )
            all_results[domain] = domain_results

        self.logger.info("Pipeline finished.")
        return all_results

    def dry_run(
        self,
        domains: list[str] | None = None,
        steps: list[str] | None = None,
    ) -> None:
        """Validate configuration and data availability without LLM calls.

        Prints a summary of what would be executed, including config
        validation, data directory checks, paper counts, and prompt
        file availability.

        Args:
            domains: Domains to check.  Defaults to all enabled domains.
            steps: Steps to check.  Defaults to all steps.
        """
        target_domains = self._resolve_domains(domains)
        target_steps = self._resolve_steps(steps)

        print("=" * 60)
        print("DRY RUN — Validating configuration and data")
        print("=" * 60)

        # Global config.
        print(f"\nConfig loaded: OK")
        print(f"  LLM model:    {self.config.llm.default_model}")
        print(f"  LLM base_url: {self.config.llm.base_url}")
        print(f"  Max retries:  {self.config.llm.default_max_retries}")
        print(f"  Domains:      {len(self.config.domains)} defined, "
              f"{len(target_domains)} selected")
        print(f"  Steps:        {[s for s, _ in target_steps]}")
        print(f"  SFT formats:  {self.config.sft.formats}")
        print(f"  Train/val:    {self.config.sft.train_val_split}")

        # Check prompt files.
        print("\nPrompt files:")
        all_prompts_ok = True
        for step_id, step_cls in target_steps:
            cfg_key = self._find_step_config_key(step_id)
            if cfg_key is None:
                print(f"  [{step_id}] WARNING: no config entry found")
                all_prompts_ok = False
                continue
            step_cfg = self.config.get_step(cfg_key)
            prompt_path = Path(step_cfg.prompt_file)
            exists = prompt_path.exists()
            status = "OK" if exists else "MISSING"
            print(f"  [{step_id}] {prompt_path} ... {status}")
            if not exists:
                all_prompts_ok = False

        # Per-domain checks.
        for domain in target_domains:
            print(f"\nDomain: {domain}")
            domain_cfg = self.config.get_domain(domain)
            print(f"  enabled:      {domain_cfg.enabled}")
            print(f"  data_dir:     {domain_cfg.data_dir}")

            # Check data directories.
            raw_dir = self.config.data_path(domain, self.config.data.raw_subdir)
            print(f"  raw dir:      {raw_dir} "
                  f"(exists: {'YES' if raw_dir.exists() else 'NO'})")

            if raw_dir.exists():
                raw_papers = sorted(f.stem for f in raw_dir.glob("*.md"))
                print(f"  raw papers:   {len(raw_papers)}")
                for p in raw_papers[:5]:
                    print(f"    - {p}")
                if len(raw_papers) > 5:
                    print(f"    ... and {len(raw_papers) - 5} more")
            else:
                print("  raw papers:   (directory not found)")

            # Check intermediate outputs.
            for step_id, step_cls in target_steps:
                if step_id == "s1":
                    continue  # S1 reads from raw, not intermediate
                prev_num = int(step_cls.depends_on[0].lstrip("s"))
                inter_dir = self.config.data_path(
                    domain,
                    f"{self.config.data.intermediate_subdir}/part{prev_num}",
                )
                if inter_dir.exists():
                    count = sum(1 for _ in inter_dir.iterdir())
                    print(f"  part{prev_num}/ input: {count} files")
                else:
                    print(f"  part{prev_num}/ input: (not yet generated)")

            # SFT output check.
            sft_dir = self.config.data_path(domain, self.config.data.sft_subdir)
            if sft_dir.exists():
                sft_files = sorted(f.name for f in sft_dir.iterdir())
                print(f"  sft/ output:  {len(sft_files)} files "
                      f"({', '.join(sft_files[:3])}...)")
            else:
                print(f"  sft/ output:  (not yet generated)")

        print("\n" + "=" * 60)
        if all_prompts_ok:
            print("RESULT: All checks passed. Ready to run.")
        else:
            print("RESULT: Some prompt files are missing. Fix before running.")
        print("=" * 60)

    def show_status(self, domains: list[str] | None = None) -> None:
        """Display current pipeline progress for each domain.

        Uses both file-system scanning and ``progress.json`` to give a
        comprehensive view of done/failed papers per step.

        Args:
            domains: Domains to show status for.  Defaults to all enabled.
        """
        target_domains = self._resolve_domains(domains)

        print("=" * 60)
        print("PIPELINE STATUS")
        print("=" * 60)

        for domain in target_domains:
            print(f"\nDomain: {domain}")
            print("-" * 40)

            # Count raw papers as baseline.
            raw_dir = self.config.data_path(
                domain, self.config.data.raw_subdir
            )
            if raw_dir.exists():
                raw_count = len(list(raw_dir.glob("*.md")))
            else:
                raw_count = 0
                print("  (raw directory not found)")
                continue

            print(f"  Raw papers: {raw_count}")

            # Load progress.json for this domain.
            progress_path = self.config.data_path(domain) / "progress.json"
            progress: dict[str, Any] = {}
            if progress_path.exists():
                try:
                    progress = json.loads(
                        progress_path.read_text(encoding="utf-8")
                    )
                except (json.JSONDecodeError, OSError):
                    pass

            # Check each step's output.
            for step_id, step_cls in STEP_REGISTRY:
                if step_id == "s8":
                    sft_dir = self.config.data_path(
                        domain, self.config.data.sft_subdir
                    )
                    if sft_dir.exists() and (sft_dir / "stats.json").exists():
                        try:
                            stats = json.loads(
                                (sft_dir / "stats.json").read_text(
                                    encoding="utf-8"
                                )
                            )
                            total = stats.get("total_samples", 0)
                            train = stats.get("train_samples", 0)
                            val = stats.get("val_samples", 0)
                            print(
                                f"  S8 SFT Formatter:  DONE "
                                f"({total} samples: {train} train + {val} val)"
                            )
                        except (json.JSONDecodeError, OSError):
                            print(f"  S8 SFT Formatter:  stats.json unreadable")
                    else:
                        print(f"  S8 SFT Formatter:  Not started")
                    continue

                # S1-S7: count per-paper output files + progress data.
                step_num = int(step_id.lstrip("s"))
                if step_num == 1:
                    ext_pattern = f"*_s{step_num}.md"
                elif step_num <= 5:
                    ext_pattern = f"*_s{step_num}.jsonl"
                else:
                    ext_pattern = f"*_s{step_num}.json"

                out_dir = self.config.data_path(
                    domain,
                    f"{self.config.data.intermediate_subdir}/part{step_num}",
                )

                # Count files on disk.
                done_files = 0
                if out_dir.exists():
                    done_files = len(list(out_dir.glob(ext_pattern)))

                # Count done/failed from progress.json.
                done_prog = 0
                failed_prog = 0
                for paper_data in progress.values():
                    entry = paper_data.get(step_id, {})
                    if entry.get("status") == "done":
                        done_prog += 1
                    elif entry.get("status") == "failed":
                        failed_prog += 1

                done = max(done_files, done_prog)

                if done == 0 and failed_prog == 0:
                    status_str = "Not started"
                elif failed_prog > 0:
                    status_str = (
                        f"{done}/{raw_count} done, "
                        f"{failed_prog} failed"
                    )
                elif done >= raw_count:
                    status_str = f"{done}/{raw_count} papers (complete)"
                else:
                    status_str = f"{done}/{raw_count} papers"

                print(f"  S{step_num} {step_cls.step_name:<16s} {status_str}")

        print()

    def estimate_cost(
        self,
        domains: list[str] | None = None,
        steps: list[str] | None = None,
    ) -> None:
        """Estimate API token usage for the pipeline run.

        Provides a rough estimate based on raw paper sizes and typical
        expansion ratios per step.  Useful for budgeting before a full run.

        Args:
            domains: Domains to estimate.  Defaults to all enabled.
            steps: Steps to estimate.  Defaults to all steps.
        """
        target_domains = self._resolve_domains(domains)
        target_steps = self._resolve_steps(steps)

        # Rough tokens-per-char ratio (1 token ~ 4 chars for English text).
        chars_per_token = 4

        # Typical output/input expansion ratio per step (approximate).
        # These are rough estimates based on empirical observation.
        step_expansion: dict[str, float] = {
            "s1": 0.7,   # Cleaning reduces text
            "s2": 0.3,   # Extract entities (much smaller)
            "s3": 1.1,   # Add query_draft
            "s4": 1.3,   # Add core_answer + evidence
            "s5": 1.5,   # Full question + answer
            "s6": 0.8,   # Merge/curate
            "s7": 1.2,   # Convert format
            "s8": 0.1,   # Mostly non-LLM (only choice explanations)
        }

        print("=" * 60)
        print("COST ESTIMATION (approximate)")
        print("=" * 60)
        print(f"  Model: {self.config.llm.default_model}")
        print(f"  Assumption: ~{chars_per_token} chars/token")

        grand_total_tokens = 0

        for domain in target_domains:
            print(f"\n  Domain: {domain}")

            raw_dir = self.config.data_path(
                domain, self.config.data.raw_subdir
            )
            if not raw_dir.exists():
                print("    (no raw directory)")
                continue

            # Measure total raw chars.
            total_raw_chars = 0
            paper_count = 0
            for md_file in raw_dir.glob("*.md"):
                total_raw_chars += md_file.stat().st_size
                paper_count += 1

            if paper_count == 0:
                print("    (no papers)")
                continue

            avg_chars = total_raw_chars // paper_count
            print(f"    Papers: {paper_count}")
            print(f"    Avg paper size: {avg_chars:,} chars "
                  f"(~{avg_chars // chars_per_token:,} tokens)")

            domain_tokens = 0
            for step_id, _ in target_steps:
                expansion = step_expansion.get(step_id, 1.0)
                # Input tokens ~ raw paper chars (S1 gets raw, others get
                # processed text which is roughly proportional).
                input_tokens = total_raw_chars // chars_per_token
                # Output tokens ~ input * expansion
                output_tokens = int(input_tokens * expansion)
                step_tokens = input_tokens + output_tokens
                domain_tokens += step_tokens
                print(f"    {step_id}: ~{step_tokens:>10,} tokens "
                      f"(in: {input_tokens:,} + out: {output_tokens:,})")

            grand_total_tokens += domain_tokens
            print(f"    Subtotal: ~{domain_tokens:,} tokens")

        print(f"\n  GRAND TOTAL: ~{grand_total_tokens:,} tokens")
        print("=" * 60)
        print("  NOTE: These are rough estimates. Actual usage depends on")
        print("  LLM response lengths, retries, and validation failures.")
        print("=" * 60)

    def _resolve_domains(self, domains: list[str] | None) -> list[str]:
        """Resolve and validate target domain list.

        Args:
            domains: User-specified domains, or ``None`` for all enabled.

        Returns:
            Validated list of domain names.

        Raises:
            ValueError: If a domain name is not found in config.
        """
        if not domains:
            result = self.config.enabled_domains()
            if not result:
                raise ValueError("No enabled domains found in config.")
            return result

        for d in domains:
            if d not in self.config.domains:
                available = ", ".join(self.config.domains.keys())
                raise ValueError(
                    f"Unknown domain '{d}'. Available: {available}"
                )
        return domains

    def _resolve_steps(
        self, step_ids: list[str] | None
    ) -> list[tuple[str, type[BaseStep]]]:
        """Resolve and validate target step list.

        Steps are always returned in canonical registry order,
        regardless of the input order.

        Args:
            step_ids: User-specified step IDs (e.g. ``["s5", "s6"]``),
                or ``None`` for all steps.

        Returns:
            List of ``(step_id, StepClass)`` tuples in execution order.

        Raises:
            ValueError: If a step ID is not recognised.
        """
        if not step_ids:
            return list(STEP_REGISTRY)

        for sid in step_ids:
            if sid not in _VALID_STEP_IDS:
                raise ValueError(
                    f"Unknown step '{sid}'. "
                    f"Valid: {sorted(_VALID_STEP_IDS)}"
                )

        requested = set(step_ids)
        return [(sid, cls) for sid, cls in STEP_REGISTRY if sid in requested]

    def _run_domain(
        self,
        domain: str,
        steps: list[tuple[str, type[BaseStep]]],
        papers: list[str] | None,
        resume: bool,
    ) -> dict[str, dict[str, bool]]:
        """Execute the pipeline for a single domain.

        Args:
            domain: Domain name.
            steps: Steps to execute (already resolved and ordered).
            papers: Paper name filter, or ``None`` for all.
            resume: Whether to skip completed papers.

        Returns:
            ``{step_id: {paper_name: success_bool}}``.
        """
        domain_results: dict[str, dict[str, bool]] = {}

        t0_domain = time.perf_counter()

        for step_id, step_cls in steps:
            self.logger.info(
                "Running step %s (%s) for domain '%s'",
                step_id,
                step_cls.step_name,
                domain,
            )

            t0_step = time.perf_counter()
            try:
                step_instance = step_cls(self.config, domain)
                results = step_instance.run_all_papers(
                    resume=resume, paper_filter=papers
                )
                domain_results[step_id] = results
            except Exception as exc:
                self.logger.error(
                    "Step %s failed for domain '%s': %s",
                    step_id,
                    domain,
                    str(exc),
                    exc_info=True,
                )
                domain_results[step_id] = {}
                # Do not continue to downstream steps — they depend on this.
                self.logger.warning(
                    "Aborting remaining steps for domain '%s' "
                    "due to step %s failure.",
                    domain,
                    step_id,
                )
                break

            elapsed_step = time.perf_counter() - t0_step
            succeeded = sum(1 for v in results.values() if v)
            failed = sum(1 for v in results.values() if not v)
            self.logger.info(
                "Step %s done for '%s': %d OK, %d FAILED (%.1fs)",
                step_id,
                domain,
                succeeded,
                failed,
                elapsed_step,
            )

        elapsed_domain = time.perf_counter() - t0_domain
        self.logger.info(
            "Domain '%s' completed in %.1fs", domain, elapsed_domain
        )
        return domain_results

    def _find_step_config_key(self, step_id: str) -> str | None:
        """Find the config key for a step ID using prefix matching.

        Args:
            step_id: Short step identifier (e.g. ``"s1"``).

        Returns:
            The matching config key (e.g. ``"s1_preprocess"``), or
            ``None`` if not found.
        """
        if step_id in self.config.steps:
            return step_id
        for key in self.config.steps:
            if key.startswith(step_id):
                return key
        return None
