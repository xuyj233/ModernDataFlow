# Copyright 2026 Bizcompass Team

"""Step S8: SFT Formatter -- convert question banks to SFT training data."""

from __future__ import annotations

import json
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any

from src.config import PipelineConfig
from src.sft.alpaca_formatter import format_alpaca
from src.sft.choice_explainer import (
    ChoiceExplainer,
    format_minimal_answer,
    format_options_text,
)
from src.sft.messages_formatter import format_messages
from src.steps.base import BaseStep


# Question types that are handled as QA (direct field mapping).
_QA_TYPES = frozenset({"General QA", "Table QA"})

# Question types that are handled as choice questions.
_CHOICE_TYPES = frozenset({"Single Choice", "Multiple Choice"})


class S8SFTFormatter(BaseStep):
    """Convert S7 question banks into SFT training data (Messages + Alpaca)."""

    step_id = "s8"
    step_name = "SFT Formatter"
    depends_on: list[str] = ["s7"]

    def __init__(self, config: PipelineConfig, domain: str) -> None:
        super().__init__(config, domain)

        # Lazily-initialised choice explainer (only if explanations are on).
        self._choice_explainer: ChoiceExplainer | None = None
        if self.step_config.generate_choice_explanations:
            prompt_template = self.load_prompt_template()
            self._choice_explainer = ChoiceExplainer(
                llm_client=self.llm,
                prompt_template=prompt_template,
                temperature=self.step_config.temperature,
            )

        # Retrieve the domain system prompt for Messages format.
        domain_cfg = config.get_domain(domain)
        self._system_prompt: str = domain_cfg.system_prompt
        self._domain_name: str = domain

        # Excluded fields loaded from config.
        self._excluded_fields: set[str] = set(config.sft.excluded_fields)

    def process_paper(self, paper_name: str, input_data: Any,
                      step1_md: str | None = None) -> list[dict[str, Any]]:
        bank: list[dict[str, Any]] = []
        if isinstance(input_data, dict):
            bank = input_data.get("final_question_bank", [])
        if not bank:
            self.logger.warning(
                "No items in final_question_bank for '%s'", paper_name
            )
            return []

        items: list[dict[str, Any]] = []
        for idx, raw_item in enumerate(bank):
            question_type = raw_item.get("question_type", "")

            if question_type in _QA_TYPES:
                processed = self._process_qa_item(raw_item, paper_name)
            elif question_type in _CHOICE_TYPES:
                processed = self._process_choice_item(raw_item, paper_name, idx)
            else:
                self.logger.warning(
                    "Unknown question_type '%s' in '%s' item %d, skipping",
                    question_type,
                    paper_name,
                    idx,
                )
                continue

            if processed is not None:
                items.append(processed)

        self.logger.info(
            "Extracted %d SFT samples from '%s' (%d raw items)",
            len(items),
            paper_name,
            len(bank),
        )
        return items

    def _process_qa_item(self, item: dict[str, Any], paper_name: str) -> dict[str, Any]:
        return {
            "user_content": item.get("question", ""),
            "assistant_content": item.get("final_answer", ""),
            "metadata": self._build_metadata(item, paper_name),
        }

    def _process_choice_item(self, item: dict[str, Any], paper_name: str,
                             item_idx: int) -> dict[str, Any] | None:
        question_text = item.get("question", "")
        options = item.get("options", [])
        options_text = format_options_text(options)

        # User content = question stem + formatted options.
        user_content = f"{question_text}\n\n{options_text}"

        # Assistant content = explanation or minimal answer.
        if self._choice_explainer is not None:
            try:
                assistant_content = self._choice_explainer.generate_explanation(item)
            except Exception as exc:
                self.logger.error(
                    "Failed to generate explanation for '%s' item %d: %s",
                    paper_name,
                    item_idx,
                    str(exc),
                )
                # Fall back to minimal answer on failure.
                assistant_content = format_minimal_answer(item)
        else:
            assistant_content = format_minimal_answer(item)

        return {
            "user_content": user_content,
            "assistant_content": assistant_content,
            "metadata": self._build_metadata(item, paper_name),
        }

    def _build_metadata(self, item: dict[str, Any], paper_name: str) -> dict[str, Any]:
        quality = item.get(
            "final_quality_score",
            item.get("quality_score", 0.0),
        )
        # Ensure numeric type.
        try:
            quality = float(quality)
        except (TypeError, ValueError):
            quality = 0.0

        return {
            "domain": self._domain_name,
            "question_type": item.get("question_type", ""),
            "source_paper": paper_name,
            "quality_score": quality,
        }

    def run_all_papers(self, resume: bool = False,
                       paper_filter: list[str] | None = None) -> dict[str, bool]:
        """Aggregate all papers, shuffle, split train/val, write output files."""
        out_dir = self.output_dir()
        out_dir.mkdir(parents=True, exist_ok=True)

        # Resume check: if key output files exist, skip entirely.
        if resume and self._outputs_exist(out_dir):
            self.logger.info(
                "Skipping S8 for domain '%s' (output files exist, resume=True)",
                self._domain_name,
            )
            return {}

        # Discover papers from S7 output.
        paper_names = self._discover_papers()

        # Apply paper filter if specified.
        if paper_filter is not None:
            filter_set = set(paper_filter)
            paper_names = [p for p in paper_names if p in filter_set]
        if not paper_names:
            self.logger.warning(
                "No S7 papers found for domain '%s'", self._domain_name
            )
            return {}

        self.logger.info(
            "Starting %s for %d papers (domain=%s)",
            self.step_name,
            len(paper_names),
            self._domain_name,
        )

        # Phase 1: Process each paper and collect all SFT items.
        all_items: list[dict[str, Any]] = []
        results: dict[str, bool] = {}

        for i, paper_name in enumerate(paper_names, 1):
            t0 = time.perf_counter()
            try:
                input_data = self._load_input(paper_name)
                items = self.process_paper(paper_name, input_data)
                all_items.extend(items)
                elapsed = time.perf_counter() - t0
                self.logger.info(
                    "[%d/%d] OK '%s' -> %d items (%.1fs)",
                    i,
                    len(paper_names),
                    paper_name,
                    len(items),
                    elapsed,
                )
                results[paper_name] = True
            except Exception as exc:
                elapsed = time.perf_counter() - t0
                self.logger.error(
                    "[%d/%d] FAILED '%s' (%.1fs): %s",
                    i,
                    len(paper_names),
                    paper_name,
                    elapsed,
                    str(exc),
                    exc_info=True,
                )
                results[paper_name] = False

        if not all_items:
            self.logger.warning(
                "No SFT items produced for domain '%s'", self._domain_name
            )
            return results

        # Phase 2: Shuffle and split.
        train_items, val_items = self._shuffle_and_split(all_items)

        self.logger.info(
            "Split %d items -> %d train + %d val (domain=%s)",
            len(all_items),
            len(train_items),
            len(val_items),
            self._domain_name,
        )

        # Phase 3: Write output files in all configured formats.
        self._write_output_files(out_dir, train_items, val_items)

        # Phase 4: Write statistics.
        self._write_stats(out_dir, all_items, train_items, val_items, results)

        succeeded = sum(1 for v in results.values() if v)
        failed = sum(1 for v in results.values() if not v)
        self.logger.info(
            "%s complete: %d papers succeeded, %d failed, "
            "%d total SFT samples (domain=%s)",
            self.step_name,
            succeeded,
            failed,
            len(all_items),
            self._domain_name,
        )

        return results

    def _shuffle_and_split(
        self, items: list[dict[str, Any]]
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        sft_cfg = self.config.sft
        rng = random.Random(sft_cfg.shuffle_seed)
        shuffled = list(items)
        rng.shuffle(shuffled)

        split_idx = int(len(shuffled) * sft_cfg.train_val_split)
        return shuffled[:split_idx], shuffled[split_idx:]

    def _write_output_files(self, out_dir: Path,
                            train_items: list[dict[str, Any]],
                            val_items: list[dict[str, Any]]) -> None:
        sft_cfg = self.config.sft

        for fmt in sft_cfg.formats:
            if fmt == "messages":
                for variant in sft_cfg.system_prompt_variants:
                    sys_prompt = (
                        self._system_prompt
                        if variant == "domain_specific"
                        else None
                    )
                    suffix = "" if variant == "domain_specific" else "_no_sys"
                    self._write_jsonl(
                        out_dir / f"train_messages{suffix}.jsonl",
                        train_items,
                        fmt="messages",
                        system_prompt=sys_prompt,
                    )
                    self._write_jsonl(
                        out_dir / f"val_messages{suffix}.jsonl",
                        val_items,
                        fmt="messages",
                        system_prompt=sys_prompt,
                    )

            elif fmt == "alpaca":
                self._write_jsonl(
                    out_dir / "train_alpaca.jsonl",
                    train_items,
                    fmt="alpaca",
                )
                self._write_jsonl(
                    out_dir / "val_alpaca.jsonl",
                    val_items,
                    fmt="alpaca",
                )

    def _write_jsonl(self, path: Path, items: list[dict[str, Any]],
                     fmt: str, system_prompt: str | None = None) -> None:
        with path.open("w", encoding="utf-8") as f:
            for item in items:
                if fmt == "messages":
                    record = format_messages(
                        user_content=item["user_content"],
                        assistant_content=item["assistant_content"],
                        system_prompt=system_prompt,
                        metadata=item["metadata"],
                    )
                elif fmt == "alpaca":
                    record = format_alpaca(
                        user_content=item["user_content"],
                        assistant_content=item["assistant_content"],
                        domain_name=self._domain_name,
                        question_type=item["metadata"]["question_type"],
                        metadata=item["metadata"],
                    )
                else:
                    continue

                f.write(json.dumps(record, ensure_ascii=False) + "\n")

        self.logger.info("Wrote %d samples to %s", len(items), path.name)

    def _write_stats(self, out_dir: Path, all_items: list[dict[str, Any]],
                     train_items: list[dict[str, Any]], val_items: list[dict[str, Any]],
                     results: dict[str, bool]) -> None:
        type_counts = Counter(
            item["metadata"]["question_type"] for item in all_items
        )
        paper_counts = Counter(
            item["metadata"]["source_paper"] for item in all_items
        )
        quality_scores = [
            item["metadata"]["quality_score"]
            for item in all_items
            if item["metadata"]["quality_score"] > 0
        ]
        mean_quality = (
            sum(quality_scores) / len(quality_scores) if quality_scores else 0.0
        )

        stats = {
            "domain": self._domain_name,
            "total_samples": len(all_items),
            "train_samples": len(train_items),
            "val_samples": len(val_items),
            "papers_succeeded": sum(1 for v in results.values() if v),
            "papers_failed": sum(1 for v in results.values() if not v),
            "by_question_type": dict(type_counts),
            "by_source_paper": dict(paper_counts),
            "mean_quality_score": round(mean_quality, 3),
        }

        stats_path = out_dir / "stats.json"
        with stats_path.open("w", encoding="utf-8") as f:
            json.dump(stats, f, ensure_ascii=False, indent=2)

        self.logger.info("Wrote stats to %s", stats_path.name)

    def _outputs_exist(self, out_dir: Path) -> bool:
        return (
            (out_dir / "train_messages.jsonl").exists()
            and (out_dir / "stats.json").exists()
        )
