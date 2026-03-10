# Copyright 2026 Bizcompass Team

"""Step S1: Preprocess -- clean raw paper Markdown for downstream analysis."""

from __future__ import annotations

from typing import Any

from src.steps.base import BaseStep


class S1Preprocess(BaseStep):
    """Clean raw paper Markdown via LLM-driven two-level pre-processing."""

    step_id = "s1"
    step_name = "Preprocess"
    depends_on: list[str] = []

    def process_paper(self, paper_name: str, input_data: Any,
                      step1_md: str | None = None) -> str:
        system_prompt = self.load_prompt_template()
        user_content: str = input_data

        self.logger.info("Calling LLM for paper '%s' (%d chars)", paper_name, len(user_content))
        cleaned = self.llm.call(
            system_prompt=system_prompt, user_content=user_content,
            temperature=self.step_config.temperature,
        )

        if not cleaned or len(cleaned.strip()) < 100:
            raise ValueError(
                f"S1 output for '{paper_name}' is too short "
                f"({len(cleaned.strip()) if cleaned else 0} chars)"
            )
        return cleaned
