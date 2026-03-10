# Copyright 2026 Bizcompass Team

"""Step S6: Merger -- curate an elite question bank with quality scoring."""

from __future__ import annotations

from typing import Any

from src.steps.base import BaseStep
from src.validators import parse_json_robust


class S6Merger(BaseStep):
    """Curate and score super-questions from S5 refined problems."""

    step_id = "s6"
    step_name = "Merger"
    depends_on: list[str] = ["s5"]

    def process_paper(self, paper_name: str, input_data: Any,
                      step1_md: str | None = None) -> dict[str, Any]:
        system_prompt = self.load_prompt_template()
        s5_content: str = input_data if isinstance(input_data, str) else ""
        user_content = (
            f"Academic Paper (Cleaned Markdown):\n\n{step1_md or ''}\n\n"
            f"Generated Problems (JSONL from Step 5):\n\n{s5_content}"
        )

        self.logger.info("Calling LLM for paper '%s' (%d chars)", paper_name, len(user_content))
        response = self.llm.call(
            system_prompt=system_prompt, user_content=user_content,
            temperature=self.step_config.temperature,
        )

        try:
            parsed = parse_json_robust(response)
        except ValueError as exc:
            raise ValueError(f"S6 output for '{paper_name}' is not valid JSON: {exc}") from exc
        if not isinstance(parsed, dict):
            raise ValueError(f"S6 output for '{paper_name}' is not a JSON object")

        total_qs = sum(
            len(v) for val in parsed.values() if isinstance(val, dict)
            for v in val.values() if isinstance(v, list)
        )
        self.logger.info("Curated %d super-questions for '%s'", total_qs, paper_name)
        return parsed
