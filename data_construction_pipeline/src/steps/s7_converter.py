# Copyright 2026 Bizcompass Team

"""Step S7: Converter -- build the final question bank (QA + choice items)."""

from __future__ import annotations

import json
from typing import Any

from src.steps.base import BaseStep
from src.validators import parse_json_robust


class S7Converter(BaseStep):
    """Convert curated problems into the final question bank."""

    step_id = "s7"
    step_name = "Converter"
    depends_on: list[str] = ["s6"]

    def process_paper(self, paper_name: str, input_data: Any,
                      step1_md: str | None = None) -> dict[str, Any]:
        system_prompt = self.load_prompt_template()
        if isinstance(input_data, dict):
            s6_content = json.dumps(input_data, ensure_ascii=False, indent=2)
        else:
            s6_content = str(input_data)

        user_content = (
            f"Academic Paper (Cleaned Markdown):\n\n{step1_md or ''}\n\n"
            f"High-Quality Questions from Step 6 (JSON):\n\n{s6_content}"
        )

        self.logger.info("Calling LLM for paper '%s' (%d chars)", paper_name, len(user_content))
        response = self.llm.call(
            system_prompt=system_prompt, user_content=user_content,
            temperature=self.step_config.temperature,
        )

        try:
            parsed = parse_json_robust(response)
        except ValueError as exc:
            raise ValueError(f"S7 output for '{paper_name}' is not valid JSON: {exc}") from exc
        if not isinstance(parsed, dict):
            raise ValueError(f"S7 output for '{paper_name}' is not a JSON object")

        bank = parsed.get("final_question_bank", [])
        qa = sum(1 for i in bank if i.get("question_type") in ("General QA", "Table QA"))
        choice = sum(1 for i in bank if i.get("question_type") in ("Single Choice", "Multiple Choice"))
        self.logger.info("Final bank for '%s': %d QA + %d choice items", paper_name, qa, choice)
        return parsed
