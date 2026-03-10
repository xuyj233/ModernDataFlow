# Copyright 2026 Bizcompass Team

"""Step S2: Editor -- entity extraction, knowledge point tagging."""

from __future__ import annotations

from typing import Any

from src.steps.base import BaseStep
from src.validators import validate_jsonl_string


class S2Editor(BaseStep):
    """Extract knowledge points from a cleaned paper via LLM."""

    step_id = "s2"
    step_name = "Editor"
    depends_on: list[str] = ["s1"]

    def process_paper(self, paper_name: str, input_data: Any,
                      step1_md: str | None = None) -> list[dict[str, Any]]:
        system_prompt = self.load_prompt_template()
        user_content: str = input_data if isinstance(input_data, str) else step1_md or ""

        self.logger.info("Calling LLM for paper '%s' (%d chars)", paper_name, len(user_content))
        response = self.llm.call(
            system_prompt=system_prompt, user_content=user_content,
            temperature=self.step_config.temperature,
        )
        valid_objects, errors = validate_jsonl_string(response, "s2_line")
        if errors:
            for err in errors:
                self.logger.warning("Validation issue in '%s': %s", paper_name, err)
        if not valid_objects:
            raise ValueError(f"S2 produced no valid KPs for '{paper_name}'. Errors: {errors}")

        self.logger.info("Extracted %d knowledge points from '%s' (%d validation errors)",
                         len(valid_objects), paper_name, len(errors))
        return valid_objects
