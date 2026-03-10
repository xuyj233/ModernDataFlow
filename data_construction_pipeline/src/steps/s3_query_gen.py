# Copyright 2026 Bizcompass Team

"""Step S3: Query Generator -- synthesize question types into query drafts."""

from __future__ import annotations

from typing import Any

from src.steps.base import BaseStep
from src.validators import validate_jsonl_string


class S3QueryGen(BaseStep):
    """Generate query drafts from S2 knowledge points."""

    step_id = "s3"
    step_name = "Query Generator"
    depends_on: list[str] = ["s2"]

    def process_paper(self, paper_name: str, input_data: Any,
                      step1_md: str | None = None) -> list[dict[str, Any]]:
        system_prompt = self.load_prompt_template()
        s2_content: str = input_data if isinstance(input_data, str) else ""
        user_content = (
            f"Academic Paper (Cleaned Markdown):\n\n{step1_md or ''}\n\n"
            f"Structured Analysis (JSONL from Step 2):\n\n{s2_content}"
        )

        self.logger.info("Calling LLM for paper '%s' (%d chars)", paper_name, len(user_content))
        response = self.llm.call(
            system_prompt=system_prompt, user_content=user_content,
            temperature=self.step_config.temperature,
        )
        valid_objects, errors = validate_jsonl_string(response, "s3_line")
        if errors:
            for err in errors:
                self.logger.warning("Validation issue in '%s': %s", paper_name, err)
        if not valid_objects:
            raise ValueError(f"S3 produced no valid drafts for '{paper_name}'. Errors: {errors}")

        self.logger.info("Generated %d query drafts for '%s' (%d validation errors)",
                         len(valid_objects), paper_name, len(errors))
        return valid_objects
