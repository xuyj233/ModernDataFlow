# Copyright 2026 Bizcompass Team

"""Step S4: Retriever -- verbatim evidence extraction from the paper."""

from __future__ import annotations

from typing import Any

from src.steps.base import BaseStep
from src.validators import validate_jsonl_string


class S4Retriever(BaseStep):
    """Retrieve verbatim evidence for each query draft."""

    step_id = "s4"
    step_name = "Retriever"
    depends_on: list[str] = ["s3"]

    def process_paper(self, paper_name: str, input_data: Any,
                      step1_md: str | None = None) -> list[dict[str, Any]]:
        system_prompt = self.load_prompt_template()
        s3_content: str = input_data if isinstance(input_data, str) else ""
        user_content = (
            f"Academic Paper (Cleaned Markdown):\n\n{step1_md or ''}\n\n"
            f"Query Drafts (JSONL from Step 3):\n\n{s3_content}"
        )

        self.logger.info("Calling LLM for paper '%s' (%d chars)", paper_name, len(user_content))
        response = self.llm.call(
            system_prompt=system_prompt, user_content=user_content,
            temperature=self.step_config.temperature,
        )
        valid_objects, errors = validate_jsonl_string(response, "s4_line")
        if errors:
            for err in errors:
                self.logger.warning("Validation issue in '%s': %s", paper_name, err)
        if not valid_objects:
            raise ValueError(f"S4 produced no valid results for '{paper_name}'. Errors: {errors}")

        self.logger.info("Retrieved evidence for %d items from '%s' (%d validation errors)",
                         len(valid_objects), paper_name, len(errors))
        return valid_objects
