# Copyright 2026 Bizcompass Team

"""Step S5: Refiner -- transform retrieval results into polished exam problems."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.steps.base import BaseStep
from src.validators import validate_jsonl_string


class S5Refiner(BaseStep):
    """Refine retrieval results into polished exam questions."""

    step_id = "s5"
    step_name = "Refiner"
    depends_on: list[str] = ["s4"]

    def load_prompt_template(self) -> str:
        """Load main prompt then append domain-specific example file."""
        prompt = super().load_prompt_template()
        example_path = Path(f"prompts/s5_example_{self.domain}.txt")
        if example_path.exists():
            prompt = prompt.rstrip() + "\n\n" + example_path.read_text(encoding="utf-8")
        else:
            self.logger.warning("S5 example file not found: %s", example_path)
        return prompt

    def process_paper(self, paper_name: str, input_data: Any,
                      step1_md: str | None = None) -> list[dict[str, Any]]:
        system_prompt = self.load_prompt_template()
        s4_content: str = input_data if isinstance(input_data, str) else ""
        user_content = (
            f"Academic Paper (Cleaned Markdown):\n\n{step1_md or ''}\n\n"
            f"Retrieval Results (JSONL from Step 4):\n\n{s4_content}"
        )

        self.logger.info("Calling LLM for paper '%s' (%d chars)", paper_name, len(user_content))
        response = self.llm.call(
            system_prompt=system_prompt, user_content=user_content,
            temperature=self.step_config.temperature,
        )
        valid_objects, errors = validate_jsonl_string(response, "s5_line")
        if errors:
            for err in errors:
                self.logger.warning("Validation issue in '%s': %s", paper_name, err)
        if not valid_objects:
            raise ValueError(f"S5 produced no valid questions for '{paper_name}'. Errors: {errors}")

        self.logger.info("Refined %d questions for '%s' (%d validation errors)",
                         len(valid_objects), paper_name, len(errors))
        return valid_objects
