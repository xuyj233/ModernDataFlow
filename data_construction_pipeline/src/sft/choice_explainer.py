# Copyright 2026 Bizcompass Team

"""LLM-powered student-facing explanation generator for choice questions."""

from __future__ import annotations

import logging
from typing import Any

from src.llm_client import LLMClient

logger = logging.getLogger("pipeline.sft.choice_explainer")


class ChoiceExplainer:
    """Generate student-facing explanations for choice questions via LLM."""

    def __init__(self, llm_client: LLMClient, prompt_template: str,
                 temperature: float = 0.1) -> None:
        self.llm = llm_client
        self.prompt_template = prompt_template
        self.temperature = temperature

    def generate_explanation(self, item: dict[str, Any]) -> str:
        question_type = item.get("question_type", "Single Choice")
        options_text = format_options_text(item.get("options", []))
        answer_letters = item.get("answer", [])
        answer_display = answer_letters[0] if len(answer_letters) == 1 else ", ".join(answer_letters)

        user_content = (
            f"Question Type: {question_type}\n\n"
            f"Question:\n{item.get('question', '')}\n\n"
            f"Options:\n{options_text}\n\n"
            f"Correct Answer: {answer_display}"
        )
        logger.debug("Generating choice explanation (%d chars)", len(user_content))
        return self.llm.call(
            system_prompt=self.prompt_template,
            user_content=user_content,
            temperature=self.temperature,
        ).strip()


def format_options_text(options: list[dict[str, str]]) -> str:
    """Format options as 'A. text\\nB. text\\n...'."""
    return "\n".join(f"{opt.get('value', '?')}. {opt.get('text', '')}" for opt in options)


def format_minimal_answer(item: dict[str, Any]) -> str:
    """Build minimal answer without LLM explanation."""
    answer_letters = item.get("answer", [])
    if item.get("question_type") == "Multiple Choice" and len(answer_letters) > 1:
        return f"The correct answers are **{', '.join(answer_letters)}**."
    letter = answer_letters[0] if answer_letters else "?"
    return f"The correct answer is **{letter}**."
