# Copyright 2026 Bizcompass Team

"""Alpaca (Instruction) format converter for SFT data."""

from __future__ import annotations

from typing import Any

_INSTRUCTION_TEMPLATES: dict[str, str] = {
    "General QA": "Answer the following {domain} question with detailed derivations and explanations.",
    "Table QA": "Answer the following {domain} question with detailed derivations and explanations.",
    "Single Choice": "Answer the following {domain} multiple-choice question. State the correct answer and explain your reasoning.",
    "Multiple Choice": "Answer the following {domain} multiple-select question. Identify ALL correct answers and explain your reasoning.",
}


def format_alpaca(
    user_content: str,
    assistant_content: str,
    domain_name: str,
    question_type: str,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    """Format a single SFT sample as {instruction, input, output, metadata}."""
    template = _INSTRUCTION_TEMPLATES.get(question_type, _INSTRUCTION_TEMPLATES["General QA"])
    return {
        "instruction": template.format(domain=domain_name),
        "input": user_content,
        "output": assistant_content,
        "metadata": metadata,
    }
