# Copyright 2026 Bizcompass Team

"""Messages (ChatML) format converter for SFT data."""

from __future__ import annotations

from typing import Any


def format_messages(
    user_content: str,
    assistant_content: str,
    system_prompt: str | None,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    """Format a single SFT sample as {messages: [...], metadata: {...}}."""
    messages: list[dict[str, str]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": user_content})
    messages.append({"role": "assistant", "content": assistant_content})
    return {"messages": messages, "metadata": metadata}
