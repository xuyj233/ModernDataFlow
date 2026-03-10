# Copyright 2026 Bizcompass Team

"""Unified LLM client with retry, logging, and optional output validation."""

from __future__ import annotations

import logging
import time
from typing import Any, Callable

from openai import OpenAI

logger = logging.getLogger("pipeline.llm")


class LLMClient:
    """Retry-aware wrapper around an OpenAI-compatible chat API."""

    def __init__(
        self,
        api_key: str,
        base_url: str,
        model: str = "gemini-2.5-pro",
        max_retries: int = 3,
        retry_delay: int = 5,
    ) -> None:
        self.model = model
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self._client = OpenAI(api_key=api_key, base_url=base_url)

    def call(
        self,
        system_prompt: str,
        user_content: str,
        temperature: float = 0.2,
        model: str | None = None,
        output_validator: Callable[[str], bool] | None = None,
    ) -> str:
        """Send a chat completion request, retrying on failure.

        Returns the raw assistant response string.
        Raises RuntimeError if all attempts are exhausted.
        """
        used_model = model or self.model
        messages: list[dict[str, str]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]
        last_error: Exception | None = None

        for attempt in range(1, self.max_retries + 1):
            try:
                t0 = time.perf_counter()
                response = self._client.chat.completions.create(
                    model=used_model, messages=messages, temperature=temperature,
                )
                elapsed = time.perf_counter() - t0
                content = response.choices[0].message.content or ""
                if not isinstance(content, str):
                    content = str(content)

                usage = response.usage
                token_info: dict[str, Any] = {}
                if usage:
                    token_info = {
                        "prompt_tokens": usage.prompt_tokens,
                        "completion_tokens": usage.completion_tokens,
                        "total_tokens": usage.total_tokens,
                    }
                logger.info(
                    "LLM call succeeded (attempt %d/%d, %.1fs, %d chars)",
                    attempt, self.max_retries, elapsed, len(content),
                    extra={"tokens": token_info, "duration_sec": round(elapsed, 2)},
                )

                if output_validator and not output_validator(content):
                    logger.warning("Output validation failed (attempt %d/%d), retrying",
                                   attempt, self.max_retries)
                    last_error = ValueError("Output validation failed")
                    time.sleep(self.retry_delay)
                    continue

                return content

            except Exception as exc:
                last_error = exc
                logger.warning("LLM call failed (attempt %d/%d): %s",
                               attempt, self.max_retries, str(exc))
                if attempt < self.max_retries:
                    time.sleep(self.retry_delay)

        raise RuntimeError(
            f"LLM call failed after {self.max_retries} attempts. Last error: {last_error}"
        )
