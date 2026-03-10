# Copyright 2026 Bizcompass Team

"""JSON Schema validators and repair utilities for LLM output."""

from __future__ import annotations

import json
import logging
from typing import Any

import json_repair
from jsonschema import Draft7Validator

logger = logging.getLogger("pipeline.validators")

# Schema definitions keyed by step output identifier.
SCHEMAS: dict[str, dict[str, Any]] = {
    "s2_line": {
        "type": "object",
        "required": ["section_heading", "original_entity", "knowledge_point_summary", "question_types"],
        "properties": {
            "section_heading": {"type": "string", "minLength": 1},
            "original_entity": {
                "oneOf": [
                    {"type": "object", "required": ["entity_type", "entity_content"],
                     "properties": {"entity_type": {"type": "string"}, "entity_content": {"type": "string"}}},
                    {"type": "array", "minItems": 1,
                     "items": {"type": "object", "required": ["entity_type", "entity_content"],
                               "properties": {"entity_type": {"type": "string"}, "entity_content": {"type": "string"}}}},
                ]
            },
            "knowledge_point_summary": {"type": "string", "minLength": 10},
            "question_types": {"type": "array", "minItems": 1, "items": {"type": "string"}},
        },
        "additionalProperties": True,
    },
    "s3_line": {
        "type": "object",
        "required": ["section_heading", "original_entity", "knowledge_point_summary", "question_types", "query_draft"],
        "properties": {"query_draft": {"type": "string", "minLength": 20}},
        "additionalProperties": True,
    },
    "s4_line": {
        "type": "object",
        "required": ["section_heading", "original_entity", "knowledge_point_summary",
                      "question_types", "query_draft", "core_answer", "background_evidence"],
        "properties": {
            "core_answer": {"type": "string"},
            "background_evidence": {"type": "array", "items": {"type": "string"}},
        },
        "additionalProperties": True,
    },
    "s5_line": {
        "type": "object",
        "required": ["question", "final_answer"],
        "properties": {
            "question": {"type": "string", "minLength": 50},
            "final_answer": {"type": "string", "minLength": 30},
        },
        "additionalProperties": True,
    },
    "s7_qa_item": {
        "type": "object",
        "required": ["question_type", "question", "final_answer"],
        "properties": {
            "question_type": {"type": "string", "enum": ["General QA", "Table QA"]},
            "question": {"type": "string", "minLength": 50},
            "final_answer": {"type": "string", "minLength": 30},
        },
        "additionalProperties": True,
    },
    "s7_choice_item": {
        "type": "object",
        "required": ["question_type", "question", "options", "answer"],
        "properties": {
            "question_type": {"type": "string", "enum": ["Single Choice", "Multiple Choice"]},
            "question": {"type": "string", "minLength": 50},
            "options": {
                "type": "array", "minItems": 2,
                "items": {"type": "object", "required": ["value", "text"],
                          "properties": {"value": {"type": "string"}, "text": {"type": "string"}}},
            },
            "answer": {"type": "array", "minItems": 1, "items": {"type": "string"}},
        },
        "additionalProperties": True,
    },
}

_COMPILED: dict[str, Draft7Validator] = {
    key: Draft7Validator(schema) for key, schema in SCHEMAS.items()
}


def validate_s1_output(content: str) -> list[str]:
    """Validate S1 output (cleaned Markdown string)."""
    if not isinstance(content, str):
        return [f"Expected string, got {type(content).__name__}"]
    if len(content.strip()) < 100:
        return [f"S1 output too short ({len(content.strip())} chars, min 100)"]
    return []


def validate_jsonl_line(line_data: dict[str, Any], schema_key: str) -> list[str]:
    """Validate a single parsed JSON object against a named schema."""
    validator = _COMPILED.get(schema_key)
    if validator is None:
        return [f"Unknown schema key: {schema_key}"]
    errors: list[str] = []
    for error in validator.iter_errors(line_data):
        path = " -> ".join(str(p) for p in error.absolute_path) if error.absolute_path else "(root)"
        errors.append(f"[{path}] {error.message}")
    return errors


def validate_jsonl_string(raw: str, schema_key: str) -> tuple[list[dict], list[str]]:
    """Parse raw LLM output as JSON objects, validate each against schema.

    Handles JSONL, JSON arrays, code fences, trailing commas, etc.
    via json_repair. Returns (valid_objects, errors).
    """
    valid: list[dict] = []
    errors: list[str] = []

    try:
        parsed = json_repair.loads(raw)
    except Exception as exc:
        errors.append(f"json_repair failed: {exc}")
        return valid, errors

    objects: list[Any] = []
    if isinstance(parsed, list):
        objects = parsed
    elif isinstance(parsed, dict):
        objects = [parsed]
    else:
        errors.append(f"Unexpected parsed type: {type(parsed).__name__}")
        return valid, errors

    for i, obj in enumerate(objects):
        if not isinstance(obj, dict):
            errors.append(f"Item {i}: expected dict, got {type(obj).__name__}")
            continue
        item_errors = validate_jsonl_line(obj, schema_key)
        if item_errors:
            for err in item_errors:
                errors.append(f"Item {i}: {err}")
        else:
            valid.append(obj)

    return valid, errors


def validate_s7_bank(data: dict[str, Any]) -> list[str]:
    """Validate the final_question_bank from S7 output."""
    errors: list[str] = []
    bank = data.get("final_question_bank")
    if bank is None:
        return ["Missing 'final_question_bank' key"]
    if not isinstance(bank, list):
        return ["'final_question_bank' is not a list"]

    qa_types = {"General QA", "Table QA"}
    choice_types = {"Single Choice", "Multiple Choice"}
    for i, item in enumerate(bank):
        qt = item.get("question_type", "")
        if qt in qa_types:
            item_errors = validate_jsonl_line(item, "s7_qa_item")
        elif qt in choice_types:
            item_errors = validate_jsonl_line(item, "s7_choice_item")
        else:
            item_errors = [f"Unknown question_type '{qt}'"]
        for err in item_errors:
            errors.append(f"Item {i}: {err}")
    return errors


def repair_json(raw: str) -> str:
    """Best-effort repair of malformed JSON from LLM output via json_repair."""
    return json_repair.repair_json(raw, ensure_ascii=False)


def parse_json_robust(raw: str) -> Any:
    """Parse a raw string as JSON; falls back to json_repair on failure."""
    text = raw.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    try:
        return json_repair.loads(text)
    except Exception as exc:
        raise ValueError(f"Failed to parse JSON even after repair: {exc}") from exc
