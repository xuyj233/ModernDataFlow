# Copyright 2026 Bizcompass Team

"""Configuration loader: YAML parsing, env-var resolution, typed dataclasses."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class LLMConfig:
    """Global LLM connection settings."""
    base_url: str = "https://api.openai.com/v1"
    default_model: str = "gemini-2.5-pro"
    default_max_retries: int = 3
    default_retry_delay: int = 5
    max_workers: int = 1


@dataclass
class DomainConfig:
    """Per-domain configuration."""
    enabled: bool = True
    api_key: str = ""
    data_dir: str = ""
    prompt_vars: dict[str, str] = field(default_factory=dict)
    system_prompt: str = ""


@dataclass
class StepConfig:
    """Per-step configuration."""
    temperature: float = 0.2
    prompt_file: str = ""
    generate_choice_explanations: bool = True


@dataclass
class SFTConfig:
    """SFT output configuration."""
    formats: list[str] = field(default_factory=lambda: ["messages", "alpaca"])
    system_prompt_variants: list[str] = field(
        default_factory=lambda: ["domain_specific", "none"]
    )
    train_val_split: float = 0.9
    shuffle_seed: int = 42
    excluded_fields: list[str] = field(default_factory=list)
    metadata_fields: list[str] = field(default_factory=list)


@dataclass
class DataConfig:
    """Data path configuration."""
    base_dir: str = "data"
    raw_subdir: str = "raw"
    intermediate_subdir: str = "intermediate"
    sft_subdir: str = "sft"


@dataclass
class LoggingConfig:
    """Logging configuration."""
    level: str = "INFO"
    log_dir: str = "logs"
    structured: bool = True


@dataclass
class PipelineConfig:
    """Top-level pipeline configuration."""
    llm: LLMConfig = field(default_factory=LLMConfig)
    domains: dict[str, DomainConfig] = field(default_factory=dict)
    steps: dict[str, StepConfig] = field(default_factory=dict)
    sft: SFTConfig = field(default_factory=SFTConfig)
    data: DataConfig = field(default_factory=DataConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)

    def get_domain(self, name: str) -> DomainConfig:
        if name not in self.domains:
            raise KeyError(f"Domain '{name}' not found. Available: {', '.join(self.domains)}")
        return self.domains[name]

    def get_step(self, step_id: str) -> StepConfig:
        if step_id not in self.steps:
            raise KeyError(f"Step '{step_id}' not found. Available: {', '.join(self.steps)}")
        return self.steps[step_id]

    def enabled_domains(self) -> list[str]:
        return [name for name, dc in self.domains.items() if dc.enabled]

    def data_path(self, domain: str, subdir: str = "") -> Path:
        base = Path(self.data.base_dir) / self.domains[domain].data_dir
        if subdir:
            base = base / subdir
        return base.resolve()


_ENV_PATTERN = re.compile(r"\$\{(\w+)\}")


def _resolve_env_vars(value: Any) -> Any:
    """Recursively resolve ${ENV_VAR} references in a config tree."""
    if isinstance(value, str):
        def _replace(match: re.Match) -> str:
            var_name = match.group(1)
            env_val = os.environ.get(var_name)
            if env_val is None:
                import sys
                print(f"WARNING: ${{{var_name}}} is not set; keeping placeholder.",
                      file=sys.stderr)
                return match.group(0)
            return env_val
        return _ENV_PATTERN.sub(_replace, value)
    if isinstance(value, dict):
        return {k: _resolve_env_vars(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_resolve_env_vars(item) for item in value]
    return value


def _build_domain_config(raw: dict[str, Any]) -> DomainConfig:
    return DomainConfig(
        enabled=raw.get("enabled", True),
        api_key=raw.get("api_key", ""),
        data_dir=raw.get("data_dir", ""),
        prompt_vars=raw.get("prompt_vars", {}),
        system_prompt=raw.get("system_prompt", "").strip(),
    )


def _build_step_config(raw: dict[str, Any]) -> StepConfig:
    return StepConfig(
        temperature=raw.get("temperature", 0.2),
        prompt_file=raw.get("prompt_file", ""),
        generate_choice_explanations=raw.get("generate_choice_explanations", True),
    )


def load_config(config_path: str | Path) -> PipelineConfig:
    """Load and parse a YAML config file into a PipelineConfig."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        raw: dict[str, Any] = yaml.safe_load(f) or {}

    raw = _resolve_env_vars(raw)

    llm_raw = raw.get("llm", {})
    llm = LLMConfig(
        base_url=llm_raw.get("base_url", LLMConfig.base_url),
        default_model=llm_raw.get("default_model", LLMConfig.default_model),
        default_max_retries=llm_raw.get("default_max_retries", LLMConfig.default_max_retries),
        default_retry_delay=llm_raw.get("default_retry_delay", LLMConfig.default_retry_delay),
        max_workers=llm_raw.get("max_workers", LLMConfig.max_workers),
    )
    domains = {name: _build_domain_config(dc) for name, dc in raw.get("domains", {}).items()}
    steps = {name: _build_step_config(sc) for name, sc in raw.get("steps", {}).items()}

    sft_raw = raw.get("sft", {})
    _d = SFTConfig()
    sft = SFTConfig(
        formats=sft_raw.get("formats", _d.formats),
        system_prompt_variants=sft_raw.get("system_prompt_variants", _d.system_prompt_variants),
        train_val_split=sft_raw.get("train_val_split", _d.train_val_split),
        shuffle_seed=sft_raw.get("shuffle_seed", _d.shuffle_seed),
        excluded_fields=sft_raw.get("excluded_fields", []),
        metadata_fields=sft_raw.get("metadata_fields", []),
    )
    data_raw = raw.get("data", {})
    data = DataConfig(
        base_dir=data_raw.get("base_dir", DataConfig.base_dir),
        raw_subdir=data_raw.get("raw_subdir", DataConfig.raw_subdir),
        intermediate_subdir=data_raw.get("intermediate_subdir", DataConfig.intermediate_subdir),
        sft_subdir=data_raw.get("sft_subdir", DataConfig.sft_subdir),
    )
    log_raw = raw.get("logging", {})
    log_cfg = LoggingConfig(
        level=log_raw.get("level", LoggingConfig.level),
        log_dir=log_raw.get("log_dir", LoggingConfig.log_dir),
        structured=log_raw.get("structured", LoggingConfig.structured),
    )

    return PipelineConfig(
        llm=llm, domains=domains, steps=steps,
        sft=sft, data=data, logging=log_cfg,
    )
