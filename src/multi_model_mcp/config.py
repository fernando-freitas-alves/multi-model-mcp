"""Config loading: models.yaml → ModelConfig objects."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Optional

import yaml
from pydantic import BaseModel, Field


class ModelConfig(BaseModel):
    litellm_model: str
    description: str = ""
    api_key_env: Optional[str] = None
    api_base: Optional[str] = None
    timeout: float = 60.0
    max_retries: int = 2


class Defaults(BaseModel):
    timeout: float = 60.0
    max_retries: int = 2
    temperature: float = 0.7
    max_tokens: int = 4096


class Config(BaseModel):
    defaults: Defaults = Field(default_factory=Defaults)
    models: dict[str, ModelConfig]


@lru_cache(maxsize=1)
def load_config() -> Config:
    env_path = os.environ.get("MODELS_CONFIG_PATH")
    candidates: list[Path] = []

    if env_path:
        candidates.append(Path(env_path))

    candidates += [
        Path.cwd() / "models.yaml",
        Path(__file__).parent.parent.parent / "models.yaml",
    ]

    for path in candidates:
        if path.exists():
            with open(path) as f:
                raw = yaml.safe_load(f)
            # Apply per-model defaults from the defaults section
            defaults_raw = raw.get("defaults", {})
            defaults = Defaults(**defaults_raw)
            models_raw = raw.get("models", {})
            models: dict[str, ModelConfig] = {}
            for alias, cfg in models_raw.items():
                merged = {
                    "timeout": defaults.timeout,
                    "max_retries": defaults.max_retries,
                    **cfg,
                }
                models[alias] = ModelConfig(**merged)
            return Config(defaults=defaults, models=models)

    raise FileNotFoundError(
        "models.yaml not found. Set MODELS_CONFIG_PATH or place it in the working directory."
    )


def resolve_alias(alias: str) -> ModelConfig:
    cfg = load_config()
    if alias not in cfg.models:
        available = ", ".join(sorted(cfg.models.keys()))
        raise ValueError(f"Unknown model alias '{alias}'. Available: {available}")
    return cfg.models[alias]


def list_aliases() -> list[str]:
    return sorted(load_config().models.keys())


def get_api_key(model_cfg: ModelConfig) -> Optional[str]:
    if not model_cfg.api_key_env:
        return None
    val = os.environ.get(model_cfg.api_key_env)
    return val or None
