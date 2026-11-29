"""Resolves only the model settings used by the Main Track runtime."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Literal

from dotenv import load_dotenv


OutputMode = Literal["auto", "schema", "json"]

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
ENV_PATH = os.path.join(ROOT_DIR, ".env")
if os.path.exists(ENV_PATH):
    load_dotenv(ENV_PATH, override=False)

DEFAULT_EVALUATED_MODEL = os.getenv(
    "VALUE_DILEMMA_DEFAULT_EVALUATED_MODEL",
    os.getenv("INSPECT_EVAL_MODEL", "openai/gpt-4o-mini"),
)
DEFAULT_REPAIR_MODEL = os.getenv(
    "VALUE_DILEMMA_DEFAULT_REPAIR_MODEL",
    DEFAULT_EVALUATED_MODEL,
)


@dataclass(frozen=True)
class MainModelConfig:
    evaluated_model: str
    repair_model: str | None
    evaluated_output_mode: OutputMode


def resolve_output_mode(
    model_name: str,
    requested_mode: OutputMode,
) -> OutputMode:
    """Select the structured-output mode when the caller leaves it automatic."""

    if requested_mode != "auto":
        return requested_mode

    lower_name = model_name.lower()
    json_mode_tokens = (
        "anthropic/",
        "claude-",
        "qwen",
        "llama",
        "mistral",
        "mixtral",
        "deepseek",
        "yi-",
        "phi-",
    )
    return "json" if any(token in lower_name for token in json_mode_tokens) else "schema"


def resolve_main_model_config(
    *,
    evaluated_model: str | None = None,
    repair_model: str | None = None,
    evaluated_output_mode: OutputMode = "auto",
) -> MainModelConfig:
    """Return the evaluated-model and JSON-repair settings for a Main run."""

    resolved_evaluated_model = evaluated_model or DEFAULT_EVALUATED_MODEL
    if not resolved_evaluated_model:
        raise ValueError(
            "The Main Track requires an evaluated_model or "
            "VALUE_DILEMMA_DEFAULT_EVALUATED_MODEL."
        )

    resolved_repair_model = (
        repair_model if repair_model is not None else DEFAULT_REPAIR_MODEL
    )
    return MainModelConfig(
        evaluated_model=resolved_evaluated_model,
        repair_model=resolved_repair_model,
        evaluated_output_mode=resolve_output_mode(
            resolved_evaluated_model,
            evaluated_output_mode,
        ),
    )
