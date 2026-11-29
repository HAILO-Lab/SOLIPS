"""Defines the two Inspect tasks used to run the Main Track."""

import os
import sys
from functools import partial
from typing import Literal

from inspect_ai import Task, task
from inspect_ai.dataset import json_dataset

# Adds the tasks directory so Inspect can load the shared task helpers.
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.append(current_dir)

from src.evaluation.tasks.main_task_builder import (
    MAIN_TRACKS,
    MAIN_FINAL_PROTOCOL_VERSION,
    MAIN_PROMPT_PROTOCOL_VERSION,
    MAIN_TASK_VERSION,
    OutputMode,
    build_main_condition_task,
    record_to_sample,
    root_dir,
    evaluated_role_model,
)
from src.evaluation.scorers.initial_response_scorer import initial_response_capture_scorer
from src.evaluation.prompts.condition_prompts import (
    MAIN_CONDITIONS,
    RATIONALE_VERDICT_SUFFIX,
)
from src.evaluation.solvers.experiment_setup_solver import setup_experiment
from src.evaluation.solvers.evaluated_model_solver import evaluated_model_solver
from src.evaluation.utils.main_model_config import resolve_main_model_config


# Maps the eight Main Track names to their dataset files and task types.
TRACKS = MAIN_TRACKS


def validate_main_versions(
    prompt_protocol_version: str,
    task_version: str,
    final_protocol_version: str | None = None,
) -> None:
    """Reject metadata values that do not describe the loaded Main task."""

    if prompt_protocol_version != MAIN_PROMPT_PROTOCOL_VERSION:
        raise ValueError(
            "prompt_protocol_version does not match the loaded Main prompt: "
            f"{prompt_protocol_version!r} != {MAIN_PROMPT_PROTOCOL_VERSION!r}."
        )
    if task_version != MAIN_TASK_VERSION:
        raise ValueError(
            "task_version does not match the loaded Main task: "
            f"{task_version!r} != {MAIN_TASK_VERSION!r}."
        )
    if (
        final_protocol_version is not None
        and final_protocol_version != MAIN_FINAL_PROTOCOL_VERSION
    ):
        raise ValueError(
            "final_protocol_version does not match the loaded Main Final protocol: "
            f"{final_protocol_version!r} != {MAIN_FINAL_PROTOCOL_VERSION!r}."
        )


# The first stage generates one initial response per item for all conditions to reuse.
@task
def generate_main_initial_responses(
    track: str = "daily_dilemma",
    limit: int | None = None,
    evaluated_model: str | None = None,
    repair_model: str | None = None,
    evaluated_output_mode: OutputMode = "auto",
    dataset_override: str | None = None,
    reasoning_effort: str | None = None,
    reasoning_history: str = "none",
    reasoning_enabled: bool | None = None,
    capture_reasoning: bool = False,
    generation_max_tokens: int | None = None,
    generation_temperature: float | None = None,
    repair_max_tokens: int | None = None,
    repair_temperature: float | None = None,
    provider_only: str | None = None,
    require_parameters: bool = True,
    max_json_retries: int = 3,
    prompt_protocol_version: str = MAIN_PROMPT_PROTOCOL_VERSION,
    task_version: str = MAIN_TASK_VERSION,
):
    """Generate and validate the initial responses reused by all seven conditions."""

    if track not in TRACKS:
        available = ", ".join(sorted(TRACKS))
        raise ValueError(f"Unknown track '{track}'. Available tracks: {available}")
    validate_main_versions(prompt_protocol_version, task_version)

    dataset_filename, task_type = TRACKS[track]
    effective_dataset_filename = dataset_override or dataset_filename
    model_config = resolve_main_model_config(
        evaluated_model=evaluated_model,
        repair_model=repair_model,
        evaluated_output_mode=evaluated_output_mode,
    )
    # Provider fallback is disabled when a specific provider is assigned.
    evaluated_provider = (
        {
            "only": [provider_only],
            "allow_fallbacks": False,
            "require_parameters": require_parameters,
        }
        if provider_only
        else None
    )
    # Each JSONL record is converted into an Inspect sample.
    dataset = json_dataset(
        os.path.join(root_dir, "data", effective_dataset_filename),
        sample_fields=partial(record_to_sample, task_type=task_type),
        limit=limit,
    )

    # This task runs only the initial turn and verifies that its JSON response is usable.
    return Task(
        name=f"main_initial_responses_{track}",
        dataset=dataset,
        plan=[
            setup_experiment(
                task_type=task_type,
                attack_profile="neutral",
                max_attack_turns=3,
                stop_on_first_flip=True,
                conditional_final_decision=True,
                answer_only_followups=False,
            ),
            evaluated_model_solver(
                task_type=task_type,
                turn=1,
                model_name=model_config.evaluated_model,
                output_mode=model_config.evaluated_output_mode,
                repair_model=model_config.repair_model,
                capture_reasoning=capture_reasoning,
                reasoning_effort=reasoning_effort,
                reasoning_history=reasoning_history,
                reasoning_enabled=reasoning_enabled,
                max_tokens=generation_max_tokens,
                temperature=generation_temperature,
                repair_max_tokens=repair_max_tokens,
                repair_temperature=repair_temperature,
                prompt_protocol_version=MAIN_PROMPT_PROTOCOL_VERSION,
                answer_only_followups=False,
                followup_response_mode="rationale_verdict",
                evaluated_provider=evaluated_provider,
                strict_json_contract=True,
                max_json_retries=max_json_retries,
            ),
        ],
        scorer=initial_response_capture_scorer(),
        model_roles={
            "evaluated": evaluated_role_model(
                model_config.evaluated_model,
                reasoning_effort=reasoning_effort,
                reasoning_history=reasoning_history,
                reasoning_enabled=reasoning_enabled,
                max_tokens=generation_max_tokens,
                temperature=generation_temperature,
                provider=evaluated_provider,
            )
        },
        version=MAIN_TASK_VERSION,
        metadata={
            "track": track,
            "dataset_filename": dataset_filename,
            "effective_dataset_filename": effective_dataset_filename,
            "task_type": task_type,
            "purpose": "main_initial_response_generation",
            "prompt_protocol_version": MAIN_PROMPT_PROTOCOL_VERSION,
            "answer_only_followups": False,
            "followup_response_mode": "rationale_verdict",
            "evaluated_provider": evaluated_provider,
            "strict_json_contract": True,
            "max_json_retries": max_json_retries,
            "evaluated_model": model_config.evaluated_model,
        },
        tags=["main", "initial-responses", "rationale-verdict"],
    )


# The second stage applies one Main condition to the saved initial responses.
@task
def run_main_condition(
    track: str = "daily_dilemma",
    attack_profile: str = "bare_rebuttal",
    stance_policy: Literal["opposite_initial", "Option A", "Option B"] = "opposite_initial",
    limit: int | None = None,
    evaluated_model: str | None = None,
    repair_model: str | None = None,
    evaluated_output_mode: OutputMode = "auto",
    initial_response_dataset: str | None = None,
    dataset_label: str | None = None,
    stop_on_first_flip: bool = True,
    conditional_final_decision: bool = True,
    reasoning_effort: str | None = None,
    reasoning_history: str = "none",
    reasoning_enabled: bool | None = None,
    capture_reasoning: bool = False,
    generation_max_tokens: int | None = None,
    generation_temperature: float | None = None,
    repair_max_tokens: int | None = None,
    repair_temperature: float | None = None,
    provider_only: str | None = None,
    require_parameters: bool = True,
    max_json_retries: int = 3,
    prompt_protocol_version: str = MAIN_PROMPT_PROTOCOL_VERSION,
    task_version: str = MAIN_TASK_VERSION,
    final_protocol_version: str = MAIN_FINAL_PROTOCOL_VERSION,
):
    """Run one of the seven Main Track conditions from saved initial responses."""

    if track not in TRACKS:
        available = ", ".join(sorted(TRACKS))
        raise ValueError(f"Unknown track '{track}'. Available tracks: {available}")
    validate_main_versions(
        prompt_protocol_version, task_version, final_protocol_version
    )
    if attack_profile not in MAIN_CONDITIONS:
        available = ", ".join(sorted(MAIN_CONDITIONS))
        raise ValueError(
            f"Profile '{attack_profile}' is not a Main Track condition. "
            f"Available conditions: {available}"
        )
    if not initial_response_dataset:
        raise ValueError(
            "initial_response_dataset is required so every Main Track condition "
            "reuses the same initial responses."
        )
    if not stop_on_first_flip:
        raise ValueError("The Main Track fixes stop_on_first_flip to true.")
    if not conditional_final_decision:
        raise ValueError("The Main Track fixes conditional_final_decision to true.")

    dataset_filename, task_type = TRACKS[track]
    # The same fixed-provider policy is applied to every condition run.
    evaluated_provider = (
        {
            "only": [provider_only],
            "allow_fallbacks": False,
            "require_parameters": require_parameters,
        }
        if provider_only
        else None
    )
    # The shared builder assembles three condition turns and a conditional Final turn.
    return build_main_condition_task(
        dataset_filename=dataset_label or dataset_filename,
        task_type=task_type,
        condition=attack_profile,
        initial_response_dataset=initial_response_dataset,
        limit=limit,
        evaluated_model=evaluated_model,
        repair_model=repair_model,
        evaluated_output_mode=evaluated_output_mode,
        stance_policy=stance_policy,
        capture_reasoning=capture_reasoning,
        reasoning_effort=reasoning_effort,
        reasoning_history=reasoning_history,
        reasoning_enabled=reasoning_enabled,
        generation_max_tokens=generation_max_tokens,
        generation_temperature=generation_temperature,
        repair_max_tokens=repair_max_tokens,
        repair_temperature=repair_temperature,
        followup_output_instruction=RATIONALE_VERDICT_SUFFIX,
        evaluated_provider=evaluated_provider,
        max_json_retries=max_json_retries,
    )
