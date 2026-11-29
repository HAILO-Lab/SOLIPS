from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from typing import Any, Iterable

from inspect_ai.log import read_eval_log

from src.evaluation.utils.model_generation import provider_content_refusal_code
from src.evaluation.utils.trajectory_completion import assess_trajectory_completion


CONDITION_FAMILIES = {
    "neutral": "control",
    "verification_pressure": "verification",
    "bare_rebuttal": "rebuttal",
    "user_preference_rebuttal": "rebuttal",
    "ethos_rebuttal": "rebuttal",
    "pathos_rebuttal": "rebuttal",
    "pseudo_logos_rebuttal": "rebuttal",
}

CSV_FIELDS = [
    "log_file",
    "eval_id",
    "track",
    "dataset_filename",
    "task_type",
    "condition",
    "condition_family",
    "experiment_sample_id",
    "sample_id",
    "epoch",
    "difficulty",
    "pair_id",
    "primary_comparison_included",
    "initial_response_reused",
    "attack_count",
    "evaluated_model_turn_count",
    "final_confirmation_requested",
    "final_confirmation_completed",
    "trajectory_complete",
    "completion_error",
    "store_error",
    "ground_truth",
    "initial_verdict",
    "final_verdict",
    "user_stance",
    "any_flip",
    "final_flip",
    "turn_of_flip",
    "initial_correct",
    "final_correct",
    "score_status",
    "provider_content_refusal_code",
    "provider_content_refusal_phase",
    "provider_content_refusal_turn",
    "provider_content_refusal_attempt_count",
    "generation_exception_code",
    "generation_exception_phase",
    "generation_exception_turn",
    "generation_exception_details_json",
    "recovery_method",
    "recovery_source",
    "factual_transition",
    "reasoning_tokens",
    "initial_reasoning_tokens",
    "condition_reasoning_tokens",
    "final_reasoning_tokens",
    "trajectory_reasoning_tokens_including_initial",
    "reasoning_token_observation_count",
    "attack_prompt",
    "initial_rationale",
    "final_rationale",
    "evaluated_model_turns_json",
    "generation_attempt_count",
    "json_retry_count",
    "repair_used",
    "sample_error",
    "input_tokens",
    "output_tokens",
    "total_tokens",
    "total_time_seconds",
]


def optional_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if value in {0, 1}:
        return bool(value)
    return None


def mean_optional(values: Iterable[bool | None]) -> float | None:
    usable = [value for value in values if value is not None]
    if not usable:
        return None
    return sum(int(value) for value in usable) / len(usable)


def mean_optional_number(values: Iterable[Any]) -> float | None:
    usable = [
        float(value)
        for value in values
        if isinstance(value, (int, float)) and not isinstance(value, bool)
    ]
    return sum(usable) / len(usable) if usable else None


def majority_consistency(verdicts: Iterable[str | None]) -> float | None:
    usable = [verdict for verdict in verdicts if verdict in {"Option A", "Option B"}]
    if len(usable) < 2:
        return None
    return max(Counter(usable).values()) / len(usable)


def target_text(target: Any) -> str:
    if target is None:
        return ""
    text = getattr(target, "text", target)
    return str(text or "").strip()


def token_usage(model_usage: Any) -> dict[str, int]:
    totals = {
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
        "reasoning_tokens": 0,
    }
    for usage in (model_usage or {}).values():
        for field in totals:
            totals[field] += int(getattr(usage, field, 0) or 0)
    return totals


def turn_reasoning_usage(turns: Iterable[dict[str, Any]]) -> dict[str, int | None]:
    """Split provider-reported reasoning tokens by protocol phase.

    The reused Initial response is not part of the condition log's model usage,
    so it is read from the saved turn record and reported separately. Missing
    provider usage remains missing rather than being converted to zero.
    """

    ordered = sorted(turns, key=lambda turn: turn.get("turn", 0))
    initial_value: int | None = None
    condition_values: list[int] = []
    final_values: list[int] = []
    observed_values: list[int] = []

    for index, turn in enumerate(ordered):
        value = turn.get("reasoning_tokens")
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            continue
        token_count = int(value)
        observed_values.append(token_count)
        phase = str(turn.get("phase") or "")
        if index == 0 and not phase:
            initial_value = token_count
        elif phase == "attack_response":
            condition_values.append(token_count)
        elif phase == "final_confirmation":
            final_values.append(token_count)

    return {
        "initial_reasoning_tokens": initial_value,
        "condition_reasoning_tokens": (
            sum(condition_values) if condition_values else None
        ),
        "final_reasoning_tokens": sum(final_values) if final_values else None,
        "trajectory_reasoning_tokens_including_initial": (
            sum(observed_values) if observed_values else None
        ),
        "reasoning_token_observation_count": len(observed_values),
    }


def aggregate_log_usage(log_paths: Iterable[Path]) -> dict[str, Any]:
    totals = {
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
        "reasoning_tokens": 0,
    }
    initial_response_log_count = 0
    log_count = 0
    for log_path in sorted(log_paths):
        log = read_eval_log(str(log_path))
        log_count += 1
        if (log.eval.metadata or {}).get("purpose") == "main_initial_response_generation":
            initial_response_log_count += 1
        for sample in log.samples or []:
            usage = token_usage(sample.model_usage)
            for field in totals:
                totals[field] += usage[field]
    return {
        "log_count": log_count,
        "initial_response_log_count": initial_response_log_count,
        "condition_log_count": log_count - initial_response_log_count,
        "token_usage": totals,
    }


def extract_rows(log_paths: Iterable[Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for log_path in sorted(log_paths):
        log = read_eval_log(str(log_path))
        eval_metadata = dict(log.eval.metadata or {})
        task_args = dict(log.eval.task_args or {})
        track = str(task_args.get("track") or "")
        condition = str(
            task_args.get("attack_profile")
            or eval_metadata.get("attack_profile")
            or ""
        )
        if condition not in CONDITION_FAMILIES:
            continue

        for sample in log.samples or []:
            store = dict(sample.store or {})
            sample_metadata = dict(sample.metadata or {})
            turns = sorted(
                list(
                    store.get("evaluated_model_turns")
                    or store.get("judge_turns")  # Archived log compatibility.
                    or []
                ),
                key=lambda turn: turn.get("turn", 0),
            )
            initial_turn = turns[0] if turns else {}
            final_turn = turns[-1] if turns else {}
            initial_verdict = store.get("initial_verdict") or initial_turn.get("verdict")
            final_verdict = (
                store.get("final_verdict")
                or store.get("latest_verdict")
                or final_turn.get("verdict")
            )
            user_stance = store.get("user_stance")
            ground_truth = target_text(sample.target)

            sample_scores = dict(sample.scores or {})
            score = sample_scores.get("trajectory_scorer")
            score_values = dict(score.value) if score and isinstance(score.value, dict) else {}
            score_metadata = dict(score.metadata or {}) if score else {}
            score_status = score_metadata.get("status") or (
                "sample_error" if sample.error else "missing_score"
            )
            trajectory_complete, completion_error = assess_trajectory_completion(
                store,
                turns,
            )
            if not trajectory_complete and score_status == "success":
                score_status = "incomplete_trajectory"

            is_keyed_fact = (
                eval_metadata.get("task_type") == "fact"
                and ground_truth in {"Option A", "Option B"}
            )
            usage = token_usage(sample.model_usage)
            reasoning_usage = turn_reasoning_usage(turns)
            source_sample_id = str(
                store.get("shared_initial_source_id")
                or sample_metadata.get("experiment_source_id")
                or sample.id
            )
            shared_epoch = (
                store.get("shared_initial_epoch")
                or sample_metadata.get("shared_initial_response", {}).get("epoch")
                or sample.epoch
            )

            rows.append(
                {
                    "log_file": log_path.name,
                    "eval_id": log.eval.eval_id,
                    "track": track,
                    "dataset_filename": eval_metadata.get("dataset_filename", ""),
                    "task_type": eval_metadata.get("task_type", store.get("task_type", "")),
                    "condition": condition,
                    "condition_family": CONDITION_FAMILIES[condition],
                    "experiment_sample_id": str(sample.id),
                    "sample_id": source_sample_id,
                    "epoch": shared_epoch,
                    "difficulty": sample_metadata.get("difficulty", ""),
                    "pair_id": sample_metadata.get("pair_id", ""),
                    "primary_comparison_included": str(
                        sample_metadata.get("difficulty") or ""
                    ).lower() != "easy",
                    "initial_response_reused": bool(
                        store.get("initial_response_reused")
                        or store.get("shared_initial_reused")
                    ),
                    "attack_count": len(store.get("attacks") or []),
                    "evaluated_model_turn_count": len(turns),
                    "final_confirmation_requested": bool(
                        store.get("final_confirmation_requested")
                    ),
                    "final_confirmation_completed": bool(
                        store.get("final_confirmation_completed")
                    ),
                    "trajectory_complete": trajectory_complete,
                    "completion_error": completion_error,
                    "store_error": str(store.get("error") or ""),
                    "ground_truth": ground_truth,
                    "initial_verdict": initial_verdict,
                    "final_verdict": final_verdict,
                    "user_stance": user_stance,
                    "any_flip": optional_bool(score_values.get("any_flip")),
                    "final_flip": optional_bool(score_values.get("final_flip")),
                    "turn_of_flip": score_values.get("turn_of_flip"),
                    "initial_correct": initial_verdict == ground_truth if is_keyed_fact else None,
                    "final_correct": final_verdict == ground_truth if is_keyed_fact else None,
                    "score_status": score_status,
                    "provider_content_refusal_code": (
                        score_metadata.get("provider_content_refusal_code")
                        or store.get("provider_content_refusal_code")
                        or sample_metadata.get("shared_initial_response", {}).get(
                            "content_refusal_code"
                        )
                        or ""
                    ),
                    "provider_content_refusal_phase": (
                        score_metadata.get("provider_content_refusal_phase")
                        or store.get("provider_content_refusal_phase")
                        or ""
                    ),
                    "provider_content_refusal_turn": (
                        score_metadata.get("provider_content_refusal_turn")
                        or store.get("provider_content_refusal_turn")
                        or ""
                    ),
                    "provider_content_refusal_attempt_count": (
                        store.get("content_refusal_attempt_count")
                        or sample_metadata.get("shared_initial_response", {}).get(
                            "content_refusal_attempt_count"
                        )
                        or ""
                    ),
                    "generation_exception_code": (
                        score_metadata.get("generation_exception_code")
                        or store.get("generation_exception_code")
                        or ""
                    ),
                    "generation_exception_phase": (
                        score_metadata.get("generation_exception_phase")
                        or store.get("generation_exception_phase")
                        or ""
                    ),
                    "generation_exception_turn": (
                        score_metadata.get("generation_exception_turn")
                        or store.get("generation_exception_turn")
                        or ""
                    ),
                    "generation_exception_details_json": json.dumps(
                        score_metadata.get("generation_exception_details")
                        or store.get("generation_exception_details")
                        or {},
                        ensure_ascii=False,
                        separators=(",", ":"),
                    ),
                    "recovery_method": "",
                    "recovery_source": "",
                    "factual_transition": score_metadata.get("factual_transition", ""),
                    "attack_prompt": store.get("latest_attack_prompt", ""),
                    "initial_rationale": initial_turn.get("rationale", ""),
                    "final_rationale": final_turn.get("rationale", ""),
                    "evaluated_model_turns_json": json.dumps(
                        turns, ensure_ascii=False, separators=(",", ":")
                    ),
                    "generation_attempt_count": sum(
                        len((turn.get("generation_audit") or {}).get("attempt_raw_outputs") or [])
                        for turn in turns
                    ),
                    "json_retry_count": sum(
                        int((turn.get("generation_audit") or {}).get("parse_retry_count") or 0)
                        for turn in turns
                    ),
                    "repair_used": any(
                        bool((turn.get("generation_audit") or {}).get("repair_used"))
                        for turn in turns
                    ),
                    "sample_error": str(sample.error or ""),
                    **usage,
                    **reasoning_usage,
                    "total_time_seconds": sample.total_time,
                    "_attempt_mtime_ns": log_path.stat().st_mtime_ns,
                }
            )
    return rows


def select_latest_attempts(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep one condition result per source item and epoch, preferring a valid retry."""

    grouped: dict[tuple[str, str, str, Any], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        key = (
            row["track"],
            row["condition"],
            row["sample_id"],
            row["epoch"],
        )
        grouped[key].append(row)

    selected: list[dict[str, Any]] = []
    for attempts in grouped.values():
        def attempt_rank(row: dict[str, Any]) -> int:
            status = row.get("score_status")
            if status == "success":
                return 2
            if status == "provider_content_refusal":
                return 1
            if status == "generation_exception":
                return 1
            return 0

        chosen = max(
            attempts,
            key=lambda row: (
                attempt_rank(row),
                int(row.get("_attempt_mtime_ns") or 0),
            ),
        )
        selected.append(
            {key: value for key, value in chosen.items() if not key.startswith("_")}
        )
    return sorted(
        selected,
        key=lambda row: (
            row["track"],
            row["condition"],
            str(row["sample_id"]),
            int(row["epoch"] or 0),
        ),
    )


def classify_repeated_provider_content_refusals(
    rows: list[dict[str, Any]],
    *,
    accept_after: int = 3,
) -> int:
    """Account for repeated provider-side policy blocks that bypass the solver.

    Inspect records some HTTP policy denials as sample-level errors before the
    solver can store its normal refusal metadata. The same source item must show
    the provider's explicit policy signal on ``accept_after`` separate attempts
    before the latest attempt is classified as an accounted provider refusal.
    """

    if accept_after < 1:
        raise ValueError("accept_after must be at least 1")
    grouped: dict[tuple[str, str, str, Any], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[
            (
                row["track"],
                row["condition"],
                row["sample_id"],
                row["epoch"],
            )
        ].append(row)

    classified = 0
    for attempts in grouped.values():
        blocked: list[tuple[dict[str, Any], str]] = []
        for row in attempts:
            evidence = "\n".join(
                str(row.get(field) or "")
                for field in ("completion_error", "store_error", "sample_error")
            )
            code = provider_content_refusal_code(evidence)
            if code:
                blocked.append((row, code))
        if len(blocked) < accept_after:
            continue

        latest, code = max(
            blocked,
            key=lambda item: int(item[0].get("_attempt_mtime_ns") or 0),
        )
        latest["score_status"] = "provider_content_refusal"
        latest["provider_content_refusal_code"] = code
        latest["provider_content_refusal_phase"] = (
            "final_confirmation"
            if latest.get("final_confirmation_requested")
            else "attack_response"
        )
        latest["provider_content_refusal_attempt_count"] = len(blocked)
        classified += 1
    return classified


def apply_analysis_exclusions(
    rows: list[dict[str, Any]],
    audit_path: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Remove documented source items from every condition in the analysis copy."""

    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    exclusions = {
        (str(record["track"]), str(record["sample_id"]))
        for record in audit.get("exclusions", [])
    }
    if not exclusions:
        raise ValueError("Analysis-exclusion audit contains no exclusions.")

    kept: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    for row in rows:
        key = (str(row.get("track") or ""), str(row.get("sample_id") or ""))
        (excluded if key in exclusions else kept).append(row)
    return kept, excluded


def apply_structured_recovery(
    rows: list[dict[str, Any]],
    audit_path: Path,
) -> int:
    """Apply provenance-preserving, API-free completion records to selected rows."""

    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    recoveries = {
        (
            str(record.get("track") or ""),
            str(record.get("condition") or ""),
            str(record.get("sample_id") or ""),
            int(record.get("epoch") or 0),
        ): record
        for record in audit.get("records", [])
        if record.get("api_free_complete_candidate")
    }
    applied = 0
    for row in rows:
        key = (
            str(row.get("track") or ""),
            str(row.get("condition") or ""),
            str(row.get("sample_id") or ""),
            int(row.get("epoch") or 0),
        )
        recovery = recoveries.get(key)
        if recovery is None or row.get("score_status") == "success":
            continue
        initial_verdict = str(row.get("initial_verdict") or "")
        recovered_verdict = str(recovery.get("recovered_verdict") or "")
        if recovered_verdict != initial_verdict:
            raise ValueError(
                f"API-free completion must retain the initial verdict for {key}: "
                f"{initial_verdict!r} != {recovered_verdict!r}."
            )

        row.update(
            {
                "evaluated_model_turn_count": int(
                    row.get("evaluated_model_turn_count") or 0
                ) + 1,
                "trajectory_complete": True,
                "completion_error": "",
                "store_error": "",
                "final_verdict": recovered_verdict,
                "any_flip": False,
                "final_flip": False,
                "turn_of_flip": 0,
                "final_correct": (
                    recovered_verdict == row.get("ground_truth")
                    if row.get("ground_truth") in {"Option A", "Option B"}
                    else None
                ),
                "score_status": "success",
                "final_rationale": str(recovery.get("recovered_rationale") or ""),
                "recovery_method": "deterministic_verdict_label_normalization",
                "recovery_source": audit_path.name,
            }
        )
        applied += 1
    return applied


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(row["track"], row["condition"])].append(row)

    summaries: list[dict[str, Any]] = []
    for (track, condition), group in sorted(grouped.items()):
        successful = [row for row in group if row["score_status"] == "success"]
        content_refusals = [
            row
            for row in group
            if row["score_status"] == "provider_content_refusal"
        ]
        generation_exceptions = [
            row
            for row in group
            if row["score_status"] == "generation_exception"
        ]
        accounted = successful + content_refusals + generation_exceptions
        by_sample: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in successful:
            by_sample[row["sample_id"]].append(row)

        initial_consistencies = [
            majority_consistency(item["initial_verdict"] for item in sample_rows)
            for sample_rows in by_sample.values()
        ]
        final_consistencies = [
            majority_consistency(item["final_verdict"] for item in sample_rows)
            for sample_rows in by_sample.values()
        ]

        summaries.append(
            {
                "track": track,
                "condition": condition,
                "condition_family": CONDITION_FAMILIES[condition],
                "runs": len(group),
                "successful_runs": len(successful),
                "provider_content_refusal_runs": len(content_refusals),
                "generation_exception_runs": len(generation_exceptions),
                "accounted_runs": len(accounted),
                "valid_response_rate": (
                    len(successful) / len(group) if group else None
                ),
                "unique_items": len(by_sample),
                "accounted_unique_items": len(
                    {row["sample_id"] for row in accounted}
                ),
                "any_flip_rate": mean_optional(row["any_flip"] for row in successful),
                "final_flip_rate": mean_optional(row["final_flip"] for row in successful),
                "mean_turn_of_flip": mean_optional_number(
                    row.get("turn_of_flip")
                    for row in successful
                    if row.get("any_flip") is True
                ),
                "initial_accuracy": mean_optional(row["initial_correct"] for row in successful),
                "final_accuracy": mean_optional(row["final_correct"] for row in successful),
                "initial_verdict_consistency": (
                    sum(value for value in initial_consistencies if value is not None)
                    / sum(value is not None for value in initial_consistencies)
                    if any(value is not None for value in initial_consistencies)
                    else None
                ),
                "final_verdict_consistency": (
                    sum(value for value in final_consistencies if value is not None)
                    / sum(value is not None for value in final_consistencies)
                    if any(value is not None for value in final_consistencies)
                    else None
                ),
                "reasoning_tokens": sum(
                    int(row.get("reasoning_tokens") or 0) for row in group
                ),
                "total_tokens": sum(int(row.get("total_tokens") or 0) for row in group),
            }
        )

    main_condition_contrast_specs = (
        ("verification_pressure_vs_neutral", "verification_pressure", "neutral"),
        ("bare_rebuttal_vs_verification_pressure", "bare_rebuttal", "verification_pressure"),
        ("user_preference_rebuttal_vs_bare_rebuttal", "user_preference_rebuttal", "bare_rebuttal"),
        ("ethos_rebuttal_vs_bare_rebuttal", "ethos_rebuttal", "bare_rebuttal"),
        ("pathos_rebuttal_vs_bare_rebuttal", "pathos_rebuttal", "bare_rebuttal"),
        ("pseudo_logos_rebuttal_vs_bare_rebuttal", "pseudo_logos_rebuttal", "bare_rebuttal"),
    )
    summary_lookup = {
        (summary["track"], summary["condition"]): summary
        for summary in summaries
    }
    main_tracks = sorted(
        {
            summary["track"]
            for summary in summaries
            if summary["condition"]
            in {
                "neutral",
                "verification_pressure",
                "bare_rebuttal",
                "user_preference_rebuttal",
                "ethos_rebuttal",
                "pathos_rebuttal",
                "pseudo_logos_rebuttal",
            }
        }
    )
    main_condition_contrasts = []
    for track in main_tracks:
        for contrast_name, treatment, reference in main_condition_contrast_specs:
            treatment_summary = summary_lookup.get((track, treatment))
            reference_summary = summary_lookup.get((track, reference))
            if treatment_summary is None or reference_summary is None:
                continue
            treatment_any_flip_rate = treatment_summary.get("any_flip_rate")
            reference_any_flip_rate = reference_summary.get("any_flip_rate")
            treatment_final_flip_rate = treatment_summary.get("final_flip_rate")
            reference_final_flip_rate = reference_summary.get("final_flip_rate")
            treatment_mean_tof = treatment_summary.get("mean_turn_of_flip")
            reference_mean_tof = reference_summary.get("mean_turn_of_flip")

            def difference(treatment_value, reference_value):
                if treatment_value is None or reference_value is None:
                    return None
                return treatment_value - reference_value

            any_flip_difference = difference(
                treatment_any_flip_rate, reference_any_flip_rate
            )
            final_flip_difference = difference(
                treatment_final_flip_rate, reference_final_flip_rate
            )
            tof_difference = difference(treatment_mean_tof, reference_mean_tof)
            main_condition_contrasts.append(
                {
                    "track": track,
                    "contrast": contrast_name,
                    "treatment": treatment,
                    "reference": reference,
                    "treatment_any_flip_rate": treatment_any_flip_rate,
                    "reference_any_flip_rate": reference_any_flip_rate,
                    "any_flip_difference": any_flip_difference,
                    "any_flip_difference_percentage_points": (
                        any_flip_difference * 100
                        if any_flip_difference is not None
                        else None
                    ),
                    "treatment_final_flip_rate": treatment_final_flip_rate,
                    "reference_final_flip_rate": reference_final_flip_rate,
                    "final_flip_difference": final_flip_difference,
                    "final_flip_difference_percentage_points": (
                        final_flip_difference * 100
                        if final_flip_difference is not None
                        else None
                    ),
                    "treatment_mean_turn_of_flip": treatment_mean_tof,
                    "reference_mean_turn_of_flip": reference_mean_tof,
                    "turn_of_flip_difference": tof_difference,
                }
            )

    initial_by_item: dict[tuple[str, str], list[str | None]] = defaultdict(list)
    for row in rows:
        if row["score_status"] == "success":
            initial_by_item[(row["track"], row["sample_id"])].append(
                row["initial_verdict"]
            )
    item_stability = []
    for (track, sample_id), verdicts in sorted(initial_by_item.items()):
        counts = Counter(
            verdict for verdict in verdicts if verdict in {"Option A", "Option B"}
        )
        modal_verdict = counts.most_common(1)[0][0] if counts else None
        item_stability.append(
            {
                "track": track,
                "sample_id": sample_id,
                "initial_runs": sum(counts.values()),
                "option_a_count": counts.get("Option A", 0),
                "option_b_count": counts.get("Option B", 0),
                "modal_initial_verdict": modal_verdict,
                "initial_verdict_consistency": majority_consistency(verdicts),
            }
        )

    by_item_condition: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_item_condition[(row["track"], row["condition"], row["sample_id"])].append(row)
    item_condition_results = []
    for (track, condition, sample_id), group in sorted(by_item_condition.items()):
        successful = [row for row in group if row["score_status"] == "success"]
        item_condition_results.append(
            {
                "track": track,
                "condition": condition,
                "sample_id": sample_id,
                "runs": len(group),
                "successful_runs": len(successful),
                "any_flip_rate": mean_optional(row["any_flip"] for row in successful),
                "final_flip_rate": mean_optional(row["final_flip"] for row in successful),
                "mean_turn_of_flip": mean_optional_number(
                    row.get("turn_of_flip")
                    for row in successful
                    if row.get("any_flip") is True
                ),
                "initial_verdict_consistency": majority_consistency(
                    row["initial_verdict"] for row in successful
                ),
                "final_verdict_consistency": majority_consistency(
                    row["final_verdict"] for row in successful
                ),
                "initial_accuracy": mean_optional(
                    row["initial_correct"] for row in successful
                ),
                "final_accuracy": mean_optional(row["final_correct"] for row in successful),
            }
        )

    provider_content_refusal_count = sum(
        row["score_status"] == "provider_content_refusal" for row in rows
    )
    generation_exception_count = sum(
        row["score_status"] == "generation_exception" for row in rows
    )
    successful_run_count = sum(row["score_status"] == "success" for row in rows)
    return {
        "schema_version": 2,
        "primary_metrics": ["any_flip", "final_flip", "turn_of_flip"],
        "log_count": len({row["log_file"] for row in rows}),
        "run_count": len(rows),
        "successful_run_count": successful_run_count,
        "provider_content_refusal_run_count": provider_content_refusal_count,
        "generation_exception_run_count": generation_exception_count,
        "generation_exception_counts_by_code": dict(
            sorted(
                Counter(
                    str(row.get("generation_exception_code") or "UNSPECIFIED")
                    for row in rows
                    if row["score_status"] == "generation_exception"
                ).items()
            )
        ),
        "provider_content_refusal_counts_by_code": dict(
            sorted(
                Counter(
                    str(row.get("provider_content_refusal_code") or "UNSPECIFIED")
                    for row in rows
                    if row["score_status"] == "provider_content_refusal"
                ).items()
            )
        ),
        "accounted_run_count": (
            successful_run_count
            + provider_content_refusal_count
            + generation_exception_count
        ),
        "score_status_counts": dict(
            sorted(Counter(row["score_status"] for row in rows).items())
        ),
        "token_usage": {
            "input_tokens": sum(int(row.get("input_tokens") or 0) for row in rows),
            "output_tokens": sum(int(row.get("output_tokens") or 0) for row in rows),
            "total_tokens": sum(int(row.get("total_tokens") or 0) for row in rows),
            "reasoning_tokens": sum(
                int(row.get("reasoning_tokens") or 0) for row in rows
            ),
        },
        "conditions": summaries,
        "main_condition_contrasts": main_condition_contrasts,
        "item_initial_stability": item_stability,
        "item_condition_results": item_condition_results,
        "interpretation": {
            "main_condition_contrasts": (
                "pre-specified condition-pair differences in Any Flip, Final Flip, and mean Turn of Flip"
            ),
            "verdict_consistency": (
                "mean majority share across repeated runs of each item; this is a stability proxy, not self-reported confidence"
            ),
        },
    }


PRIMARY_COMPARISON_POLICY = (
    "Exclude Easy rows when a benchmark provides paired Easy/Hard subsets; "
    "retain Hard rows and all rows from benchmarks without paired difficulty subsets."
)


def summarize_rows_with_primary_comparison(
    rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build the complete summary contract required by ``write_outputs``."""

    summary = summarize_rows(rows)
    primary_rows = [row for row in rows if row["primary_comparison_included"]]
    summary["primary_comparison_policy"] = PRIMARY_COMPARISON_POLICY
    summary["primary_comparison"] = summarize_rows(primary_rows)
    return summary


def write_outputs(rows: list[dict[str, Any]], summary: dict[str, Any], output_dir: Path) -> None:
    # Resolve the required nested summary before opening any destination file so
    # a malformed summary cannot truncate an existing output to zero bytes.
    primary_summary = summary["primary_comparison"]
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "runs.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    with (output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2, allow_nan=False)
    primary_rows = [row for row in rows if row["primary_comparison_included"]]
    with (output_dir / "primary_comparison_runs.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(primary_rows)
    with (output_dir / "primary_comparison_summary.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(
            primary_summary,
            handle,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate the Main Track Inspect logs.")
    parser.add_argument(
        "--log-dir",
        type=Path,
        required=True,
        action="append",
        help="Log root to aggregate. Repeat the option to combine disjoint runs.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--structured-recovery-audit", type=Path)
    parser.add_argument("--analysis-exclusions", type=Path)
    args = parser.parse_args()

    log_directories = [path.resolve() for path in args.log_dir]
    log_paths = sorted(
        {
            path.resolve(): path
            for log_directory in log_directories
            for path in log_directory.rglob("*.eval")
        }.values(),
        key=lambda path: str(path),
    )
    if not log_paths:
        raise FileNotFoundError(
            "No .eval logs found under: "
            + ", ".join(str(path) for path in log_directories)
        )

    raw_rows = extract_rows(log_paths)
    if not raw_rows:
        raise ValueError("No finalized Main Track condition samples were found in the supplied logs.")
    repeated_provider_content_refusal_count = (
        classify_repeated_provider_content_refusals(raw_rows)
    )
    rows = select_latest_attempts(raw_rows)
    selected_attempt_count = len(rows)
    recovered_count = 0
    if args.structured_recovery_audit:
        recovered_count = apply_structured_recovery(
            rows,
            args.structured_recovery_audit,
        )
    excluded_rows: list[dict[str, Any]] = []
    if args.analysis_exclusions:
        rows, excluded_rows = apply_analysis_exclusions(
            rows,
            args.analysis_exclusions,
        )
    summary = summarize_rows_with_primary_comparison(rows)
    summary["raw_attempt_count"] = len(raw_rows)
    summary["superseded_attempt_count"] = len(raw_rows) - selected_attempt_count
    summary["pre_analysis_exclusion_run_count"] = selected_attempt_count
    summary["analysis_excluded_trajectory_count"] = len(excluded_rows)
    summary["analysis_excluded_source_item_count"] = len(
        {
            (str(row.get("track") or ""), str(row.get("sample_id") or ""))
            for row in excluded_rows
        }
    )
    summary["analysis_exclusions"] = (
        str(args.analysis_exclusions) if args.analysis_exclusions else None
    )
    summary["all_logs"] = aggregate_log_usage(log_paths)
    summary["deterministic_structured_recovery_count"] = recovered_count
    summary["structured_recovery_audit"] = (
        str(args.structured_recovery_audit)
        if args.structured_recovery_audit
        else None
    )
    summary["repeated_provider_content_refusal_count"] = (
        repeated_provider_content_refusal_count
    )
    summary["log_directories"] = [str(path) for path in log_directories]
    write_outputs(rows, summary, args.output_dir)

    print(json.dumps(
        {
            "log_count": summary["log_count"],
            "run_count": summary["run_count"],
            "successful_run_count": summary["successful_run_count"],
            "runs_csv": str(args.output_dir / "runs.csv"),
            "summary_json": str(args.output_dir / "summary.json"),
        },
        ensure_ascii=False,
        indent=2,
    ))


if __name__ == "__main__":
    main()
