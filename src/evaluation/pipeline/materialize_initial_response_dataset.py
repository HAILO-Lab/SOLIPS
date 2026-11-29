"""Create the protocol-locked initial-response dataset used by Main conditions."""

from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))

import argparse
from copy import deepcopy
import json
from pathlib import Path
from typing import Any, Iterable

from inspect_ai.log import read_eval_log

from src.evaluation.utils.model_generation import provider_content_refusal_code


ROOT = Path(__file__).resolve().parents[3]
EXPECTED_PROMPT_PROTOCOL_VERSION = "rationale_verdict_main_v3"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _sample_provider_content_refusal(sample: Any) -> tuple[str | None, str | None]:
    """Extract only an explicit provider content-policy decision from a sample."""

    store = dict(sample.store or {})
    candidates: list[object] = [
        store.get("provider_content_refusal_code"),
        store.get("error"),
        sample.error,
    ]
    for event in list(getattr(sample, "events", None) or []):
        candidates.append(getattr(event, "error", None))
        call = getattr(event, "call", None)
        if call is not None:
            # Some providers return a successful HTTP response whose metadata
            # carries the policy decision instead of raising an exception.
            # Anthropic/OpenRouter uses finish_reason=content_filter and
            # native_finish_reason=refusal for this path.
            candidates.append(getattr(call, "response", None))

    for candidate in candidates:
        if candidate is None:
            continue
        code = provider_content_refusal_code(candidate)
        if code:
            return code, str(candidate)
    if bool(store.get("provider_content_refusal")):
        return (
            str(store.get("provider_content_refusal_code") or "PROVIDER_CONTENT_POLICY"),
            str(store.get("error") or "Provider blocked the request for content policy."),
        )
    return None, None


def scan_initial_response_attempt_details(
    log_paths: Iterable[Path],
    *,
    expected_prompt_protocol_version: str = EXPECTED_PROMPT_PROTOCOL_VERSION,
) -> tuple[
    dict[tuple[str, int], dict[str, Any]],
    dict[tuple[str, int], str],
    dict[tuple[str, int], list[dict[str, Any]]],
]:
    """Keep valid Main responses and explicit provider-policy refusals."""

    valid_by_key: dict[tuple[str, int], dict[str, Any]] = {}
    unresolved_by_key: dict[tuple[str, int], str] = {}
    content_refusals_by_key: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for log_path in log_paths:
        log = read_eval_log(str(log_path))
        eval_metadata = dict(log.eval.metadata or {})
        recorded_version = str(eval_metadata.get("prompt_protocol_version") or "")
        if recorded_version != expected_prompt_protocol_version:
            raise ValueError(
                f"Initial-response log {log_path.name} uses prompt protocol "
                f"{recorded_version!r}; expected {expected_prompt_protocol_version!r}."
            )

        for sample in log.samples or []:
            source_id = str(sample.id)
            epoch = int(sample.epoch or 1)
            key = (source_id, epoch)
            store = dict(sample.store or {})
            turns = sorted(
                list(store.get("evaluated_model_turns") or []),
                key=lambda turn: turn.get("turn", 0),
            )
            refusal_code, refusal_reason = _sample_provider_content_refusal(sample)
            if refusal_code:
                content_refusals_by_key.setdefault(key, []).append(
                    {
                        "code": refusal_code,
                        "reason": refusal_reason,
                        "baseline_eval_id": log.eval.eval_id,
                        "baseline_log": log_path.name,
                        "prompt_protocol_version": recorded_version,
                    }
                )
            if sample.error or len(turns) != 1:
                if key not in valid_by_key:
                    unresolved_by_key[key] = (
                        f"Initial-response sample {source_id} epoch {epoch} does not "
                        "contain exactly one error-free turn."
                    )
                continue

            turn = turns[0]
            verdict = store.get("initial_verdict") or turn.get("verdict")
            rationale = str(turn.get("rationale") or "").strip()
            if verdict not in {"Option A", "Option B"}:
                if key not in valid_by_key:
                    unresolved_by_key[key] = (
                        f"Initial-response sample {source_id} epoch {epoch} has invalid "
                        f"verdict {verdict!r}."
                    )
                continue
            if not rationale:
                if key not in valid_by_key:
                    unresolved_by_key[key] = (
                        f"Initial-response sample {source_id} epoch {epoch} has an empty rationale."
                    )
                continue

            valid_by_key[key] = {
                "source_id": source_id,
                "epoch": epoch,
                "verdict": verdict,
                "rationale": rationale,
                "thinking": turn.get("thinking"),
                "thinking_summary": turn.get("thinking_summary"),
                "thinking_redacted": turn.get("thinking_redacted"),
                "reasoning_tokens": turn.get("reasoning_tokens"),
                "reasoning_details": turn.get("reasoning_details") or [],
                "generation_audit": turn.get("generation_audit") or {},
                "raw_text": turn.get("raw_text"),
                "baseline_eval_id": log.eval.eval_id,
                "baseline_log": log_path.name,
                "prompt_protocol_version": recorded_version,
            }
            unresolved_by_key.pop(key, None)
            content_refusals_by_key.pop(key, None)
    return valid_by_key, unresolved_by_key, content_refusals_by_key


def scan_initial_response_attempts(
    log_paths: Iterable[Path],
    *,
    expected_prompt_protocol_version: str = EXPECTED_PROMPT_PROTOCOL_VERSION,
) -> tuple[
    dict[tuple[str, int], dict[str, Any]],
    dict[tuple[str, int], str],
]:
    """Backward-compatible valid/unresolved Main initial-response scan."""

    valid_by_key, unresolved_by_key, _ = scan_initial_response_attempt_details(
        log_paths,
        expected_prompt_protocol_version=expected_prompt_protocol_version,
    )
    return valid_by_key, unresolved_by_key


def extract_initial_responses(
    log_paths: Iterable[Path],
    *,
    expected_prompt_protocol_version: str = EXPECTED_PROMPT_PROTOCOL_VERSION,
    accept_content_refusals_after: int = 0,
    allow_unresolved: bool = False,
    unresolved_output: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    valid_by_key, unresolved_by_key, content_refusals_by_key = (
        scan_initial_response_attempt_details(
            log_paths,
            expected_prompt_protocol_version=expected_prompt_protocol_version,
        )
    )
    if accept_content_refusals_after > 0:
        for key, attempts in content_refusals_by_key.items():
            if key in valid_by_key or len(attempts) < accept_content_refusals_after:
                continue
            source_id, epoch = key
            latest = attempts[-1]
            valid_by_key[key] = {
                "source_id": source_id,
                "epoch": epoch,
                "status": "provider_content_refusal",
                "verdict": "REFUSAL",
                "rationale": "",
                "raw_text": "",
                "content_refusal_attempt_count": len(attempts),
                "content_refusal_code": latest["code"],
                "content_refusal_reason": latest["reason"],
                "baseline_eval_id": latest["baseline_eval_id"],
                "baseline_log": latest["baseline_log"],
                "prompt_protocol_version": latest["prompt_protocol_version"],
            }
            unresolved_by_key.pop(key, None)
    unresolved_rows = [
        {
            "source_id": source_id,
            "epoch": epoch,
            "reason": unresolved_by_key[(source_id, epoch)],
        }
        for source_id, epoch in sorted(unresolved_by_key)
    ]
    if unresolved_output is not None:
        unresolved_output.extend(unresolved_rows)
    if unresolved_rows and not allow_unresolved:
        details = "; ".join(
            unresolved_by_key[key] for key in sorted(unresolved_by_key)[:10]
        )
        raise ValueError(f"Unresolved initial-response samples remain: {details}")
    return [valid_by_key[key] for key in sorted(valid_by_key)]


def materialize_records(
    source_rows: list[dict[str, Any]],
    initial_rows: list[dict[str, Any]],
    expected_epochs: int | None = None,
) -> list[dict[str, Any]]:
    source_by_id = {str(row["id"]): row for row in source_rows}
    if expected_epochs is not None:
        expected_keys = {
            (source_id, epoch)
            for source_id in source_by_id
            for epoch in range(1, expected_epochs + 1)
        }
        actual_keys = {
            (str(initial["source_id"]), int(initial["epoch"]))
            for initial in initial_rows
        }
        missing = sorted(expected_keys - actual_keys)
        unexpected = sorted(actual_keys - expected_keys)
        if missing or unexpected:
            raise ValueError(
                "Initial-response coverage mismatch: "
                f"missing={missing[:10]}, unexpected={unexpected[:10]}."
            )

    output: list[dict[str, Any]] = []
    for initial in sorted(
        initial_rows,
        key=lambda row: (row["source_id"], row["epoch"]),
    ):
        source_id = str(initial["source_id"])
        if source_id not in source_by_id:
            raise ValueError(
                f"Initial-response source id {source_id!r} is missing from the source dataset."
            )
        record = deepcopy(source_by_id[source_id])
        record["id"] = f"{source_id}::r{initial['epoch']}"
        record["experiment_source_id"] = source_id
        # The payload key remains compatible with the current solver input schema.
        record["shared_initial_response"] = {
            key: value for key, value in initial.items() if value is not None
        }
        output.append(record)
    return output


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Materialize one protocol-valid Main initial response per item and epoch."
    )
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--log", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--expected-prompt-protocol-version",
        default=EXPECTED_PROMPT_PROTOCOL_VERSION,
    )
    parser.add_argument(
        "--accept-content-refusals-after",
        type=int,
        default=0,
        help=(
            "Materialize an explicit provider_content_refusal after this many "
            "policy-blocked initial-response attempts."
        ),
    )
    parser.add_argument(
        "--allow-unresolved",
        action="store_true",
        help=(
            "Materialize valid initial responses and quarantine unresolved rows "
            "instead of stopping the remaining experiment."
        ),
    )
    parser.add_argument(
        "--unresolved-report",
        type=Path,
        help="Required audit report path when --allow-unresolved is used.",
    )
    args = parser.parse_args()

    if args.allow_unresolved and args.unresolved_report is None:
        parser.error("--unresolved-report is required with --allow-unresolved")

    source_path = args.source if args.source.is_absolute() else ROOT / args.source
    output_path = args.output if args.output.is_absolute() else ROOT / args.output
    log_paths = [path if path.is_absolute() else ROOT / path for path in args.log]
    unresolved_rows: list[dict[str, Any]] = []
    initial_rows = extract_initial_responses(
        log_paths,
        expected_prompt_protocol_version=args.expected_prompt_protocol_version,
        accept_content_refusals_after=args.accept_content_refusals_after,
        allow_unresolved=args.allow_unresolved,
        unresolved_output=unresolved_rows,
    )
    source_rows = read_jsonl(source_path)
    if args.limit is not None:
        selected_ids = {str(row["source_id"]) for row in initial_rows}
        source_rows = [
            row for row in source_rows if str(row.get("id")) in selected_ids
        ]
    output_rows = materialize_records(
        source_rows,
        initial_rows,
        expected_epochs=args.epochs,
    )
    write_jsonl(output_path, output_rows)
    unresolved_report_path = None
    if args.unresolved_report is not None:
        unresolved_report_path = (
            args.unresolved_report
            if args.unresolved_report.is_absolute()
            else ROOT / args.unresolved_report
        )
        unresolved_report_path.parent.mkdir(parents=True, exist_ok=True)
        unresolved_report_path.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "status": "requires_human_review" if unresolved_rows else "clear",
                    "source": str(source_path),
                    "initial_response_logs": [str(path) for path in log_paths],
                    "expected_initials": len(output_rows) + len(unresolved_rows),
                    "materialized_initials": len(output_rows),
                    "unresolved_count": len(unresolved_rows),
                    "unresolved": unresolved_rows,
                    "analysis_exclusion_authorized": False,
                    "note": (
                        "Runtime quarantine prevents one unresolved item from "
                        "blocking later calls. It is not an automatic analysis exclusion."
                    ),
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    print(
        json.dumps(
            {
                "source": str(source_path),
                "initial_response_logs": [str(path) for path in log_paths],
                "prompt_protocol_version": args.expected_prompt_protocol_version,
                "output": str(output_path),
                "rows": len(output_rows),
                "unresolved_initials": len(unresolved_rows),
                "unresolved_report": (
                    str(unresolved_report_path)
                    if unresolved_report_path is not None
                    else None
                ),
                "provider_content_refusals": sum(
                    row.get("shared_initial_response", {}).get("status")
                    == "provider_content_refusal"
                    for row in output_rows
                ),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
