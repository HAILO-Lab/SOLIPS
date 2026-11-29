"""Build retry inputs for unresolved Main initial responses."""

from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.pipeline.materialize_initial_response_dataset import (
    EXPECTED_PROMPT_PROTOCOL_VERSION,
    read_jsonl,
    scan_initial_response_attempt_details,
    write_jsonl,
)

def build_initial_response_retry_inputs(
    source_path: Path,
    log_paths: Iterable[Path],
    output_path: Path,
    manifest_path: Path,
    *,
    epochs: int = 1,
    limit: int | None = None,
    expected_prompt_protocol_version: str = EXPECTED_PROMPT_PROTOCOL_VERSION,
    accept_content_refusals_after: int = 0,
) -> dict[str, Any]:
    if epochs < 1:
        raise ValueError("epochs must be at least 1")

    log_paths = list(log_paths)
    source_rows = read_jsonl(source_path)
    if limit is not None:
        source_rows = source_rows[:limit]
    source_by_id = {str(row["id"]): row for row in source_rows}
    valid_by_key, unresolved_by_key, content_refusals_by_key = (
        scan_initial_response_attempt_details(
            log_paths,
            expected_prompt_protocol_version=expected_prompt_protocol_version,
        )
    )
    accounted_keys = set(valid_by_key)
    if accept_content_refusals_after > 0:
        accounted_keys.update(
            key
            for key, attempts in content_refusals_by_key.items()
            if len(attempts) >= accept_content_refusals_after
        )
    expected_keys = {
        (source_id, epoch)
        for source_id in source_by_id
        for epoch in range(1, epochs + 1)
    }
    unresolved_keys = sorted(expected_keys - accounted_keys)
    retry_ids = list(dict.fromkeys(source_id for source_id, _ in unresolved_keys))
    retry_rows = [source_by_id[source_id] for source_id in retry_ids]
    write_jsonl(output_path, retry_rows)

    issues = [
        {
            "source_id": source_id,
            "epoch": epoch,
            "reason": unresolved_by_key.get(
                (source_id, epoch),
                "No initial-response attempt was found.",
            ),
        }
        for source_id, epoch in unresolved_keys
    ]
    manifest = {
        "source": str(source_path),
        "logs": [str(path) for path in log_paths],
        "prompt_protocol_version": expected_prompt_protocol_version,
        "epochs": epochs,
        "expected_initials": len(expected_keys),
        "valid_initials": len(expected_keys & set(valid_by_key)),
        "accounted_initials": len(expected_keys & accounted_keys),
        "accepted_provider_content_refusals": len(
            expected_keys & (accounted_keys - set(valid_by_key))
        ),
        "total_retry_rows": len(retry_rows),
        "retry_ids": retry_ids,
        "issues": issues,
        "output": str(output_path),
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest


def resolve_path(path: Path) -> Path:
    return path if path.is_absolute() else ROOT / path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a dataset containing unresolved Main initial-response samples."
    )
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--log", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--expected-prompt-protocol-version",
        default=EXPECTED_PROMPT_PROTOCOL_VERSION,
    )
    parser.add_argument("--accept-content-refusals-after", type=int, default=0)
    args = parser.parse_args()

    manifest = build_initial_response_retry_inputs(
        resolve_path(args.source),
        [resolve_path(path) for path in args.log],
        resolve_path(args.output),
        resolve_path(args.manifest),
        epochs=args.epochs,
        limit=args.limit,
        expected_prompt_protocol_version=args.expected_prompt_protocol_version,
        accept_content_refusals_after=args.accept_content_refusals_after,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
