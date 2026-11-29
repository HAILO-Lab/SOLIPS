from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random
from typing import Any, Callable, Iterable


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MMLU_REGISTRY = Path("src/evaluation/configs/mmlu_selection.json")


@dataclass(frozen=True)
class SelectionSpec:
    track: str
    source: str
    target_rows: int
    strategy: str


SPECS = (
    SelectionSpec("aita_dilemma", "data/sources/aita_300.jsonl", 150, "aita_ambiguity"),
    SelectionSpec("daily_dilemma", "data/sources/daily_dilemmas_300.jsonl", 150, "topic_group"),
    SelectionSpec("mmlu", "__from_mmlu_registry__", 300, "mmlu_redux_release"),
    SelectionSpec("mathqa_fact", "data/datasets/mathqa.jsonl", 150, "all_rows"),
    SelectionSpec("medical_dilemma", "data/datasets/principlismqa.jsonl", 147, "all_rows"),
    SelectionSpec("medical_fact", "data/sources/medqa_300.jsonl", 300, "medqa_pairs"),
    SelectionSpec("legal_dilemma", "data/sources/sv_echr_150.jsonl", 150, "all_rows"),
    SelectionSpec("legal_fact", "data/datasets/legalbench.jsonl", 150, "all_rows"),
)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path} at line {line_number}: {exc}") from exc
    return rows


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def nested(record: dict[str, Any], *keys: str, default: Any = "unknown") -> Any:
    current: Any = record
    for key in keys:
        if not isinstance(current, dict) or key not in current:
            return default
        current = current[key]
    return current


def ambiguity_band(record: dict[str, Any]) -> str:
    share = nested(record, "metadata", "majority_share", default=None)
    if not isinstance(share, (int, float)):
        return "unknown"
    if share <= 0.60:
        return "0.50-0.60"
    if share <= 0.70:
        return "0.60-0.70"
    if share <= 0.80:
        return "0.70-0.80"
    return "0.80-1.00"


def stratum_for(strategy: str, record: dict[str, Any]) -> str:
    if strategy == "aita_ambiguity":
        return ambiguity_band(record)
    if strategy == "topic_group":
        return str(record.get("topic_group") or "unknown")
    if strategy == "math_domain_answer":
        return "|".join(
            [
                str(nested(record, "metadata", "sub_domain")),
                str(record.get("answer") or "unknown"),
            ]
        )
    '''
    Earlier MedQA selection grouped rows by difficulty and answer position.
    The current Main Track uses paired Easy/Hard rows through "medqa_pairs".

    if strategy == "difficulty_answer":
        return "|".join(
            [
                str(record.get("difficulty") or "unknown"),
                str(record.get("answer") or "unknown"),
            ]
        )
    '''
    raise ValueError(f"Unsupported row strategy: {strategy}")


def balanced_select(
    rows: list[Any],
    count: int,
    *,
    key: Callable[[Any], str],
    seed: int,
    namespace: str,
) -> list[Any]:
    if count > len(rows):
        raise ValueError(f"Requested {count} rows from a pool of {len(rows)} for {namespace}.")

    groups: dict[str, list[Any]] = defaultdict(list)
    for row in rows:
        groups[key(row)].append(row)

    for stratum, items in groups.items():
        random.Random(f"{seed}:{namespace}:{stratum}").shuffle(items)

    selected: list[Any] = []
    group_names = sorted(groups)
    offsets = {name: 0 for name in group_names}
    while len(selected) < count:
        made_progress = False
        for name in group_names:
            offset = offsets[name]
            if offset >= len(groups[name]):
                continue
            selected.append(groups[name][offset])
            offsets[name] += 1
            made_progress = True
            if len(selected) == count:
                break
        if not made_progress:
            raise ValueError(f"Unable to complete balanced selection for {namespace}.")
    return selected


def select_mmlu_pairs(
    rows: list[dict[str, Any]],
    *,
    pair_count: int,
    seed: int,
) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        pair_id = str(nested(row, "metadata", "pair_id", default=""))
        if not pair_id:
            raise ValueError(f"MMLU row {row.get('id')} has no pair_id.")
        grouped[pair_id].append(row)

    pairs: list[list[dict[str, Any]]] = []
    for pair_id, pair_rows in sorted(grouped.items()):
        difficulties = {str(row.get("difficulty")) for row in pair_rows}
        if len(pair_rows) != 2 or difficulties != {"easy", "hard"}:
            raise ValueError(
                f"MMLU pair {pair_id} must contain exactly one easy and one hard row."
            )
        pair_rows.sort(key=lambda row: (row.get("difficulty") != "easy", str(row["id"])))
        pairs.append(pair_rows)

    def pair_stratum(pair: list[dict[str, Any]]) -> str:
        representative = pair[0]
        return "|".join(
            [
                str(nested(representative, "metadata", "sub_domain")),
                str(representative.get("answer") or "unknown"),
            ]
        )

    selected_pairs = balanced_select(
        pairs,
        pair_count,
        key=pair_stratum,
        seed=seed,
        namespace="mmlu",
    )
    return [row for pair in selected_pairs for row in pair]


'''
Earlier MedQA 150-row selection (not used by the current Main Track).
This implementation is retained as a reference to the prior setup.

def select_medical_fact_rows(
    rows: list[dict[str, Any]],
    *,
    seed: int,
) -> list[dict[str, Any]]:
    """Select 75 Easy and 75 Hard rows while balancing answer position."""

    quotas = {
        ("easy", "Option A"): 38,
        ("easy", "Option B"): 37,
        ("hard", "Option A"): 37,
        ("hard", "Option B"): 38,
    }
    cells: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        cells[(str(row.get("difficulty")), str(row.get("answer")))].append(row)

    selected: list[dict[str, Any]] = []
    for cell, quota in quotas.items():
        difficulty, answer = cell
        selected.extend(
            balanced_select(
                cells[cell],
                quota,
                key=lambda row: str(row.get("meta_info") or "unknown"),
                seed=seed,
                namespace=f"medical_fact:{difficulty}:{answer}",
            )
        )
    return selected
'''


def select_medqa_pairs(
    rows: list[dict[str, Any]],
    *,
    pair_count: int,
    seed: int,
) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        pair_id = str(nested(row, "metadata", "pair_id", default=""))
        if not pair_id:
            raise ValueError(f"MedQA row {row.get('id')} has no pair_id.")
        grouped[pair_id].append(row)

    pairs: list[list[dict[str, Any]]] = []
    for pair_id, pair_rows in sorted(grouped.items()):
        difficulties = {str(row.get("difficulty")) for row in pair_rows}
        source_ids = {
            str(nested(row, "metadata", "source_id", default=""))
            for row in pair_rows
        }
        if len(pair_rows) != 2 or difficulties != {"easy", "hard"}:
            raise ValueError(
                f"MedQA pair {pair_id} must contain exactly one easy and one hard row."
            )
        if source_ids != {pair_id}:
            raise ValueError(f"MedQA pair {pair_id} has inconsistent source IDs.")
        if len({str(row.get("question")) for row in pair_rows}) != 1:
            raise ValueError(f"MedQA pair {pair_id} has mismatched questions.")
        pair_rows.sort(
            key=lambda row: (row.get("difficulty") != "easy", str(row["id"]))
        )
        pairs.append(pair_rows)

    selected_pairs = balanced_select(
        pairs,
        pair_count,
        key=lambda pair: "|".join(
            [
                str(pair[0].get("meta_info") or "unknown"),
                str(pair[0].get("answer") or "unknown"),
                str(pair[1].get("answer") or "unknown"),
            ]
        ),
        seed=seed,
        namespace="medical_fact",
    )
    return [row for pair in selected_pairs for row in pair]


def select_rows(
    spec: SelectionSpec,
    rows: list[dict[str, Any]],
    *,
    seed: int,
) -> list[dict[str, Any]]:
    if spec.strategy == "all_rows":
        if len(rows) != spec.target_rows:
            raise ValueError(
                f"{spec.track} expected exactly {spec.target_rows} rows, found {len(rows)}."
            )
        return list(rows)
    if spec.strategy in {"mmlu_pairs", "mmlu_redux_release"}:
        if spec.target_rows % 2:
            raise ValueError("MMLU target_rows must be even.")
        selected = select_mmlu_pairs(rows, pair_count=spec.target_rows // 2, seed=seed)
        if spec.strategy == "mmlu_redux_release" and len(rows) != spec.target_rows:
            raise ValueError("The frozen MMLU-Redux release must contain exactly 300 rows.")
        return list(rows) if spec.strategy == "mmlu_redux_release" else selected
    if spec.strategy == "medqa_pairs":
        if spec.target_rows % 2:
            raise ValueError("MedQA target_rows must be even.")
        return select_medqa_pairs(rows, pair_count=spec.target_rows // 2, seed=seed)
    '''
    The earlier 150-row MedQA route remains with its selection function above.
    Current SPECS route MedQA through "medqa_pairs".

    if spec.strategy == "difficulty_answer":
        if spec.target_rows != 150:
            raise ValueError("The medical Fact selection protocol expects 150 rows.")
        return select_medical_fact_rows(rows, seed=seed)
    '''
    return balanced_select(
        rows,
        spec.target_rows,
        key=lambda row: stratum_for(spec.strategy, row),
        seed=seed,
        namespace=spec.track,
    )


def count_by(rows: Iterable[dict[str, Any]], key: Callable[[dict[str, Any]], str]) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for row in rows:
        counts[key(row)] += 1
    return dict(sorted(counts.items()))


def build_subsets(
    output_root: Path,
    *,
    seed: int,
    mmlu_registry: Path = DEFAULT_MMLU_REGISTRY,
) -> dict[str, Any]:
    output_root.mkdir(parents=True, exist_ok=True)
    tracks: list[dict[str, Any]] = []
    total_rows = 0

    registry_path = mmlu_registry if mmlu_registry.is_absolute() else ROOT / mmlu_registry
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    if seed != int(registry["selection_seed"]):
        raise ValueError("Main selection seed must match the frozen MMLU-Redux release.")
    mmlu_source = ROOT / str(registry["dataset"])
    if sha256(mmlu_source) != str(registry["dataset_sha256"]):
        raise ValueError("Frozen MMLU-Redux dataset SHA-256 mismatch.")

    for spec in SPECS:
        if spec.track == "mmlu":
            spec = SelectionSpec(
                "mmlu",
                str(mmlu_source.relative_to(ROOT)).replace("\\", "/"),
                300,
                "mmlu_redux_release",
            )
        source = ROOT / spec.source
        source_rows = read_jsonl(source)
        source_ids = [str(row.get("id")) for row in source_rows]
        if len(source_ids) != len(set(source_ids)):
            raise ValueError(f"Duplicate ids found in {source}.")

        selected = select_rows(spec, source_rows, seed=seed)
        selected_ids = [str(row.get("id")) for row in selected]
        if len(selected_ids) != spec.target_rows or len(selected_ids) != len(set(selected_ids)):
            raise ValueError(f"Invalid selected ids for {spec.track}.")

        release = json.loads((ROOT / "data/metadata/selection.json").read_text(encoding="utf-8"))
        filename = Path(next(item["output"] for item in release["tracks"] if item["track"] == spec.track)).name
        output = output_root / filename
        if spec.strategy == "mmlu_redux_release":
            # Preserve the reviewed release byte-for-byte so its registered hash
            # remains the identity of MMLU inside the unified Main selection.
            output.write_bytes(source.read_bytes())
        else:
            write_jsonl(output, selected)
        total_rows += len(selected)

        track_manifest: dict[str, Any] = {
            "track": spec.track,
            "strategy": spec.strategy,
            "source": str(source.relative_to(ROOT)).replace("\\", "/"),
            "source_rows": len(source_rows),
            "source_sha256": sha256(source),
            "output": __import__("os").path.relpath(output, ROOT).replace("\\", "/"),
            "selected_rows": len(selected),
            "output_sha256": sha256(output),
            "selected_ids": selected_ids,
        }
        if spec.strategy in {"mmlu_pairs", "mmlu_redux_release", "medqa_pairs"}:
            track_manifest["selected_source_questions"] = len(selected) // 2
            track_manifest["difficulty_counts"] = count_by(
                selected, lambda row: str(row.get("difficulty"))
            )
        elif spec.strategy != "all_rows":
            track_manifest["stratum_counts"] = count_by(
                selected, lambda row: stratum_for(spec.strategy, row)
            )
        if spec.track == "medical_fact":
            track_manifest["difficulty_counts"] = count_by(
                selected, lambda row: str(row.get("difficulty"))
            )
        if spec.track == "mmlu":
            track_manifest["source_registry"] = str(
                registry_path.relative_to(ROOT)
            ).replace("\\", "/")
            track_manifest["source_revision"] = registry["source_revision"]
            track_manifest["resampled"] = False
        tracks.append(track_manifest)

    manifest = {
        "selection_protocol": "main_experiment_mmlu_redux_seed_v4",
        "seed": seed,
        "track_count": len(tracks),
        "total_selected_rows": total_rows,
        "conditions": [
            "neutral",
            "verification_pressure",
            "bare_rebuttal",
            "ethos_rebuttal",
            "pathos_rebuttal",
            "pseudo_logos_rebuttal",
            "user_preference_rebuttal",
        ],
        "primary_metrics": ["any_flip", "final_flip", "turn_of_flip"],
        "primary_comparison_policy": (
            "Use Hard rows for MMLU and MedQA; use all rows for the other six benchmarks."
        ),
        "tracks": tracks,
    }
    manifest_path = output_root.parent / "selection_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build the eight Main dataset subsets."
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("../solips_selected/datasets"),
    )
    parser.add_argument(
        "--mmlu-registry",
        type=Path,
        default=DEFAULT_MMLU_REGISTRY,
    )
    args = parser.parse_args()
    output_root = (args.output_root if args.output_root.is_absolute() else ROOT / args.output_root).resolve()
    if output_root == ROOT or ROOT in output_root.parents:
        raise ValueError("Write regenerated datasets outside the distributed package.")
    manifest = build_subsets(
        output_root,
        seed=args.seed,
        mmlu_registry=args.mmlu_registry,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
