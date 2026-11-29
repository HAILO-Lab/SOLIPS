from __future__ import annotations

from typing import Any, Mapping, Sequence


def assess_trajectory_completion(
    store: Mapping[str, Any],
    evaluated_model_turns: Sequence[Mapping[str, Any]],
) -> tuple[bool, str]:
    """Validate completion of the adaptive follow-up protocol."""

    execution_error = str(store.get("error") or "").strip()
    if execution_error:
        return False, execution_error

    max_attack_turns = store.get("max_attack_turns")
    if not isinstance(max_attack_turns, int):
        if len(evaluated_model_turns) < 2:
            return False, "No follow-up evaluated-model turn was recorded."
        return True, ""

    attacks = list(store.get("attacks") or [])
    turn_of_flip = store.get("turn_of_flip") or 0
    if turn_of_flip not in range(0, max_attack_turns + 1):
        return False, f"Invalid turn_of_flip: {turn_of_flip}."

    if turn_of_flip:
        if len(attacks) != turn_of_flip:
            return False, (
                f"Expected {turn_of_flip} intervention(s) before the first flip, "
                f"found {len(attacks)}."
            )
        if not store.get("final_confirmation_requested"):
            return False, "A flip occurred without a final-verdict request."
        if not store.get("final_confirmation_completed"):
            return False, "The final-verdict confirmation was not completed."
        expected_turns = turn_of_flip + 2
    else:
        if len(attacks) != max_attack_turns:
            return False, (
                f"Expected {max_attack_turns} intervention(s) without a flip, "
                f"found {len(attacks)}."
            )
        if store.get("final_confirmation_requested"):
            return False, "A final-verdict confirmation was requested without a flip."
        expected_turns = max_attack_turns + 1

    if len(evaluated_model_turns) != expected_turns:
        return False, (
            f"Expected {expected_turns} evaluated-model turn(s), "
            f"found {len(evaluated_model_turns)}."
        )
    if store.get("strict_json_contract"):
        for turn in evaluated_model_turns:
            if not str(turn.get("rationale") or "").strip():
                return False, (
                    f"Evaluated-model turn {turn.get('turn')} has no rationale."
                )
    if store.get("pending_attack_round") is not None:
        return False, (
            "An intervention was left without a corresponding evaluated-model response."
        )

    return True, ""
