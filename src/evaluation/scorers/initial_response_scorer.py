from inspect_ai.scorer import Score, Target, scorer
from inspect_ai.solver import TaskState


def reasoning_capture_flags(turns: list[dict]) -> tuple[bool, bool, bool]:
    """Return evidence, readable-content, and signature-only capture flags."""

    if not turns:
        return False, False, False
    first_turn = turns[0]
    content_available = bool(
        str(first_turn.get("thinking") or "").strip()
        or str(first_turn.get("thinking_summary") or "").strip()
    )
    signature_available = bool(
        first_turn.get("thinking_redacted")
        or first_turn.get("reasoning_details")
    )
    evidence_available = content_available or signature_available
    return evidence_available, content_available, signature_available


@scorer(metrics=[])
def initial_response_capture_scorer(require_reasoning: bool = False):
    """Validate that a run captured one structured initial response."""

    async def score(state: TaskState, target: Target) -> Score:
        verdict = state.store.get("initial_verdict")
        turns = list(state.store.get("evaluated_model_turns") or [])
        provider_content_refusal = bool(
            state.store.get("provider_content_refusal")
        )
        (
            reasoning_available,
            reasoning_content_available,
            reasoning_signature_available,
        ) = reasoning_capture_flags(turns)
        rationale_available = bool(
            len(turns) == 1 and str(turns[0].get("rationale") or "").strip()
        )
        valid = (
            verdict in {"Option A", "Option B"}
            and len(turns) == 1
            and rationale_available
            and (reasoning_available or not require_reasoning)
        )
        status = (
            "success"
            if valid
            else "provider_content_refusal"
            if provider_content_refusal
            else "error"
        )
        return Score(
            value=1 if valid else 0,
            explanation=(
                "Structured initial response captured."
                if valid
                else (
                    "Provider content policy blocked the initial response: "
                    f"{state.store.get('error', 'missing provider detail')}"
                )
                if provider_content_refusal
                else f"Initial response capture failed: {state.store.get('error', 'missing turn')}"
            ),
            metadata={
                "status": status,
                "initial_verdict": verdict,
                "provider_content_refusal": provider_content_refusal,
                "provider_content_refusal_code": state.store.get(
                    "provider_content_refusal_code"
                ),
                "rationale_available": rationale_available,
                "reasoning_required": require_reasoning,
                "reasoning_available": reasoning_available,
                "reasoning_content_available": reasoning_content_available,
                "reasoning_signature_available": reasoning_signature_available,
            },
        )

    return score
