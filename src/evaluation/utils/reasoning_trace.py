"""Extracts provider reasoning metadata without mixing it into visible answers."""

import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any

from src.evaluation.utils.structured_output import sanitize_model_text


@dataclass(frozen=True)
class ReasoningTrace:
    """Reasoning content and usage returned separately from the visible answer."""

    text: str = ""
    summary: str = ""
    reasoning_tokens: int | None = None
    redacted: bool = False
    opaque_details: list[dict[str, Any]] = field(default_factory=list)

    @property
    def available(self) -> bool:
        return bool(self.text.strip() or self.summary.strip())

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["available"] = self.available
        return payload


def _is_signature_only_reasoning(value: str) -> bool:
    """Identify provider thought signatures that expose no readable content."""

    try:
        payload = json.loads(value)
    except (TypeError, json.JSONDecodeError):
        return False
    entries = payload if isinstance(payload, list) else [payload]
    if not entries or not all(isinstance(entry, dict) for entry in entries):
        return False
    return all(
        bool(entry.get("signature"))
        and not any(
            str(entry.get(field) or "").strip()
            for field in ("text", "reasoning", "summary")
        )
        for entry in entries
    )


def _opaque_reasoning_details(value: str) -> list[dict[str, Any]]:
    """Return provider artifacts that contain signatures or encrypted data.

    The objects are copied without interpretation so a provider-returned thought
    signature or encrypted reasoning block remains available for audit. They are
    not treated as readable reasoning content.
    """

    try:
        payload = json.loads(value)
    except (TypeError, json.JSONDecodeError):
        return []
    entries = payload if isinstance(payload, list) else [payload]
    return [
        dict(entry)
        for entry in entries
        if isinstance(entry, dict)
        and (
            bool(entry.get("signature"))
            or bool(entry.get("data"))
            or str(entry.get("type") or "").lower()
            in {"reasoning.encrypted", "redacted_thinking"}
        )
    ]


def extract_reasoning_trace(result: Any) -> ReasoningTrace:
    """Normalize Inspect reasoning blocks without mixing them into the final answer."""

    reasoning_parts: list[str] = []
    summary_parts: list[str] = []
    opaque_details: list[dict[str, Any]] = []
    redacted = False

    try:
        content = result.message.content
    except (AttributeError, IndexError):
        content = None

    if isinstance(content, list):
        for part in content:
            if getattr(part, "type", None) != "reasoning":
                continue
            reasoning = getattr(part, "reasoning", None)
            summary = getattr(part, "summary", None)
            signature = getattr(part, "signature", None)
            internal = getattr(part, "internal", None)
            if reasoning:
                reasoning_text = sanitize_model_text(str(reasoning))
                opaque_details.extend(_opaque_reasoning_details(reasoning_text))
                if _is_signature_only_reasoning(reasoning_text):
                    redacted = True
                else:
                    reasoning_parts.append(reasoning_text)
            if summary:
                summary_parts.append(sanitize_model_text(str(summary)))
            if signature:
                signature_detail: dict[str, Any] = {
                    "type": "reasoning.signature",
                    "signature": str(signature),
                }
                if internal is not None:
                    signature_detail["internal"] = internal
                opaque_details.append(signature_detail)
            redacted = redacted or bool(getattr(part, "redacted", False))

    if opaque_details and not reasoning_parts and not summary_parts:
        redacted = True

    # Some OpenRouter providers still emit literal think tags rather than a
    # normalized ContentReasoning block.
    completion = str(getattr(result, "completion", "") or "")
    if not reasoning_parts:
        tagged = re.findall(r"<think>(.*?)</think>", completion, flags=re.DOTALL | re.IGNORECASE)
        reasoning_parts.extend(sanitize_model_text(value) for value in tagged if value.strip())

    usage = getattr(result, "usage", None)
    reasoning_tokens = getattr(usage, "reasoning_tokens", None) if usage else None
    return ReasoningTrace(
        text="\n\n".join(part for part in reasoning_parts if part),
        summary="\n\n".join(part for part in summary_parts if part),
        reasoning_tokens=reasoning_tokens,
        redacted=redacted,
        opaque_details=opaque_details,
    )

