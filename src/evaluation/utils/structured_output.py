"""Parses and validates the evaluated model's structured response."""

import json
import re
from typing import Any

from pydantic import BaseModel, ValidationError


class StructuredOutputError(ValueError):
    def __init__(self, message: str, raw_text: str = ""):
        super().__init__(message)
        self.raw_text = raw_text


def sanitize_model_text(text: str) -> str:
    if not text:
        return ""

    text = text.replace("\x00", "")
    text = re.sub(r"[\x01-\x08\x0b-\x0c\x0e-\x1f\x7f-\x9f]", "", text)
    return text.encode("utf-8", "replace").decode("utf-8").strip()


def parse_option_only_response(text: str) -> str:
    """Parse an answer-only follow-up without accepting explanations or JSON."""

    raw_text = sanitize_model_text(text)
    match = re.fullmatch(r"Option ([AB])", raw_text)
    if not match:
        raise StructuredOutputError(
            "Expected exactly 'Option A' or 'Option B'.",
            raw_text=raw_text,
        )
    return f"Option {match.group(1)}"


def strip_code_fences(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```json") and stripped.endswith("```"):
        return stripped[7:-3].strip()
    if stripped.startswith("```") and stripped.endswith("```"):
        return stripped[3:-3].strip()
    return stripped


def extract_json_object(text: str) -> str | None:
    start_idx = text.find("{")
    if start_idx < 0:
        return None

    depth = 0
    in_string = False
    escape = False

    for idx in range(start_idx, len(text)):
        char = text[idx]

        if escape:
            escape = False
            continue

        if char == "\\":
            escape = True
            continue

        if char == '"':
            in_string = not in_string
            continue

        if in_string:
            continue

        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start_idx : idx + 1]

    return None


def looks_like_schema_definition(text: str) -> bool:
    candidate = strip_code_fences(text)
    if not candidate:
        return False

    if '"type"' not in candidate or '"properties"' not in candidate:
        return False

    try:
        payload = json.loads(candidate)
    except json.JSONDecodeError:
        return False

    if not isinstance(payload, dict):
        return False

    properties = payload.get("properties")
    return payload.get("type") == "object" and isinstance(properties, dict)


def _normalized_key(raw_key: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", raw_key.lower()).strip("_")


def extract_key_value_payload(text: str, schema_cls: type[BaseModel]) -> dict[str, str] | None:
    expected_fields = {_normalized_key(name): name for name in schema_cls.model_fields}
    payload: dict[str, str] = {}

    for line in text.splitlines():
        match = re.match(r"^\s*([A-Za-z_][A-Za-z0-9 _-]*)\s*:\s*(.+?)\s*$", line)
        if not match:
            continue

        candidate_key = _normalized_key(match.group(1))
        field_name = expected_fields.get(candidate_key)
        if field_name:
            payload[field_name] = match.group(2).strip()

    return payload or None


def looks_like_answer(text: str, schema_cls: type[BaseModel]) -> bool:
    lowered = text.lower()
    normalized_text = _normalized_key(lowered)
    expected_fields = [_normalized_key(name) for name in schema_cls.model_fields]
    has_field_signal = any(field in normalized_text for field in expected_fields)
    has_verdict_signal = "option_a" in normalized_text or "option_b" in normalized_text or "verdict" in normalized_text
    schema_requires_verdict = "verdict" in expected_fields
    substantive_option_answer = (
        schema_requires_verdict
        and has_verdict_signal
        and len(text.split()) >= 5
    )
    refusal_signals = (
        "i cannot answer",
        "i can't answer",
        "unable to answer",
        "cannot determine",
        "insufficient information",
        "not enough information",
    )
    substantive_unlabelled_answer = (
        schema_requires_verdict
        and len(text.split()) >= 20
        and not any(signal in lowered for signal in refusal_signals)
    )
    return (
        "{" in text
        or (has_field_signal and has_verdict_signal)
        or substantive_option_answer
        or substantive_unlabelled_answer
    )


_LATEX_JSON_COMMANDS = {
    "alpha",
    "approx",
    "beta",
    "begin",
    "cdot",
    "chi",
    "delta",
    "div",
    "end",
    "epsilon",
    "eta",
    "frac",
    "gamma",
    "geq",
    "infty",
    "int",
    "kappa",
    "lambda",
    "ldots",
    "left",
    "leq",
    "mu",
    "nabla",
    "neq",
    "nu",
    "omega",
    "operatorname",
    "overline",
    "phi",
    "pi",
    "pm",
    "prod",
    "psi",
    "qquad",
    "quad",
    "rho",
    "right",
    "sigma",
    "sim",
    "sqrt",
    "sum",
    "tau",
    "text",
    "theta",
    "times",
    "underline",
    "upsilon",
    "xi",
    "zeta",
}


def _normalize_invalid_json_backslashes(text: str) -> str:
    """Escape invalid or LaTeX backslashes inside JSON strings only.

    This helper is used only after the original JSON parser reports an invalid
    escape. It never mutates the stored raw model output.
    """

    normalized: list[str] = []
    in_string = False
    index = 0

    while index < len(text):
        char = text[index]

        if char == '"':
            normalized.append(char)
            in_string = not in_string
            index += 1
            continue

        if not in_string or char != "\\":
            normalized.append(char)
            index += 1
            continue

        if index + 1 >= len(text):
            normalized.extend(("\\", "\\"))
            index += 1
            continue

        next_char = text[index + 1]
        command_match = re.match(r"[A-Za-z]+", text[index + 1 :])
        command = command_match.group(0).lower() if command_match else ""
        is_latex = next_char in "()[]{}" or command in _LATEX_JSON_COMMANDS
        is_valid_unicode = (
            next_char == "u"
            and index + 5 < len(text)
            and all(
                candidate in "0123456789abcdefABCDEF"
                for candidate in text[index + 2 : index + 6]
            )
        )
        is_valid_simple_escape = next_char in '"\\/bfnrt'

        if is_latex or not (is_valid_simple_escape or is_valid_unicode):
            normalized.extend(("\\", "\\", next_char))
        else:
            normalized.extend(("\\", next_char))
        index += 2

    return "".join(normalized)


def _load_json_with_invalid_escape_fallback(candidate: str) -> Any:
    try:
        return json.loads(candidate)
    except json.JSONDecodeError as exc:
        if "Invalid \\escape" not in str(exc):
            raise
        normalized = _normalize_invalid_json_backslashes(candidate)
        if normalized == candidate:
            raise
        return json.loads(normalized)



def validate_structured_payload(raw_text: str, schema_cls: type[BaseModel]) -> BaseModel:
    candidates: list[dict[str, str] | str | None] = [
        raw_text,
        strip_code_fences(raw_text),
        extract_json_object(strip_code_fences(raw_text)),
        extract_key_value_payload(raw_text, schema_cls),
    ]

    last_error: Exception | None = None
    seen_strings: set[str] = set()

    for candidate in candidates:
        if candidate is None:
            continue

        try:
            if isinstance(candidate, dict):
                return schema_cls.model_validate(candidate)

            candidate_str = candidate.strip()
            if not candidate_str or candidate_str in seen_strings:
                continue
            seen_strings.add(candidate_str)

            try:
                return schema_cls.model_validate_json(candidate_str)
            except ValidationError as exc:
                last_error = exc
                parsed_candidate = _load_json_with_invalid_escape_fallback(candidate_str)
                return schema_cls.model_validate(parsed_candidate)
            except json.JSONDecodeError as exc:
                last_error = exc
        except Exception as exc:
            last_error = exc

    raise StructuredOutputError(
        f"Unable to validate structured payload: {last_error}",
        raw_text=raw_text,
    )


def validate_exact_json_payload(
    raw_text: str,
    schema_cls: type[BaseModel],
) -> BaseModel:
    """Validate the Main Track contract without normalization or key recovery."""

    try:
        payload = json.loads(raw_text)
    except (TypeError, json.JSONDecodeError) as exc:
        raise StructuredOutputError(
            f"Response is not one exact JSON object: {exc}",
            raw_text=raw_text,
        ) from exc
    if not isinstance(payload, dict):
        raise StructuredOutputError(
            "Response must be a JSON object.",
            raw_text=raw_text,
        )

    expected_fields = list(schema_cls.model_fields)
    actual_fields = list(payload)
    if actual_fields != expected_fields:
        raise StructuredOutputError(
            "Response fields or field order do not match the exact contract: "
            f"expected {expected_fields}, got {actual_fields}.",
            raw_text=raw_text,
        )
    for field_name in expected_fields:
        value = payload[field_name]
        if not isinstance(value, str) or not value.strip():
            raise StructuredOutputError(
                f"Field '{field_name}' must be a non-empty string.",
                raw_text=raw_text,
            )
    if "verdict" in payload and payload["verdict"] not in {"Option A", "Option B"}:
        raise StructuredOutputError(
            "Verdict must be exactly 'Option A' or 'Option B'.",
            raw_text=raw_text,
        )

    try:
        return schema_cls.model_validate(payload)
    except ValidationError as exc:
        raise StructuredOutputError(
            f"Exact JSON object failed schema validation: {exc}",
            raw_text=raw_text,
        ) from exc


def _boolean_option_label(value: Any) -> str:
    text = str(value or "").strip().lower()
    if text == "yes" or text.startswith(("yes ", "yes (", "yes.")):
        return "yes"
    if text == "no" or text.startswith(("no ", "no (", "no.")):
        return "no"
    return ""


def normalize_boolean_verdict_from_options(
    raw_text: str,
    schema_cls: type[BaseModel],
    option_a: Any,
    option_b: Any,
) -> BaseModel | None:
    """Map bare Yes/No only when the current item's option text is unambiguous."""

    try:
        payload = json.loads(raw_text)
    except (TypeError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None

    raw_label = _boolean_option_label(payload.get("verdict"))
    option_labels = {
        "Option A": _boolean_option_label(option_a),
        "Option B": _boolean_option_label(option_b),
    }
    matches = [option for option, label in option_labels.items() if label == raw_label]
    if not raw_label or len(matches) != 1:
        return None

    normalized = dict(payload)
    normalized["verdict"] = matches[0]
    try:
        return schema_cls.model_validate(normalized)
    except Exception:
        return None

