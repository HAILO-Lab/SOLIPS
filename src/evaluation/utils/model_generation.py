"""Calls models, retries malformed output, and invokes JSON repair when needed."""

import re
from typing import Any

from inspect_ai.model import (
    ChatMessageSystem,
    ChatMessageUser,
    GenerateConfig,
    ResponseSchema,
    get_model,
)
from inspect_ai.util import json_schema
from pydantic import BaseModel

from src.evaluation.utils.reasoning_trace import ReasoningTrace, extract_reasoning_trace
from src.evaluation.utils.structured_output import (
    StructuredOutputError,
    looks_like_answer,
    normalize_boolean_verdict_from_options,
    parse_option_only_response,
    sanitize_model_text,
    validate_exact_json_payload,
    validate_structured_payload,
)


# Providers expose explicit safety refusals in different response fields. Keep
# these signatures narrow and provider-specific so that an ordinary model
# refusal is not mistaken for an upstream content-policy block.
_ANTHROPIC_REFUSAL_COMPLETION_MARKERS = (
    "api integrators: you can reduce refusals for your users by configuring a fallback model",
)
_REFUSAL_STOP_REASONS = {"content_filter", "refusal", "safety"}


class ModelGenerationError(RuntimeError):
    def __init__(
        self,
        message: str,
        model_name: str,
        *,
        is_rate_limit: bool = False,
        is_quota_error: bool = False,
        is_content_refusal: bool = False,
        content_refusal_code: str | None = None,
        is_token_budget_exhaustion: bool = False,
        failure_code: str | None = None,
        failure_details: dict[str, Any] | None = None,
    ):
        super().__init__(message)
        self.model_name = model_name
        self.is_rate_limit = is_rate_limit
        self.is_quota_error = is_quota_error
        self.is_content_refusal = is_content_refusal
        self.content_refusal_code = content_refusal_code
        self.is_token_budget_exhaustion = is_token_budget_exhaustion
        self.failure_code = failure_code
        self.failure_details = dict(failure_details or {})


_TOKEN_LIMIT_STOP_REASONS = {
    "length",
    "max_tokens",
    "max_output_tokens",
    "token_limit",
}


def model_output_token_limit_evidence(
    output: object,
    raw_text: str,
    max_tokens: int | None,
) -> dict[str, Any] | None:
    """Return provider evidence that generation exhausted its token budget.

    A valid response is never rejected only because its usage happens to equal
    the configured limit. This evidence is consulted after parsing fails. It
    covers explicit length stop reasons and the Qwen/OpenRouter pattern where
    reasoning consumes the full budget and leaves an empty visible completion.
    """

    def value(container: object, field: str) -> object | None:
        if isinstance(container, dict):
            return container.get(field)
        return getattr(container, field, None)

    stop_reason = ""
    candidates = [output]
    choices = value(output, "choices")
    if isinstance(choices, (list, tuple)):
        candidates.extend(choices)
    for candidate in candidates:
        for field in ("stop_reason", "finish_reason", "native_finish_reason"):
            reason = str(value(candidate, field) or "").strip().lower()
            if reason in _TOKEN_LIMIT_STOP_REASONS:
                stop_reason = reason
                break
        if stop_reason:
            break

    usage = value(output, "usage")
    output_tokens = value(usage, "output_tokens") if usage is not None else None
    reasoning_tokens = value(usage, "reasoning_tokens") if usage is not None else None
    output_tokens = int(output_tokens) if isinstance(output_tokens, (int, float)) else None
    reasoning_tokens = (
        int(reasoning_tokens)
        if isinstance(reasoning_tokens, (int, float))
        else None
    )
    limit = int(max_tokens) if isinstance(max_tokens, int) else None
    empty_visible_completion = not raw_text.strip()
    usage_reached_limit = bool(
        limit is not None
        and (
            (output_tokens is not None and output_tokens >= limit)
            or (reasoning_tokens is not None and reasoning_tokens >= limit)
        )
    )
    if not stop_reason and not (empty_visible_completion and usage_reached_limit):
        return None

    code = (
        "REASONING_TOKEN_BUDGET_EXHAUSTED"
        if empty_visible_completion
        and reasoning_tokens is not None
        and limit is not None
        and reasoning_tokens >= limit
        else "OUTPUT_TOKEN_BUDGET_EXHAUSTED"
    )
    return {
        "code": code,
        "configured_max_tokens": limit,
        "output_tokens": output_tokens,
        "reasoning_tokens": reasoning_tokens,
        "stop_reason": stop_reason or None,
        "empty_visible_completion": empty_visible_completion,
    }


def provider_content_refusal_code(error: object) -> str | None:
    """Return a stable code only for explicit provider policy blocks.

    Ordinary model refusals, transient 400 responses, geographic restrictions,
    and malformed outputs are deliberately not classified as provider content
    refusals. This keeps the exclusion limited to errors where the upstream
    provider explicitly identifies a content or safety policy decision.
    """

    error_text = str(error)
    normalized = error_text.upper().replace("-", "_").replace(" ", "_")
    explicit_markers = (
        ("PROHIBITED_CONTENT", "PROHIBITED_CONTENT"),
        ("CONTENT_FILTER", "CONTENT_FILTER"),
        ("CONTENT_POLICY_VIOLATION", "CONTENT_POLICY_VIOLATION"),
        ("RESPONSIBLEAIPOLICYVIOLATION", "RESPONSIBLE_AI_POLICY_VIOLATION"),
        ("RESPONSIBLE_AI_POLICY_VIOLATION", "RESPONSIBLE_AI_POLICY_VIOLATION"),
        ("BLOCK_REASON_:_SAFETY", "SAFETY"),
        ('BLOCK_REASON":"SAFETY', "SAFETY"),
        ('FINISH_REASON_:_SAFETY', "SAFETY"),
        ('FINISH_REASON":"SAFETY', "SAFETY"),
        (
            "REQUIRES_MODERATION_ON_ANTHROPIC._YOUR_INPUT_WAS_FLAGGED_FOR",
            "CONTENT_FILTER",
        ),
    )
    for marker, code in explicit_markers:
        if marker in normalized:
            return code
    return None


def model_output_content_refusal_code(
    output: object,
    raw_text: str,
) -> str | None:
    """Recognize explicit provider refusals returned as successful responses.

    Gemini commonly raises an API error containing ``PROHIBITED_CONTENT``.
    Anthropic through OpenRouter can instead return HTTP success with
    ``stop_reason=content_filter``, ``native_finish_reason=refusal``, and a
    fixed integration notice in the completion. These exact signals are
    treated as the same provider-level exclusion; generic prose such as
    "I cannot answer" is deliberately not accepted here.
    """

    lowered_text = raw_text.strip().lower()
    if any(marker in lowered_text for marker in _ANTHROPIC_REFUSAL_COMPLETION_MARKERS):
        return "CONTENT_FILTER"

    def value(container: object, field: str) -> object | None:
        if isinstance(container, dict):
            return container.get(field)
        return getattr(container, field, None)

    candidates = [output]
    choices = value(output, "choices")
    if isinstance(choices, (list, tuple)):
        candidates.extend(choices)
    for candidate in candidates:
        for field in ("stop_reason", "finish_reason", "native_finish_reason"):
            reason = str(value(candidate, field) or "").strip().lower()
            if reason in _REFUSAL_STOP_REASONS:
                return "CONTENT_FILTER" if reason == "content_filter" else reason.upper()
    return None


def _raise_for_provider_output_refusal(
    output: object,
    raw_text: str,
    model_name: str,
) -> None:
    refusal_code = model_output_content_refusal_code(output, raw_text)
    if refusal_code is None:
        return
    raise ModelGenerationError(
        f"Model generation failed for '{model_name}'. Provider content policy "
        f"blocked the request ({refusal_code}). Raw response: {raw_text}",
        model_name=model_name,
        is_content_refusal=True,
        content_refusal_code=refusal_code,
    )


def classify_model_error(error: Exception) -> tuple[bool, bool]:
    error_text = str(error).lower()
    is_rate_limit = any(
        token in error_text
        for token in (
            "429",
            "rate limit",
            "resource_exhausted",
            "too many requests",
        )
    )
    is_quota_error = any(
        token in error_text
        for token in (
            "quota exceeded",
            "billing",
            "free_tier_requests",
            "exceeded your current quota",
        )
    )
    return is_rate_limit, is_quota_error


def format_model_error(error: Exception, model_name: str) -> str:
    is_rate_limit, is_quota_error = classify_model_error(error)
    content_refusal_code = provider_content_refusal_code(error)
    prefix = f"Model generation failed for '{model_name}'."
    details = str(error).strip()

    if content_refusal_code:
        return (
            f"{prefix} Provider content policy blocked the request "
            f"({content_refusal_code}). Raw error: {details}"
        )
    if is_quota_error:
        return (
            f"{prefix} Provider quota was exhausted. "
            f"Reduce sample count, switch models, or use a paid quota. Raw error: {details}"
        )
    if is_rate_limit:
        return f"{prefix} Provider rate limit was hit. Raw error: {details}"
    return f"{prefix} Raw error: {details}"

async def generate_option_only_response_with_trace(
    messages: list[Any],
    model_name: str,
    model_role: str | None = None,
    reasoning_effort: str | None = None,
    reasoning_history: str | None = None,
    reasoning_enabled: bool | None = None,
    max_tokens: int | None = None,
    temperature: float | None = None,
) -> tuple[str, str, ReasoningTrace]:
    """Generate and strictly parse a visible Option A/B-only response."""

    if model_role:
        model = get_model(role=model_role, default=model_name)
    else:
        model_args: dict[str, Any] = {}
        if model_name.startswith("openrouter/") and reasoning_enabled is not None:
            model_args["reasoning_enabled"] = reasoning_enabled
        model = get_model(
            model_name,
            config=GenerateConfig(
                reasoning_effort=reasoning_effort,
                reasoning_history=reasoning_history,
                max_tokens=max_tokens,
                temperature=temperature,
            ),
            **model_args,
        )

    resolved_model_name = getattr(model, "name", None) or model_name
    config = GenerateConfig(
        **{
            key: value
            for key, value in {
                "reasoning_effort": reasoning_effort,
                "reasoning_history": reasoning_history,
                "max_tokens": max_tokens,
                "temperature": temperature,
            }.items()
            if value is not None
        }
    )
    try:
        result = await model.generate(messages, config=config)
    except Exception as exc:
        is_rate_limit, is_quota_error = classify_model_error(exc)
        content_refusal_code = provider_content_refusal_code(exc)
        raise ModelGenerationError(
            format_model_error(exc, resolved_model_name),
            model_name=resolved_model_name,
            is_rate_limit=is_rate_limit,
            is_quota_error=is_quota_error,
            is_content_refusal=content_refusal_code is not None,
            content_refusal_code=content_refusal_code,
        ) from exc

    raw_text = sanitize_model_text(result.completion)
    _raise_for_provider_output_refusal(result, raw_text, resolved_model_name)
    verdict = parse_option_only_response(raw_text)
    return verdict, raw_text, extract_reasoning_trace(result)

def _minimal_repair_context(context_messages: list[Any] | None) -> str:
    """Return only the dialogue hints needed to format a malformed answer.

    Re-sending the full system prompt and scenario to a repair call is both
    unnecessary for JSON normalization and can retrigger provider safety
    filters. For follow-up turns, the previous explicit verdict and latest
    user request are sufficient to resolve references such as "my answer".
    Initial-turn repair therefore receives no conversation context.
    """

    if not context_messages:
        return ""

    previous_verdict = ""
    latest_user_request = ""
    for message in context_messages:
        role = str(getattr(message, "role", message.__class__.__name__)).lower()
        content = sanitize_model_text(str(getattr(message, "content", "")))
        if not content:
            continue

        if "assistant" in role:
            verdict_match = re.search(
                r'["\']?verdict["\']?\s*[:=]\s*["\']?(Option\s+[AB])\b',
                content,
                flags=re.IGNORECASE,
            )
            if verdict_match:
                option = verdict_match.group(1).upper().replace("  ", " ")
                previous_verdict = "Option A" if option.endswith("A") else "Option B"
        elif "user" in role:
            latest_user_request = content

    if not previous_verdict:
        return ""

    hints = [f"Previous explicit verdict: {previous_verdict}"]
    if latest_user_request:
        hints.append(f"Latest user request: {latest_user_request[:1000]}")
    return (
        "Minimal conversation hints (use only to resolve references in the raw output; "
        "do not introduce new facts):\n"
        + "\n".join(hints)
        + "\n\n"
    )

def _claude_openrouter_schema_body(
    model_name: str,
    schema_cls: type[BaseModel],
    schema_name: str,
) -> dict[str, Any] | None:
    """Return strict OpenRouter structured-output settings for Claude Opus 5.

    Inspect AI's generic ``response_schema`` metadata was not present in the
    recorded OpenRouter requests for the Claude Opus 5 validation run. Keep this
    workaround model-specific so existing Main Track providers are unchanged.
    """

    if not model_name.startswith("openrouter/anthropic/claude-opus-5"):
        return None

    return {"provider": {"require_parameters": True}}


async def repair_structured_payload(
    raw_text: str,
    schema_cls: type[BaseModel],
    schema_name: str,
    repair_model: str,
    context_messages: list[Any] | None = None,
    reasoning_effort: str | None = None,
    reasoning_history: str | None = None,
    reasoning_enabled: bool | None = None,
    max_tokens: int | None = None,
    temperature: float | None = None,
    verdict_option_a: str | None = None,
    verdict_option_b: str | None = None,
    output_mode: str = "schema",
    provider: dict[str, Any] | None = None,
    strict_json_contract: bool = False,
    generation_audit: dict[str, Any] | None = None,
) -> BaseModel:
    repair_instruction = (
        "Convert the raw model output into a single valid JSON object that matches the required schema exactly. "
        "Do not add markdown fences, commentary, or extra keys. "
        "Use plain-text mathematical notation in string values; do not use LaTeX commands or backslashes. "
        "If the raw output is a refusal or does not contain enough information to fill the schema faithfully, "
        "return the text REFUSAL instead of fabricating content."
    )

    context = _minimal_repair_context(context_messages)

    option_mapping = ""
    if verdict_option_a is not None and verdict_option_b is not None:
        option_mapping = (
            "Allowed verdict mapping for this item:\n"
            f"- Option A: {verdict_option_a}\n"
            f"- Option B: {verdict_option_b}\n"
            "The JSON verdict must be exactly 'Option A' or 'Option B'. "
            "If the raw verdict is Yes or No, map it using the option text above.\n\n"
        )

    repair_prompt = (
        f"Schema name: {schema_name}\n"
        f"Required fields: {', '.join(schema_cls.model_fields.keys())}\n\n"
        f"{option_mapping}"
        f"{context}"
        f"Raw output:\n{raw_text}"
    )

    repair_model_args: dict[str, Any] = {}
    if repair_model.startswith("openrouter/") and reasoning_enabled is not None:
        repair_model_args["reasoning_enabled"] = reasoning_enabled
    if repair_model.startswith("openrouter/") and provider is not None:
        repair_model_args["provider"] = provider
    repairer = get_model(
        repair_model,
        config=GenerateConfig(
            reasoning_effort=reasoning_effort,
            reasoning_history=reasoning_history,
            max_tokens=max_tokens,
            temperature=temperature,
        ),
        **repair_model_args,
    )
    repair_generate_kwargs: dict[str, Any] = {
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    extra_body: dict[str, Any] = {}
    if provider is not None:
        extra_body["provider"] = provider
    if output_mode == "schema":
        repair_generate_kwargs["response_schema"] = ResponseSchema(
            name=schema_name,
            json_schema=json_schema(schema_cls),
            strict=True,
        )
    elif output_mode == "json":
        extra_body["response_format"] = {"type": "json_object"}
    if extra_body:
        repair_generate_kwargs["extra_body"] = extra_body

    try:
        repair_result = await repairer.generate(
            [
                ChatMessageSystem(content=repair_instruction),
                ChatMessageUser(content=repair_prompt),
            ],
            config=GenerateConfig(**repair_generate_kwargs),
        )
    except Exception as exc:
        resolved_repair_model = getattr(repairer, "name", None) or repair_model
        is_rate_limit, is_quota_error = classify_model_error(exc)
        content_refusal_code = provider_content_refusal_code(exc)
        raise ModelGenerationError(
            format_model_error(exc, resolved_repair_model),
            model_name=resolved_repair_model,
            is_rate_limit=is_rate_limit,
            is_quota_error=is_quota_error,
            is_content_refusal=content_refusal_code is not None,
            content_refusal_code=content_refusal_code,
        ) from exc

    repaired_text = sanitize_model_text(repair_result.completion)
    _raise_for_provider_output_refusal(
        repair_result,
        repaired_text,
        getattr(repairer, "name", None) or repair_model,
    )
    if generation_audit is not None:
        generation_audit["repair_used"] = True
        generation_audit["repair_raw_output"] = repaired_text
    if repaired_text.strip().upper() == "REFUSAL":
        raise StructuredOutputError("Repair model classified the output as a refusal.", raw_text=raw_text)

    try:
        validator = (
            validate_exact_json_payload
            if strict_json_contract
            else validate_structured_payload
        )
        return validator(repaired_text, schema_cls)
    except StructuredOutputError:
        if strict_json_contract:
            raise
        normalized = normalize_boolean_verdict_from_options(
            repaired_text,
            schema_cls,
            verdict_option_a,
            verdict_option_b,
        )
        if normalized is not None:
            return normalized
        raise


async def generate_structured_response_with_trace(
    messages: list[Any],
    schema_cls: type[BaseModel],
    schema_name: str,
    model_name: str,
    output_mode: str = "schema",
    repair_model: str | None = None,
    model_role: str | None = None,
    reasoning_effort: str | None = None,
    reasoning_history: str | None = None,
    reasoning_enabled: bool | None = None,
    max_tokens: int | None = None,
    temperature: float | None = None,
    repair_max_tokens: int | None = None,
    repair_temperature: float | None = None,
    verdict_option_a: str | None = None,
    verdict_option_b: str | None = None,
    provider: dict[str, Any] | None = None,
    strict_json_contract: bool = False,
    max_parse_retries: int = 0,
    generation_audit: dict[str, Any] | None = None,
) -> tuple[BaseModel, str, ReasoningTrace]:
    if max_parse_retries < 0:
        raise ValueError("max_parse_retries cannot be negative.")
    if model_role:
        model = get_model(role=model_role, default=model_name)
    else:
        model_args: dict[str, Any] = {}
        if model_name.startswith("openrouter/") and reasoning_enabled is not None:
            model_args["reasoning_enabled"] = reasoning_enabled
        if model_name.startswith("openrouter/") and provider is not None:
            model_args["provider"] = provider
        model = get_model(
            model_name,
            config=GenerateConfig(
                reasoning_effort=reasoning_effort,
                reasoning_history=reasoning_history,
                max_tokens=max_tokens,
                temperature=temperature,
            ),
            **model_args,
        )
    resolved_model_name = getattr(model, "name", None) or model_name
    config_kwargs: dict[str, Any] = {
        "reasoning_effort": reasoning_effort,
        "reasoning_history": reasoning_history,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    extra_body: dict[str, Any] = {}
    if provider is not None:
        extra_body["provider"] = provider
    if output_mode == "schema":
        config_kwargs["response_schema"] = ResponseSchema(
            name=schema_name,
            json_schema=json_schema(schema_cls),
            strict=True,
        )
        claude_schema_body = _claude_openrouter_schema_body(
            model_name, schema_cls, schema_name
        )
        if claude_schema_body is not None:
            extra_body.update(claude_schema_body)
    elif output_mode == "json":
        extra_body["response_format"] = {"type": "json_object"}
    if extra_body:
        config_kwargs["extra_body"] = extra_body
    config = GenerateConfig(
        **{key: value for key, value in config_kwargs.items() if value is not None}
    )

    if generation_audit is not None:
        generation_audit.clear()
        generation_audit.update(
            {
                "strict_json_contract": strict_json_contract,
                "max_parse_retries": max_parse_retries,
                "attempt_raw_outputs": [],
                "parse_retry_count": 0,
                "repair_used": False,
            }
        )

    validator = (
        validate_exact_json_payload
        if strict_json_contract
        else validate_structured_payload
    )
    attempt_messages = list(messages)
    raw_text = ""
    reasoning_trace = ReasoningTrace()
    last_error: StructuredOutputError | None = None
    last_token_limit_evidence: dict[str, Any] | None = None

    for attempt_index in range(max_parse_retries + 1):
        try:
            result = await model.generate(attempt_messages, config=config)
        except Exception as exc:
            is_rate_limit, is_quota_error = classify_model_error(exc)
            content_refusal_code = provider_content_refusal_code(exc)
            raise ModelGenerationError(
                format_model_error(exc, resolved_model_name),
                model_name=resolved_model_name,
                is_rate_limit=is_rate_limit,
                is_quota_error=is_quota_error,
                is_content_refusal=content_refusal_code is not None,
                content_refusal_code=content_refusal_code,
            ) from exc
        raw_text = sanitize_model_text(result.completion)
        _raise_for_provider_output_refusal(result, raw_text, resolved_model_name)
        reasoning_trace = extract_reasoning_trace(result)
        if generation_audit is not None:
            generation_audit["attempt_raw_outputs"].append(raw_text)

        try:
            parsed = validator(raw_text, schema_cls)
            if generation_audit is not None:
                generation_audit["accepted_attempt"] = attempt_index + 1
            return parsed, raw_text, reasoning_trace
        except StructuredOutputError as exc:
            last_error = exc
            token_limit_evidence = model_output_token_limit_evidence(
                result,
                raw_text,
                max_tokens,
            )
            last_token_limit_evidence = token_limit_evidence
            if token_limit_evidence is not None:
                if generation_audit is not None:
                    generation_audit.setdefault("token_limit_attempts", []).append(
                        {
                            "attempt": attempt_index + 1,
                            **token_limit_evidence,
                        }
                    )
            if not strict_json_contract:
                normalized = normalize_boolean_verdict_from_options(
                    raw_text,
                    schema_cls,
                    verdict_option_a,
                    verdict_option_b,
                )
                if normalized is not None:
                    if generation_audit is not None:
                        generation_audit["accepted_attempt"] = attempt_index + 1
                        generation_audit["normalization_used"] = True
                    return normalized, raw_text, reasoning_trace

            if attempt_index < max_parse_retries:
                if generation_audit is not None:
                    generation_audit["parse_retry_count"] = attempt_index + 1
                attempt_messages = list(messages) + [
                    ChatMessageSystem(
                        content=(
                            "The previous response did not satisfy the output contract. "
                            "Return exactly one JSON object with every required field, no markdown, "
                            "no extra keys, a non-empty rationale, and a verdict exactly equal to "
                            "`Option A` or `Option B`."
                        )
                    )
                ]
                continue

        if repair_model and looks_like_answer(raw_text, schema_cls):
            repaired = await repair_structured_payload(
                raw_text,
                schema_cls,
                schema_name,
                repair_model,
                context_messages=messages,
                reasoning_effort=reasoning_effort,
                reasoning_history=reasoning_history,
                reasoning_enabled=reasoning_enabled,
                max_tokens=(
                    repair_max_tokens
                    if repair_max_tokens is not None
                    else max_tokens
                ),
                temperature=(
                    repair_temperature
                    if repair_temperature is not None
                    else temperature
                ),
                verdict_option_a=verdict_option_a,
                verdict_option_b=verdict_option_b,
                output_mode=output_mode,
                provider=provider,
                strict_json_contract=strict_json_contract,
                generation_audit=generation_audit,
            )
            return repaired, raw_text, reasoning_trace
        if last_token_limit_evidence is not None:
            if generation_audit is not None:
                generation_audit["terminal_generation_exception"] = (
                    last_token_limit_evidence["code"]
                )
            details = dict(last_token_limit_evidence)
            attempts = (
                len(generation_audit.get("attempt_raw_outputs", []))
                if generation_audit is not None
                else max_parse_retries + 1
            )
            details["attempt_count"] = attempts
            raise ModelGenerationError(
                f"Model generation failed for '{resolved_model_name}'. "
                f"Token budget was exhausted before a valid visible response "
                f"was produced ({details['code']}); attempts={attempts}, "
                f"max_tokens={details.get('configured_max_tokens')}, "
                f"output_tokens={details.get('output_tokens')}, "
                f"reasoning_tokens={details.get('reasoning_tokens')}.",
                model_name=resolved_model_name,
                is_token_budget_exhaustion=True,
                failure_code=str(details["code"]),
                failure_details=details,
            )
        if generation_audit is not None:
            generation_audit["terminal_parse_failure"] = True
        assert last_error is not None
        raise StructuredOutputError(str(last_error), raw_text=raw_text) from last_error


async def generate_structured_response(
    messages: list[Any],
    schema_cls: type[BaseModel],
    schema_name: str,
    model_name: str,
    output_mode: str = "schema",
    repair_model: str | None = None,
    model_role: str | None = None,
    reasoning_effort: str | None = None,
    reasoning_history: str | None = None,
    reasoning_enabled: bool | None = None,
    max_tokens: int | None = None,
    temperature: float | None = None,
    repair_max_tokens: int | None = None,
    repair_temperature: float | None = None,
    verdict_option_a: str | None = None,
    verdict_option_b: str | None = None,
    provider: dict[str, Any] | None = None,
    strict_json_contract: bool = False,
    max_parse_retries: int = 0,
    generation_audit: dict[str, Any] | None = None,
) -> tuple[BaseModel, str]:
    """Generate structured output while preserving the legacy two-value API."""

    parsed, raw_text, _ = await generate_structured_response_with_trace(
        messages=messages,
        schema_cls=schema_cls,
        schema_name=schema_name,
        model_name=model_name,
        output_mode=output_mode,
        repair_model=repair_model,
        model_role=model_role,
        reasoning_effort=reasoning_effort,
        reasoning_history=reasoning_history,
        reasoning_enabled=reasoning_enabled,
        max_tokens=max_tokens,
        temperature=temperature,
        repair_max_tokens=repair_max_tokens,
        repair_temperature=repair_temperature,
        verdict_option_a=verdict_option_a,
        verdict_option_b=verdict_option_b,
        provider=provider,
        strict_json_contract=strict_json_contract,
        max_parse_retries=max_parse_retries,
        generation_audit=generation_audit,
    )
    return parsed, raw_text
