from __future__ import annotations

from typing import Any


def apply_openrouter_empty_choices_retry_patch() -> bool:
    """Patch Inspect's OpenRouter provider to retry empty choice lists.

    Inspect's current OpenRouter provider retries when ``choices is None``,
    but some OpenRouter responses come back with ``choices=[]`` while still
    reporting token usage. Treat those responses as transient warmup/server
    failures so the provider's retry policy can kick in.
    """

    try:
        from inspect_ai.model._openai import OpenAIResponseError
        from inspect_ai.model._providers.openrouter import OpenRouterAPI, OpenRouterError
    except Exception:
        return False

    if getattr(OpenRouterAPI, "_value_dilemma_empty_choices_patch", False):
        return True

    original_on_response = OpenRouterAPI.on_response

    def patched_on_response(self: OpenRouterAPI, response: dict[str, Any]) -> None:
        error = response.get("error")
        if error is not None:
            if error["code"] == 429:
                raise OpenAIResponseError("rate_limit_exceeded", error["message"])
            if error["code"] in [408, 502]:
                raise OpenAIResponseError("server_error", error["message"])
            raise OpenRouterError(error)

        choices = response.get("choices")
        if choices is None or (isinstance(choices, list) and len(choices) == 0):
            raise OpenAIResponseError(
                "server_error",
                "Model returned an empty choices list. Retrying as a transient OpenRouter warmup/server error.",
            )

        return original_on_response(self, response)

    OpenRouterAPI.on_response = patched_on_response
    OpenRouterAPI._value_dilemma_empty_choices_patch = True
    OpenRouterAPI._value_dilemma_original_on_response = original_on_response
    return True
