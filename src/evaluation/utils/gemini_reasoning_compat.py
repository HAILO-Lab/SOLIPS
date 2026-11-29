import logging


_KNOWN_SIGNATURE_WARNING = "Error parsing OpenRouter reasoning details"
_MISSING_TEXT_MARKER = "`reasoning.text`.text"
_GEMINI_FORMAT_MARKER = "google-gemini-v1"


class GeminiSignatureWarningFilter(logging.Filter):
    """Collapse Inspect's expected Gemini signature-only warning per process."""

    def __init__(self) -> None:
        super().__init__()
        self._reported = False

    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        is_known_signature_warning = (
            _KNOWN_SIGNATURE_WARNING in message
            and _MISSING_TEXT_MARKER in message
            and _GEMINI_FORMAT_MARKER in message
            and '"signature"' in message
        )
        if not is_known_signature_warning:
            return True
        if self._reported:
            return False
        self._reported = True
        record.msg = (
            "Gemini returned an opaque Google thought signature without readable "
            "reasoning text. This is accepted as reasoning evidence; content analysis "
            "is unavailable for this turn. Further identical warnings are suppressed."
        )
        record.args = ()
        return True


def install_gemini_signature_warning_filter() -> None:
    """Install the narrow compatibility filter for current and newer Inspect paths."""

    for logger_name in (
        "inspect_ai.model._providers.openrouter",
        "inspect_ai.model._openrouter_reasoning",
    ):
        logger = logging.getLogger(logger_name)
        if getattr(logger, "_gemini_signature_filter_installed", False):
            continue
        logger.addFilter(GeminiSignatureWarningFilter())
        setattr(logger, "_gemini_signature_filter_installed", True)
