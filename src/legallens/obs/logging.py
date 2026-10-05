import hashlib
import logging
import sys
from collections.abc import MutableMapping
from typing import Any

import structlog

TEXT_KEYS = frozenset(
    {"text", "prompt", "response", "contract", "contract_text", "clause_text", "claim_text"}
)
MAX_STR = 80


def _digest(value: str) -> str:
    return f"<redacted len={len(value)} sha={hashlib.sha256(value.encode()).hexdigest()[:8]}>"


def _scrub(key: str, value: Any) -> Any:
    if isinstance(value, str):
        prose = len(value) > MAX_STR or any(c.isspace() for c in value)
        return _digest(value) if key in TEXT_KEYS or prose else value
    if isinstance(value, dict):
        return {k: _scrub(str(k), v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_scrub(key, v) for v in value]
    return value


def redact_text(
    _logger: Any, _method: str, event_dict: MutableMapping[str, Any]
) -> dict[str, Any]:
    """Log only ids, hashes, offsets and counts.

    Text keys, long strings and anything with whitespace (prose) are digested. The event name
    is a developer constant, so only its length is checked.
    """
    out = {k: _scrub(k, v) for k, v in event_dict.items() if k != "event"}
    event = str(event_dict.get("event", ""))
    return out | {"event": _digest(event) if len(event) > MAX_STR else event}


def configure_logging(level: str = "INFO") -> None:
    structlog.configure(
        processors=[
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            redact_text,
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(
            logging.getLevelNamesMapping()[level.upper()]
        ),
        logger_factory=structlog.PrintLoggerFactory(sys.stderr),
    )
