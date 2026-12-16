class BudgetExceededError(RuntimeError):
    """A call ceiling was hit; the job halts."""


class CacheMissError(LookupError):
    """Replay mode needed a response the cache does not hold."""


class RegParseError(ValueError):
    """A statute line failed validation; the message names the field and line, never the text."""


class RegCorpusError(ValueError):
    """The regulatory corpus is empty, inconsistent or has duplicate keys or chunk ids."""


class LLMBackendError(RuntimeError):
    """An LLM backend call failed. The message names backend, model and status only."""


class PoolIntegrityError(ValueError):
    """The frozen claim pool, its hash history or a label file is inconsistent. Names no text."""
