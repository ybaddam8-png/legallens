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


class EvidenceTooLongError(ValueError):
    """A premise/hypothesis pair exceeds the NLI model's input limit; it is never truncated."""


class NLILabelError(ValueError):
    """The NLI model's id2label lacks entailment, neutral or contradiction."""


class VerifierConfigError(ValueError):
    """Verifier thresholds are missing, invalid, or do not match the pinned model."""


class GoldRetrievalError(ValueError):
    """The retrieval gold file is missing, invalid, or was written for another corpus."""


class RegenLabelError(ValueError):
    """A displayed claim has no human label, or two label files disagree. Names no text."""
