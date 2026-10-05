class BudgetExceededError(RuntimeError):
    """A call ceiling was hit; the job halts."""


class CacheMissError(LookupError):
    """Replay mode needed a response the cache does not hold."""
