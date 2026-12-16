def claim_key(clause_sha256: str, claim_text: str) -> tuple[str, str]:
    """Identity of a claim for label reuse: its clause and its whitespace-normalized text."""
    return clause_sha256, " ".join(claim_text.split())
