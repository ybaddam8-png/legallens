import hashlib
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Split = Literal["dev", "eval"]
Verdict = Literal["supported", "unsupported", "skip"]


class _Row(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class ManifestEntry(_Row):
    """One ranked clause of data/gold/claims_pool_manifest.json. Hashes and offsets, no text."""

    split: Split
    rank: int = Field(ge=1)
    contract_id: str
    clause_id: str
    span: tuple[int, int]
    clause_sha256: str
    words: int
    category: str


class PoolRow(_Row):
    """One generated claim with its provenance. Text fields use repr=False."""

    claim_id: str
    split: Split
    rank: int
    contract_id: str
    clause_id: str
    clause_sha256: str
    clause_span_raw: tuple[int, int]
    clause_text: str = Field(repr=False)
    summary_text: str = Field(repr=False)
    summary_sentences: int
    claim_text: str = Field(repr=False)
    used_fallback: bool
    copy_check: Literal["pass", "fail"]
    copy_check_tokens: tuple[str, ...]
    summarizer_model: str
    decomposer_model: str
    summarize_prompt_sha256: str
    decompose_prompt_sha256: str
    summarize_cache_key: str
    decompose_cache_key: str
    ollama_seed: int
    ollama_num_ctx: int


class LabelRow(_Row):
    """One human answer in the shape of data/gold/schema/claims.schema.json (additive fields)."""

    id: str
    contract_id: str
    clause_text: str = Field(repr=False)
    clause_span_raw: tuple[int, int]
    claim_text: str = Field(repr=False)
    label: Verdict
    mutation: None = None
    annotator: str
    source: Literal["generated", "mutation"] = "generated"
    labeled_at: str
    pool_claim_id: str
    pool_sha256: str
    order_seed: int
    order_index: int


def claim_id(contract_id: str, clause_id: str, ordinal: int) -> str:
    """Stable id; clause ids such as c0003 repeat across contracts, so the contract is hashed in."""
    digest = hashlib.sha256(f"{contract_id}\x1f{clause_id}\x1f{ordinal}".encode()).hexdigest()
    return f"cl-{digest[:12]}"
