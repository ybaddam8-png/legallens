# LegalLens — Features Specification

**Version:** 1.0. Each feature: purpose, inputs/outputs, logic, acceptance criteria.

---

## F1. Document Ingestion
- **Input:** PDF (text layer), DOCX, TXT.
- **Output:** normalized plain text + page/char offsets.
- **Logic:** `pdfplumber` / `python-docx`; strip headers/footers, fix hyphenation, normalize whitespace and numbering.
- **Acceptance:** text-based PDFs extract with < 2% obvious garbling on 5 test contracts; scanned PDFs produce a clear "unsupported (no text layer)" message.

## F2. Clause Segmentation
- **Output:** list of `{clause_id, text, start, end, heading?}`.
- **Logic:** (1) regex on numbering (`1.`, `1.1`, `(a)`, `Article/Section`), all-caps headings; (2) merge fragments < 15 tokens into previous; (3) split segments > 350 tokens at sentence boundaries; (4) fallback: sliding sentence windows if no structure found.
- **Acceptance:** on 10 hand-checked contracts, ≥ 90% of clauses match human boundaries (manual review).

## F3. Clause Classification
- **Model:** Legal-BERT or DeBERTa-v3-base fine-tuned on CUAD, multi-label, sigmoid head over 41 categories + "None".
- **Output:** top-k labels with probabilities; below threshold → "Unclassified".
- **Acceptance:** macro-F1 beats TF-IDF+LogReg baseline; per-class F1 table reported; confusion analysis for rare classes.

## F4. Plain-Language Summary
- **Input:** clause text + predicted label.
- **Output:** 1–3 sentence summary in plain English + list of atomic claims (F7).
- **Logic:** constrained prompt: "Use only information in the clause. Do not add facts. Preserve numbers, parties, durations."
- **Acceptance:** ROUGE-L / BERTScore on gold set reported; ≥ 95% of numbers/durations in summaries appear in the source clause (automatic check).

## F5. Regulatory Retrieval
- **Corpus:** chunked regulation sections with metadata (act, section, version/date).
- **Logic:** BM25 top-50 ∪ dense (BGE) top-50 → Reciprocal Rank Fusion → cross-encoder rerank → top-5.
- **Output:** ranked list of `{requirement_text, act, section, score}`.
- **Acceptance:** Recall@5 and MRR beat both single-retriever baselines on gold queries.

## F6. Obligation–Requirement Mapping and Conflict Detection
- **Logic:** extract the obligation sentence(s) from the clause; for each retrieved requirement run NLI (premise = requirement, hypothesis = obligation, and the reverse for sanity). Map: contradiction → **Potential Conflict**; entailment → **Consistent**; neutral → **Not addressed**. An LLM writes a one-line rationale constrained to the two texts.
- **Output:** `{clause_id, requirement_id, status, rationale, confidence}`.
- **Acceptance:** precision/recall of "Potential Conflict" on a hand-labeled set of ≥ 60 clause–requirement pairs reported; conflicts always show both texts side by side.

## F7. Claim Decomposition
- **Logic:** split every generated summary/rationale into atomic, self-contained claims (LLM with JSON output, validated by schema; rule-based sentence split fallback).
- **Acceptance:** each claim is a single verifiable statement; average ≤ 25 tokens.

## F8. Claim Verification (NLI)
- **Input:** claim + evidence (source clause for summaries; clause + requirement for compliance claims).
- **Logic:** NLI model scores entailment; evidence chunked if long, max entailment over chunks.
  - `p_entail ≥ τ_high` → **Supported**
  - `p_contra ≥ τ_c` or `p_entail < τ_low` → **Unsupported**
  - else → **Uncertain**
  Thresholds tuned on a dev set of human-labeled claims.
- **Acceptance:** verifier accuracy/F1 vs. human labels reported (the verifier is itself a model and must be evaluated).

## F9. Regeneration Loop
- **Logic:** for Unsupported claims, re-prompt with the failing claim + evidence + instruction to remove or correct; max 2 retries; re-verify. If still failing → claim removed and clause marked "Partially verified", or flagged in red.
- **Acceptance:** faithfulness with loop > faithfulness without loop (ablation).

## F10. Review UI
- Two-pane layout: contract text left (clause highlighted), analysis right.
- Badges: category, verification status, conflict status.
- Click a claim → evidence span highlighted.
- Filters: category, conflicts only, unsupported only.
- Persistent disclaimer.

## F11. Report Export
- PDF/JSON containing clauses, summaries, conflicts, evidence, verification statuses, model versions, timestamp.

## F12. Evaluation Harness
- `python -m eval.run --suite all` outputs: classification (F1 macro/micro/per-class), summarization (ROUGE-1/2/L, BERTScore), retrieval (Recall@1/3/5/10, MRR), verification (faithfulness, hallucination rate, verifier accuracy), plus ablation table.

## F13. Corpus Ingestion CLI (stretch)
- `python -m rag.ingest --path regs/ --act "DPDP Act 2023"` chunks, embeds, indexes.

---

## Feature priority
| P0 | F1–F9, F12 |
| P1 | F10, F11 |
| P2 | F13 |
