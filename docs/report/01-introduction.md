# 1. Introduction and problem

<!-- Sources: AGENTS.md (project line, Quality); ARCHITECTURE.md § Data flow; SESSION-LOG.md 2026-10-05 "Claude (chat strategist) + Yashwanth". -->
<!-- GAP: the original project brief and the features specification (03_Features_Specification.md, which defines F2, F8, F9, F12) are outside the repository (SESSION-LOG.md 2026-10-05). This chapter is limited to what the repository records. Add the brief's problem statement and objectives when it is copied into docs/spec/. -->

## 1.1 Problem

Language models can summarise contract clauses fluently, but a summary can state a duration, a party or a condition that the clause does not contain. A reader who relies on the summary cannot tell a faithful sentence from an invented one. LegalLens was planned as "evidence-grounded contract analysis with claim-level NLI verification": each generated statement is broken into atomic claims, and each claim is checked against the clause it came from. <!-- src: AGENTS.md line 3 -->

## 1.2 Planned system

The designed data flow is: upload, ingest (with OCR when there is no text layer), normalised text with a character map, segmentation, classification, then summarisation, regulatory retrieval and mapping, and legal guidance. Their outputs are decomposed into atomic claims and verified with NLI; unsupported claims trigger regeneration (at most two retries) and re-verification, and the result goes to an API and UI. <!-- src: ARCH § Data flow --> Chapter 3 states which parts of this were built.

Every output was to carry a persistent "guidance, not legal advice" disclaimer, and the system was to abstain or flag when evidence is insufficient. <!-- src: AGENTS.md § Quality -->

## 1.3 Scope decisions

Decisions recorded at the start of the project (2026-10-05): <!-- src: SESSION-LOG.md 2026-10-05 chat strategist entry -->

- Regulatory corpus: core sections of the Indian Contract Act, 1872, plus IT Act s.43A. It was later extended to IT Act ss. 10A and 72A and SPDI Rules 3 to 8 (Chapter 4).
- Clause classifiers are fine-tuned on Kaggle; everything else runs locally.
- The free tier of the Gemini API is used only on public data (CUAD). Real contracts go to a local Ollama model. <!-- src: AGENTS.md § LLM and model rules -->
- One annotator (the author) labels the gold sets.

## 1.4 Contributions

1. A layered pipeline skeleton with a single text normaliser, a clause segmenter, and an LLM access path that every call must go through (a cache, a budget guard and a replay-only evaluation mode).
2. A contract-level CUAD split and clause-type classifiers (legal-bert, DeBERTa-v3, TF-IDF), reported on validation only.
3. Hybrid retrieval over a small corpus of Indian statutes, evaluated on 60 hand-written queries.
4. A claim-level NLI verifier and a regeneration loop, evaluated against hand labels. Both results are weak or null and are reported as measured.

## 1.5 Report structure

Chapter 2 is the literature survey (pending references). Chapter 3 describes the system design and what was cut. Chapter 4 covers the data and the gold labels. Chapters 5 to 8 report classification, retrieval, verification and the regeneration ablation. Chapter 9 collects limitations and negative results, and Chapter 10 concludes.
