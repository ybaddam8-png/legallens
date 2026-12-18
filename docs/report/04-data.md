# 4. Data

<!-- Sources: SESSION-LOG.md 2026-10-05 entries (CUAD, split, clause prep, Kaggle export) and 2026-12-15 (regs corpus); ARCH § CUAD split, § Classifier data (CUAD), § Retrieval evaluation (F12) and result, § Regeneration ablation result (F9), § Known data limitations; data/regs/SOURCES.md; data/splits/verifier_split.json; configs/verifier_thresholds.json (dev block); docs/labeling_guidelines.md; git log. -->

## 4.1 CUAD and the contract-level split

- Source: CUAD from the Hugging Face dataset `theatticusproject/cuad-qa`, parquet revision `d9c4ee0250ae2eb97bdb5b50773ab14ea62d0631`. <!-- src: SESSION-LOG 2026-10-05 week-1 skeleton -->
- Split: 510 contracts, split by title into 405 train / 51 val / 51 test, with 3 seed contracts held out. `rng_seed` 42; strata come from title suffixes, because CUAD has no contract-type field. The manifest data/splits/cuad_split.json is the only split; Hugging Face's own "test" file is not used. <!-- src: SESSION-LOG 2026-10-05 split entry; ARCH § CUAD split -->
- The test split was never read or scored, and no test file was built. <!-- src: ARCH § Classifier validation result; SESSION-LOG 2026-10-05 -->

Clause data. Contracts are normalised and segmented (Chapter 3). A clause carries a CUAD category when an answer span overlaps it by at least 50% of the answer's length. <!-- src: ARCH § Classifier data (CUAD) -->

| item | value | source |
|---|---|---|
| categories | 41 | SESSION-LOG 2026-10-05 CUAD prep |
| train clauses | 35,520 (405 contracts) | same |
| val clauses | 3,425 (51 contracts) | same |
| answer spans assigned to at least one clause | 11,790 | same |
| answer spans assigned to no clause | 103 (0.9%) | same |
| train after 3:1 all-zero downsampling | 21,568 | same; SESSION-LOG 2026-10-05 Kaggle kit |

Table 4.1: CUAD clause data.

## 4.2 Regulatory corpus

| act | sections | in-force date used |
|---|---|---|
| Indian Contract Act, 1872 | ss. 10, 11, 14-19, 23, 27-29, 37, 39, 55, 56, 73-75, 124, 126 | 1872-09-01 |
| Information Technology Act, 2000 | ss. 10A, 43A, 72A | 2009-10-27 |
| IT (Reasonable security practices ... SPDI) Rules, 2011 | rules 3-8 | 2011-04-11 |

Table 4.2: Regulatory corpus. <!-- src: data/regs/SOURCES.md; SESSION-LOG 2026-12-15 -->

- Frozen corpus: data/regs/chunks.jsonl, sha256 `7f6e5452d5ad4d234b6a62c88d7993a60cacf7aecdd87d8fbe114e4c36427795`. It holds 35 chunks (ICA 23, IT Act 3, SPDI 9) in 30 sections. <!-- src: SESSION-LOG 2026-12-15 CORPUS FREEZE; ARCH § Retrieval evaluation (F12) -->
- Not verified: the text against the Gazette (both SPDI copies share the same text-layer artefacts), licences, and the DPDP Act s.44(2) commencement date. The DPDP and GDPR corpora are deferred. <!-- src: SESSION-LOG 2026-12-15; ARCH § Deferred; TODO.md -->

## 4.3 Claim pool

- Verifier split: the 51 CUAD val contracts are divided into dev and eval contracts (data/splits/verifier_split.json lists 26 dev and 25 eval, registered 2026-12-16, seed 42). Thresholds are tuned on dev only. <!-- src: data/splits/verifier_split.json -->
- Clause selection: clauses are ranked by a seeded rule in data/gold/claims_pool_manifest.json. A rule for unlocking reserve clauses strictly in rank order was pre-registered on 2026-12-16, before any label existed. <!-- src: claims_pool_manifest.json; TODO.md claim-pool line -->
- Generation: a local model (`qwen2.5:3b` via Ollama) summarises each clause, and `models/gemini-2.5-flash` decomposes the summary into atomic claims. Both models are recorded on every row. <!-- src: summarizer_model / decomposer_model fields of data/gold/claim_pool.jsonl -->
- Frozen pool: 92 clauses, 433 claims (commit 82382c4), sha256 `cc4c957d52efed48268c8f5048135ebc12b1f087c5eaecdee123f793118c9609`. The eval part covers 32 clauses. <!-- src: git log 82382c4; ARCH § Regeneration ablation result (F9) -->
- Copy check: 16 of 433 claims carry `copy_check: "fail"`, meaning the summary states a number or duration that the clause does not. They were flagged, not dropped: all 433 were labelled. <!-- src: ARCH § Known data limitations -->

## 4.4 Gold labels and provenance

Rubric (docs/labeling_guidelines.md). The annotator sees the clause and one claim, never the summary or any model output:

- **supported**: the clause states or directly entails everything in the claim.
- **unsupported**: any part of the claim is contradicted by the clause or not stated in it.
- **skip**: the claim cannot be judged. Skips are counted and reported.

The verifier sees the same canonical clause text.

Provenance:

> All 433 gold labels in the committed label file were written by me, Yashwanth, with the terminal labeling tool. The repository history contains an earlier record (commit 47167e5 message and data/gold/eval_provenance_claude_code.json) stating that an AI assistant wrote part of the labels; that record is superseded by this statement.

<!-- Statement text supplied by the author on 2026-12-18, verbatim. Also recorded in ARCH § Known data limitations. Do not cite the agreement or kappa figures in the 47167e5 commit message. -->

The earlier record is still in the git history and is kept, not deleted. The label file used by every evaluation (data/gold/claims_labels_yashwanth.jsonl, sha256 `287a7819ff1b17bbb6f4bfe284f2bfe2d667b1fa9eed1648c0458f713dc2eb0b`) was last changed in commit 47167e5. <!-- src: ARCH § Regeneration ablation result (F9) frozen inputs; git log -->

| gold set | rows | labels | source |
|---|---|---|---|
| claim labels, all | 433 | 432 non-skip, 1 skip | ARCH § Known data limitations |
| dev (threshold tuning) | 274 | 148 supported, 125 unsupported, 1 skip | configs/verifier_thresholds.json dev block |
| eval (round 0) | 159 | 38 unsupported, 0 skips | ARCH § Regeneration ablation result (F9) |
| regeneration pool (new claims) | 39 | hand labels | commits a2749b5, 6726e8c |
| retrieval queries | 60 | 38 with one gold section, 22 with two | ARCH § Retrieval evaluation result (F12) |

Table 4.3: Gold sets.

- Agreement: a 22-row blind re-label by the same annotator exists (data/gold/eval_kappa_human_audit_22.jsonl). It measures self-consistency, not inter-annotator agreement. No kappa figure is reported because none has been computed with the repository's kappa utility. <!-- src: ARCH § Known data limitations (Kappa) -->
- Freeze: the sha256 of every frozen gold file is recorded in ARCHITECTURE.md (see Chapters 6 to 8). In git, the label file was last changed in 47167e5 (2026-12-18 05:36 UTC) and the dev/eval exports in 7906881 (06:16 UTC), both before the thresholds were committed in a64cc14 (06:25 UTC). <!-- src: git log; AGENTS.md § Data and secrets -->

## 4.5 Data caveats

- **Mid-sentence clauses.** 18 of 92 pool clauses (85 of 433 claim rows) start mid-sentence, and 11 of them (62 rows) start with "(" (CUAD list items without their lead-in sentence). Counted by a first-character heuristic, so the numbers are approximate. <!-- src: ARCH § Known data limitations -->
- **Repeated page legends.** About 1.8% of clauses in a 58-contract train sample contain repeated page legends (a lower bound); the normaliser does not strip them. <!-- src: TODO.md -->
- **Single-character runs.** 664 of 35,520 train clauses contain a run of 20 or more of a single character (for example dash rules), which inflates wordpiece counts. <!-- src: SESSION-LOG 2026-10-05 Kaggle kit; TODO.md -->
