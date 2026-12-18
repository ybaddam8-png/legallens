# 6. Regulatory retrieval

<!-- Sources: ARCH § Retrieval evaluation (F12), § Retrieval evaluation result (F12); results/retrieval_eval.md (local, sha256 36ba9333636fcddd5b1fdb16a9a0a2a01b8edf3a13f9024ff63a3d6276a9c81b); git log (fb13f1e, 05c2f20, ea6f655). -->

## 6.1 Method

- **Index text.** One function builds the text that is indexed: the section heading followed by the chunk text. BM25, the dense index and the reranker all read its output. A text-only variant (no heading) is built for the ablation. Chunk ids never change. Each index manifest records the corpus hash, model revisions and file hashes, and the evaluation refuses a stale index. <!-- src: ARCH § Retrieval evaluation (F12) -->
- **Arms.**
  - `bm25_only`
  - `dense_only` (bge-small, FAISS inner product)
  - `hybrid` (reciprocal rank fusion, no rerank)
  - `hybrid_rerank` (fusion followed by the bge-reranker-base cross-encoder)
  - `hybrid_rerank_text_only` (the ablation)

  All arms except the ablation run on the heading-prefixed indexes.
- **Corpus.** 35 chunks in 30 sections (Chapter 4.2). With so few sections, Recall@10 is close to its ceiling.

## 6.2 Pre-registration and scoring

- The headline arm is `hybrid_rerank` on heading indexes, kept as the headline even if it scored worse than the ablation. The headline metric is Recall@5 on the pipeline's own final_k = 5 chunks. This was written into ARCHITECTURE.md in commit fb13f1e (2026-12-16). The 60 gold queries were committed in 05c2f20 (2026-12-18 13:21 UTC) and the results recorded in ea6f655 (2026-12-18 13:29 UTC). <!-- src: ARCH § Retrieval evaluation (F12), § Retrieval evaluation result (F12); git log -->
- Scoring was fixed before any query existed. Chunks collapse to distinct sections in rank order. Recall@k is the number of gold sections among the first k distinct sections divided by the number of gold sections, so a query with 2 gold sections has Recall@1 of at most 0.5. MRR is 1 / rank of the first gold section in the top-10 list, else 0. Secondary metrics use an evaluation-only top-10 list: R@5 over that list, R@1, R@3, R@10 and MRR.
- Statistics: 95% percentile bootstrap over queries, 1,000 resamples, seed 42. The same resample indices are used for every arm and metric and for the paired differences.
- Gold: 60 queries, written by the author before the evaluation was run. Labels are at section level (`relevant_sections`), and each row carries the corpus sha256. 38 queries have one gold section and 22 have two. <!-- src: ARCH § Retrieval evaluation result (F12); commit 05c2f20 "written blind" -->
- The run happened once and was not repeated. It used local models only, with no LLM or network calls. <!-- src: ARCH § Retrieval evaluation result (F12) -->

## 6.3 Results

| arm | R@5 (headline) | MRR | R@1 | R@3 | R@10 |
|---|---|---|---|---|---|
| **hybrid_rerank** | **0.925** [0.867, 0.975] | **0.954** [0.901, 0.992] | 0.750 [0.667, 0.825] | 0.883 [0.817, 0.942] | 0.958 [0.925, 0.992] |
| hybrid | 0.917 [0.850, 0.975] | 0.906 [0.833, 0.964] | 0.692 [0.600, 0.783] | 0.850 [0.775, 0.917] | 0.933 [0.867, 0.983] |
| dense_only | 0.917 [0.850, 0.967] | 0.915 [0.846, 0.969] | 0.700 [0.608, 0.783] | 0.875 [0.800, 0.933] | 0.933 [0.875, 0.983] |
| bm25_only | 0.850 [0.758, 0.925] | 0.844 [0.756, 0.922] | 0.625 [0.517, 0.725] | 0.817 [0.733, 0.892] | 0.900 [0.817, 0.958] |
| hybrid_rerank_text_only | 0.908 [0.850, 0.958] | 0.907 [0.843, 0.958] | 0.675 [0.575, 0.758] | 0.825 [0.742, 0.900] | 0.958 [0.925, 0.992] |

Table 6.1: Retrieval results, n = 60, mean [95% CI]. In the recorded results, R@5 over the top-10 list is identical to the headline R@5 for every arm. <!-- src: ARCH § Retrieval evaluation result (F12), Arms table -->

| headline minus | R@5 (headline) diff [95% CI] | MRR diff [95% CI] |
|---|---|---|
| hybrid | +0.008 [−0.067, 0.092] | +0.049 [0.006, 0.104] |
| dense_only | +0.008 [−0.067, 0.083] | +0.039 [0.001, 0.083] |
| bm25_only | +0.075 [−0.009, 0.175] | +0.110 [0.047, 0.185] |
| hybrid_rerank_text_only | +0.017 [0.000, 0.042] | +0.048 [−0.004, 0.105] |

Table 6.2: Paired differences, `hybrid_rerank` minus each other arm, n = 60. <!-- src: ARCH § Retrieval evaluation result (F12), Paired difference table -->

Figure 6.1 (optional): forest plot of the Table 6.2 intervals.

**Chance baseline.** A uniformly random ranking of the 35 chunks would have an expected headline R@5 of 0.165 (0.1649). It was computed analytically from chunks.jsonl and the gold `relevant_sections` field, using no retriever, models or query text. The chance that at least one of the m_s chunks of section s lands in the top 5 is p(s) = 1 − C(35 − m_s, 5) / C(35, 5). E[R@5] is the mean over queries of the mean p(s) over that query's gold sections. This baseline is descriptive context; it was not a pre-registered arm. No chance baseline was computed for MRR. <!-- src: ARCH § Retrieval evaluation result (F12), chance baseline paragraph -->

## 6.4 Findings

- `hybrid_rerank` has the highest point estimate on every metric except R@10, where it ties with the text-only ablation at 0.958.
- On headline R@5, three of the four paired intervals include zero. The interval against the text-only ablation is [0.000, 0.042].
- On MRR, the paired intervals exclude zero against `bm25_only`, `hybrid` and `dense_only`. The headline arm's advantage shows more in how high the first correct section ranks (MRR) than in whether a correct section appears in the top 5.
- Every arm is far above the 0.165 chance baseline.

<!-- src: ARCH § Retrieval evaluation result (F12), "As measured" -->

## 6.5 Limitations

- n = 60 queries, written by the author of the system.
- Gold is section-level, not chunk- or span-level.
- The 4 smoke queries used during development were not checked for overlap with the gold queries.
- The corpus is small (35 chunks, 30 sections), so the high recall partly reflects how few candidates there are.

<!-- src: ARCH § Retrieval evaluation result (F12), Limitations -->
