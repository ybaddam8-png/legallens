# 3. System design

<!-- Sources: ARCHITECTURE.md § Stack, § Folder structure, § Layer rules, § Config, § Normalizer and segmenter (F2), § Decisions that are expensive to reverse, § Priorities, § Deferred; AGENTS.md § Layers, § LLM and model rules. Built/not-built status was checked against the src/legallens/ tree on 2026-12-18. -->

## 3.1 Stack

| Layer | Choice |
|---|---|
| Runtime | Python 3.11, venv + pip, pinned in requirements.lock |
| Models | legal-bert-base-uncased (classifier), deberta-v3-base (comparator), bge-small (embeddings), bge-reranker-base (reranker), DeBERTa-v3-base mnli-fever-anli (NLI); revisions pinned in configs/models.lock.yaml |
| LLM | Gemini (`models/gemini-2.5-flash`, fallback `models/gemini-2.5-flash-lite`) or Ollama (`qwen2.5:3b`), behind one LLMClient port |
| Retrieval | rank_bm25 + FAISS IndexFlatIP, reciprocal rank fusion, cross-encoder reranking |
| Storage | SQLite + files (FAISS index, BM25 pickle, LLM cache) |
| Hosting | Local only; classifier fine-tuning on Kaggle |

<!-- src: ARCH § Stack, § Config; configs/models.lock.yaml. The Backend/Frontend/Ingest rows of ARCH § Stack are left out: not built (3.5). -->

## 3.2 Layers

```
ui -> api | evaluation -> pipeline -> stages | adapters -> domain -> config | obs
```

- Stages import only the domain package, never each other. Adapters implement ports (Python Protocols) defined in the domain.
- Only the pipeline package wires stages to adapters. The evaluation package may construct adapters, for example to replay the LLM stack from cache.
- `obs` (logging) and `config` are siblings; logging takes plain arguments and never imports config.
- import-linter enforces these rules as part of `make check`, along with ruff, mypy, pytest and a secrets scan.

<!-- src: ARCH § Layer rules; AGENTS.md § Layers, § Standards -->

Figure 3.1 (to draw): the layer diagram above, with arrows for allowed imports.

## 3.3 LLM access path

Every LLM call goes through the same three components: <!-- src: AGENTS.md § LLM and model rules; ARCH § Key files, § Deferred -->

- **Cache.** The key is the sha256 of canonical JSON `{prompt, model, params}`. Prompt files are expanded before keying, so editing a prompt creates a new key. Cache files stay local because they may hold contract text.
- **Budget guard.** Per-job and daily call ceilings; the daily count is kept in SQLite per UTC day. The charge happens before the call; exceeding a ceiling raises `BudgetExceededError` and halts the run. Cache hits and replay cost nothing. The ceilings count calls only; token and requests-per-minute ceilings are deferred.
- **Replay mode.** Evaluation runs read only from the cache. A cache miss raises `CacheMissError` and never falls back to the network. Tests never call the API.

Gemini calls are paced at least `gemini_min_interval_s` (default 5.0 s) apart, per process. Gemini models are pinned to concrete names; `-latest` aliases and preview models are rejected because they break cache reproducibility.

## 3.4 Text normalisation and segmentation

- `normalize_text` is the only normaliser. It returns canonical text plus an offset map back to the raw text, so every span can be traced to the source. <!-- src: ARCH § Normalizer and segmenter (F2) -->
- `segment` splits canonical text into clauses. Boundaries are blank lines and line-start numbering or all-caps headings. Fragments under 15 tokens merge into a neighbour, a heading-only fragment joins the following body, and segments over 350 tokens split at sentence boundaries. A single sentence over 350 tokens is hard-split into windows (stride 300, overlap 50). Tokens are whitespace tokens, so they undercount wordpieces (Chapter 5).

## 3.5 Built and not built

<!-- src: src/legallens/ tree on 2026-12-18; ARCH § Priorities (conflict mapping cut 2026-12-18); AGENTS.md § LLM and model rules (live eval mode not built). ARCH § Folder structure and § Key files mark pipeline/run.py "designed, not built". -->

Figure 3.2 (to draw): the planned data flow from 1.2, with built stages solid and cut stages hatched.

| Component | Status | Where |
|---|---|---|
| Normaliser, segmenter | built | stages/ingest/normalize.py, stages/segment/ |
| CUAD preparation, classifier thresholds | built; training runs offline on Kaggle, with no in-repo inference path | stages/classify/, scripts/train_classifier.py |
| Summariser, claim decomposition, claim pool | built | stages/summarize/, stages/claims/, pipeline/claim_pool.py |
| Regulatory corpus parser and chunker | built | stages/corpus/ |
| Hybrid retrieval (BM25, dense, RRF, rerank) | built | stages/retrieve/, pipeline/retrieval.py |
| NLI verifier | built | stages/verify/ |
| Regeneration loop | built | stages/regenerate/, pipeline/regenerate.py |
| Adapters: Gemini, Ollama, LLM cache, budget, NLI, embedder, reranker, BM25 | built | adapters/ |
| Evaluation suites: smoke, verify, regen, retrieval | built | evaluation/ |
| End-to-end `analyze_contract` (pipeline/run.py) | **cut**: designed, not built | — |
| PDF / DOCX ingest | **cut** | — |
| OCR | **cut** | — |
| Legal guidance (advise) | **cut** | stages/advise/ is an empty package |
| Conflict mapping | **cut** on 2026-12-18 | stages/mapping/ is an empty package |
| API | **cut** | api/ is an empty package |
| UI | **cut** | ui/ is an empty package |
| Live evaluation mode | not built | — |

A cut component was not built at all; nothing in the repository fakes or stubs it. <!-- src: AGENTS.md § Quality --> Conflict mapping was cut because the verifier's precision for "unsupported" on the evaluation claims was 0.284, so most conflict flags would have been false (Chapter 7). <!-- src: ARCH § Priorities --> The recorded cut-first order was advise/OCR, then UI/export, extra encoders, conflict mapping. Without `analyze_contract` there is no end-to-end run: each component is evaluated separately in Chapters 5 to 8.

## 3.6 Decisions that are expensive to reverse

1. One canonical normalised text with character offsets (OCR was meant to use the same normaliser).
2. The CUAD split is made by contract and frozen in a manifest.
3. A versioned result schema carrying `schema_version` and `disclaimer`, with `abstain` among the verdict labels.
4. Ports for the LLM, NLI model, embedder and OCR.
5. One `analyze_contract()` shared by the API and evaluation (designed, not built).
6. Gold claims split into dev and eval before thresholds were tuned.
7. Regulatory chunk schema: act, section, heading, date, in_force_from. Retrieval labels are per section and inherited by every chunk of that section.

<!-- src: ARCH § Decisions that are expensive to reverse -->
