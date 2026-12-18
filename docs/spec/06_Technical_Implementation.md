# LegalLens — Technical Implementation

## 1. Architecture
```
┌──────────┐   ┌────────────────────────── FastAPI ──────────────────────────┐
│Streamlit │──▶│ /analyze                                                    │
│   UI     │   │  ingest → segment → classify → summarize → decompose        │
└──────────┘   │                         └→ retrieve → map ──┘               │
               │                              verify (NLI) ⇄ regenerate      │
               └─────────────────────────────────────────────────────────────┘
        Stores: FAISS index (+BM25 pickle), SQLite (sessions/results), disk cache (LLM outputs)
```

## 2. Stack (Ubuntu, Python 3.11)
| Layer | Choice | Reason |
|-------|--------|--------|
| Classification | `nlpaueb/legal-bert-base-uncased` (baseline) and `microsoft/deberta-v3-base` | Domain vs. general encoder comparison; optional third encoder `nlpaueb/bert-base-uncased-contracts` (Legal-BERT variant pre-trained on US contracts) |
| Embeddings | `BAAI/bge-small-en-v1.5` | Good quality, runs on CPU |
| Reranker | `BAAI/bge-reranker-base` | Cross-encoder rerank |
| NLI | `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` (or `cross-encoder/nli-deberta-v3-base`) | Strong open NLI |
| LLM | Gemini API (unpaid quota, public/sample contracts only); local Qwen/Llama via Ollama for real contracts | No cost within quotas, swappable; unpaid-tier data use, see Section 9 |
| Vector search | FAISS (flat/IP) | Small corpus, no server |
| Sparse | `rank_bm25` | Simple |
| Backend / UI | FastAPI / Streamlit | Fast to build |

Model IDs checked on HuggingFace on 30 Sep 2026; all of the above exist: `nlpaueb/legal-bert-base-uncased` (cc-by-sa-4.0), `BAAI/bge-small-en-v1.5` (English), `BAAI/bge-reranker-base` (English and Chinese cross-encoder), `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` (MIT), `cross-encoder/nli-deberta-v3-base` (Apache-2.0, trained on SNLI and MultiNLI). Pin exact revisions for reproducibility. NLI models differ in label order (the cross-encoder card maps outputs to contradiction, entailment, neutral), so read `model.config.id2label` instead of hard-coding indices.

## 3. Repository layout
```
legallens/
├─ pyproject.toml / requirements.txt
├─ data/{cuad,regs,gold}/
├─ src/
│  ├─ ingest/{loader.py,clean.py}
│  ├─ segment/segmenter.py
│  ├─ classify/{prep_cuad.py,train.py,predict.py}
│  ├─ generate/{llm.py,summarize.py,claims.py,prompts.py}
│  ├─ rag/{chunk.py,index.py,retrieve.py,rerank.py}
│  ├─ map/conflicts.py
│  ├─ verify/{nli.py,verifier.py,loop.py}
│  ├─ api/main.py
│  └─ ui/app.py
├─ eval/{classify.py,summarize.py,retrieval.py,verify.py,run.py}
├─ configs/default.yaml
└─ tests/
```

## 4. Setup
```bash
sudo apt update && sudo apt install -y software-properties-common git poppler-utils
sudo add-apt-repository -y ppa:deadsnakes/ppa && sudo apt update
sudo apt install -y python3.11 python3.11-venv python3.11-dev
python3.11 -m venv .venv && source .venv/bin/activate
pip install torch transformers datasets accelerate scikit-learn sentence-transformers \
  faiss-cpu rank-bm25 pdfplumber python-docx spacy fastapi uvicorn streamlit \
  rouge-score bert-score evaluate pyyaml pydantic
python -m spacy download en_core_web_sm
```

## 5. Module details

### 5.1 CUAD → clause classification data (`prep_cuad.py`)
CUAD is SQuAD-style QA: each contract has 41 questions, each with zero or more answer spans.
1. Segment each contract with the same segmenter used at inference.
2. For each segment, label = set of categories whose answer span overlaps the segment (≥ 50% of span or IoU threshold).
3. Segments with no overlapping spans → all-zero (“None”) label.
4. **Split by contract**, not by clause (avoid leakage): 80/10/10 with fixed seed.
5. Down-sample “None” segments (e.g., 3:1 vs. positive) for training; evaluate on the natural distribution.

### 5.2 Fine-tuning (`train.py`)
```python
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL, num_labels=41, problem_type="multi_label_classification")
# BCEWithLogits loss, pos_weight per class for imbalance
# max_len=384, lr=2e-5, epochs=4-6, batch=16 (grad accum if needed), fp16 on T4
# eval: macro-F1, micro-F1, per-class F1; per-class threshold tuned on val set
```

### 5.3 Segmentation (`segmenter.py`)
Regex for numbered headings, then merge/split by token length as specified in Features F2. Keep `start/end` char offsets for UI highlighting.

### 5.4 Summaries and claims (`summarize.py`, `claims.py`)
Prompt skeleton:
```
You are summarizing a contract clause for a non-lawyer.
Rules: use ONLY facts in the clause; keep numbers, dates, durations, party names exact;
if something is unclear say "unclear in the clause"; max 3 sentences.
Clause category: {label}
Clause: {text}
```
Claim decomposition: ask the LLM for a JSON list of atomic claims; validate with pydantic; fallback to sentence split.

### 5.5 Regulatory index (`rag/`)
- Chunk regulations by section/sub-section (keep `act`, `section`, `date` and `in_force_from` metadata); target 100–250 tokens per chunk. DPDP provisions commence in stages (14 Nov 2025, 14 Nov 2026, 14 May 2027), so report findings under provisions not yet in force as "not yet in force".
- BM25 over tokenized chunks; BGE embeddings normalized, FAISS `IndexFlatIP`.
- Retrieval: top-50 each → RRF (`score = Σ 1/(60+rank)`) → rerank top-20 → return top-5.

### 5.6 Conflict mapping (`map/conflicts.py`)
```python
for req in retrieved:
    p = nli(premise=req.text, hypothesis=obligation)   # entail/neutral/contra
    status = "conflict" if p.contra > τc else "consistent" if p.entail > τe else "not_addressed"
```
Rationale text from LLM constrained to quote both spans. Cross-references and defined terms are a known failure area; log them in error analysis.

### 5.7 Verification and regeneration (`verify/`)
```python
def verify_claim(claim, evidence_chunks):
    scores = [nli(premise=c, hypothesis=claim) for c in evidence_chunks]
    e = max(s.entail for s in scores); k = max(s.contra for s in scores)
    if e >= T_HIGH: return "supported"
    if k >= T_CONTRA or e < T_LOW: return "unsupported"
    return "uncertain"

def run_loop(clause, max_retries=2):
    out = summarize(clause)
    for _ in range(max_retries + 1):
        claims = decompose(out)
        res = [(c, verify_claim(c, chunks(clause))) for c in claims]
        bad = [c for c, s in res if s == "unsupported"]
        if not bad: return out, res
        out = regenerate(clause, out, bad)     # feedback prompt
    return drop_unsupported(out, bad), res     # mark "partially verified"
```
Thresholds `T_HIGH, T_LOW, T_CONTRA` are tuned on the human-labeled dev claims by sweeping and picking the operating point that favors catching unsupported claims (high recall for "unsupported").

### 5.8 API (`api/main.py`)
| Endpoint | Purpose |
|----------|---------|
| `POST /analyze` | multipart upload → job id |
| `GET /jobs/{id}` | status + results JSON |
| `GET /jobs/{id}/report?format=pdf|json` | export |
| `POST /corpus/ingest` | (stretch) add regulation |

Result schema (abridged):
```json
{"clauses":[{"id":"c12","text":"...","labels":[{"name":"Governing Law","p":0.93}],
 "summary":"...","claims":[{"text":"...","status":"supported","evidence":{"span":[120,260]}}],
 "compliance":[{"requirement_id":"DPDP-8","status":"conflict","rationale":"..."}]}]}
```

## 6. Evaluation harness (`eval/`)
| Script | Computes |
|--------|----------|
| `classify.py` | macro/micro F1, per-class F1, AUPR on test contracts |
| `summarize.py` | ROUGE-1/2/L, BERTScore vs. gold summaries |
| `retrieval.py` | Recall@{1,3,5,10}, MRR for BM25 / dense / hybrid / hybrid+rerank |
| `verify.py` | verifier accuracy/F1 vs. human labels; faithfulness = supported / total claims; hallucination rate = 1 − faithfulness; ablations (no verifier, flag-only, regenerate) |
| `run.py` | runs all, writes `results/*.csv` and a markdown summary |

Human annotation: two annotators label claim support (supported / not) on ≥ 200 claims; report Cohen's kappa; resolve disagreements by discussion.

## 7. Testing
- Unit: segmenter edge cases, span-overlap labeling, RRF, JSON parsing.
- Integration: end-to-end on 3 sample contracts; snapshot of result schema.
- Regression: fixed seed eval on small subset in CI-style script.

## 8. Performance and cost notes
- Fine-tuning is expected to fit a free 16 GB T4 with fp16 and max_len 384; this is untested until profiled in week 2. Kaggle documents a weekly GPU quota of 30 hours (sometimes higher) on a P100 or 2×T4; Colab's free T4 allocation is not guaranteed.
- Cache every LLM call by hash of (prompt, model) to save quota and make evaluation reproducible.
- Load NLI/embedding/rerank models once at startup; batch NLI calls.
- If no GPU at inference: use the small BGE model and a base-size NLI; expect slower verification.

## 9. Security and privacy
- Process files in a temp directory; delete after session unless exported.
- Warn users when text is sent to a cloud LLM; offer local-model mode. Google's Gemini API terms allow content sent through the unpaid quota to be used to improve Google products, with human reviewers able to read inputs and outputs; activating Cloud Billing makes all usage Paid Services, which Google does not use for product improvement. Use only public/sample contracts on the unpaid tier.
- Never log full contract text.

## 10. Build order (recommended)
1. Ingestion + segmenter → 2. CUAD prep + baseline TF-IDF → 3. Fine-tune → 4. Regs index + retrieval eval → 5. Summaries + claims → 6. NLI verifier + gold labels → 7. Loop + ablations → 8. API/UI → 9. Report.
