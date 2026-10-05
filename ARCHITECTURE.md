# Architecture

## Stack
| Layer | Choice |
|---|---|
| Runtime | Python 3.11, venv + pip, pinned in requirements.lock |
| Backend | FastAPI, in-process background jobs, /v1 API |
| Frontend | Streamlit, HTTP client of the API only (cut-first) |
| Models | legal-bert-base-uncased (classify), deberta-v3-base (comparator), bge-small (embed), bge-reranker-base, DeBERTa-v3 mnli-fever-anli (NLI); revisions pinned in configs/models.lock.yaml |
| LLM | Gemini free tier or Ollama, behind the LLMClient port |
| Ingest | pdfplumber, python-docx, ocrmypdf + Tesseract (only when no text layer) |
| Retrieval | rank_bm25 + FAISS IndexFlatIP, RRF, cross-encoder rerank |
| Storage | SQLite + files (FAISS, BM25 pickle, LLM cache) |
| Hosting | Local only. Fine-tuning on Kaggle |

## Folder structure
```
src/legallens/
  config/      typed settings (YAML + .env)
  obs/         structlog JSON logging, redaction
  domain/      models.py (pydantic schemas), ports.py (Protocols), errors.py
  stages/      ingest segment classify summarize claims retrieve mapping verify advise
  adapters/    llm_gemini llm_ollama llm_cache budget nli_hf embed_bge rerank_bge ocr_tesseract store_sqlite
  pipeline/    run.py (analyze_contract), jobs.py
  api/         main.py routes_v1.py schemas.py
  ui/          app.py
  evaluation/  classify summarize retrieval verify advise run
configs/       default.yaml, models.lock.yaml, prompts/*.txt
data/          cuad/ (ignored), regs/, gold/, splits/ (committed)
tests/         unit/ integration/ fixtures/
scripts/       check_file_lengths.py, no_secrets.sh
```

## Layer rules (enforced by import-linter)
ui -> api | evaluation -> pipeline -> stages | adapters -> domain -> config | obs
- Stages import domain only, never each other.
- Adapters implement ports defined in domain.
- Only pipeline wires stages to adapters.
- ui never imports stages, adapters or pipeline.

## Key files
- domain/models.py: Clause, Claim, Verdict, Finding, Job, versioned result schema
- domain/ports.py: LLMClient, NLIModel, Embedder, Reranker, OCREngine
- pipeline/run.py: the single analyze_contract() used by API and eval
- adapters/budget.py: call ceilings; adapters/llm_cache.py: sha256(prompt|model|params)
- stages/verify/: verifier, regeneration loop, thresholds from config

## Data flow
upload -> ingest (+OCR if no text layer) -> normalized text + char map -> segment -> classify
-> summarize | retrieve+map | advise -> decompose into atomic claims -> NLI verify
-> unsupported: regenerate (max 2) and re-verify -> result JSON -> API -> UI / export.
Evidence: summaries use the clause; mapping and advice use clause + requirement.

## Decisions that are expensive to reverse
1. Canonical normalized text and char offsets (OCR uses the same normalizer).
2. CUAD split by contract, frozen manifest in data/splits/.
3. Versioned result schema.
4. Ports for LLM, NLI, embedder, OCR.
5. One analyze_contract() for API and eval.
6. Gold claims split dev/test before threshold tuning.
7. Reg chunk schema: act, section, in_force_from.

## Deferred
DPDP/GDPR corpus, cross-reference resolution, auth, Docker/hosting, CI server, OCR tuning.