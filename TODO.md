# TODO

## Now
- [ ] Review the 10 seed claim_text labels (data/gold/seed/claims.jsonl) before committing
- [ ] Put GEMINI_API_KEY in .env (never in chat)
- [x] Domain models, ports, config, logging, LLM cache + budget guard, tests
- [x] Gold-set schemas (4 sets) + 10 seed claims (smoke-only); smoke eval in replay mode
- [ ] Install Ollama in WSL; check a 3B-class model fits the 6 GB GPU
- [x] Download CUAD (HF parquet revision d9c4ee0, in data/cuad/hf)
- [ ] Write the contract-level CUAD split manifest

## Next
- [ ] Install skills engineering-standards + genai-project, re-run the doc audit (week-1 audit was against general best practice)
- [ ] LLM backend adapters (llm_gemini, llm_ollama) behind LLMClient; live eval mode
- [ ] configs/models.lock.yaml with the first model download
- [ ] Gate gaps: ruff format check, mypy on tests, coverage floor, token/RPM ceilings
- [ ] Gold freeze: record sha256 of gold files once thresholds are tuned
- [ ] Segmenter, CUAD prep, TF-IDF baseline
- [ ] Kaggle fine-tune notebook: legal-bert, then deberta-v3

## Later
- [ ] Regulatory corpus chunks, hybrid retrieval, verifier, advise, OCR, UI
