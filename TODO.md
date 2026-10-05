# TODO

## Now
- [ ] Review the 10 seed claim_text labels (data/gold/seed/claims.jsonl) before committing
- [ ] Put GEMINI_API_KEY in .env (never in chat)
- [x] Domain models, ports, config, logging, LLM cache + budget guard, tests
- [x] Gold-set schemas (4 sets) + 10 seed claims (smoke-only); smoke eval in replay mode
- [ ] Install Ollama in WSL; check a 3B-class model fits the 6 GB GPU
- [x] Download CUAD (HF parquet revision d9c4ee0, in data/cuad/hf)
- [x] Write the contract-level CUAD split manifest (data/splits/cuad_split.json, uncommitted: review, then commit)

## Next
- [ ] Install skills engineering-standards + genai-project, re-run the doc audit (week-1 audit was against general best practice)
- [ ] LLM backend adapters (llm_gemini, llm_ollama) behind LLMClient; live eval mode
- [ ] configs/models.lock.yaml with the first model download
- [ ] Gate gaps: ruff format check, mypy on tests, coverage floor, token/RPM ceilings
- [ ] Gold freeze: record sha256 of gold files once thresholds are tuned
- [x] Canonical normalizer + F2 segmenter (stages/ingest/normalize.py, stages/segment/segment.py)
- [x] CUAD prep + TF-IDF baseline (val macro-F1 0.579 over 40 classes with a val positive, micro 0.689; thresholds tuned and scored on the same val, so optimistic)
- [x] Week 2 CUAD prep (done: 5.81% > 384, max_len=512): tokenizer-count clauses with legal-bert wordpieces; if more than 5% exceed 384, lower the segment limit (whitespace tokens undercount wordpieces)
- [ ] Map gold `*_span_raw` (seed claims) to canonical offsets through the normalizer
- [ ] Ingest adapters for PDF, DOCX, TXT must call normalize_text; OCR output too
- [ ] Segmenter sanity on val-split contracts only (clause counts, min/max tokens) before any threshold choice
- [ ] Kaggle fine-tune notebook: legal-bert, then deberta-v3

- [ ] Known limitation: page legends repeat inside some contracts (about 1.8% of clauses on a 58-contract train sample, a lower bound). normalize_text does not strip them yet; cite in error analysis
- [ ] Look at the longest train clauses by wordpieces (max 5075 for <= 350 whitespace tokens) to see what inflates them
- [ ] Transformer fine-tune prep: reuse downsample_zero with settings.random_seed, max_len=512
- [ ] 8 of 41 classes have < 5 val positives (No-Solicit Of Customers has 0): report them as untuned, consider a contract-level CV for rare classes

## Later
- [ ] Regulatory corpus chunks, hybrid retrieval, verifier, advise, OCR, UI
