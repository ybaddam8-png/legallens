# LegalLens — Final Master Proposal

**Title:** LegalLens: Evidence-Grounded Contract Compliance and Hallucination Verification
**Team:** A. Shiva Sai (24P61A6601) · B. V. Yashwanth Reddy (24P61A6617) · D. Naveen Raj (24P61A6647)
**Department:** CSE (AI & ML), VBIT | **Guide:** Mrs. Yasmeen Sulthana | **HOD:** Dr. K. Shirisha Reddy

---

## 1. Executive summary
Contracts are hard to read and regulations keep changing. LLMs can explain both, but they also fabricate. LegalLens is an NLP system that (1) segments a contract into clauses, (2) classifies them with a transformer fine-tuned on CUAD, (3) writes plain-language summaries, (4) retrieves relevant regulatory requirements with hybrid retrieval and reranking, (5) flags potential conflicts, and (6) **verifies every generated claim against evidence using natural language inference, flagging or regenerating unsupported claims.** The contribution is not a new model, but a measured, end-to-end pipeline that quantifies how much a verification layer reduces hallucination in legal summarization and compliance mapping.

## 2. Problem
See PSD. In short: legal documents are opaque, compliance is complex, and LLM/RAG outputs can be unsupported without the user knowing.

## 3. Proposed solution
```
Contract → Ingest → Clause Segmentation → Clause Classification (CUAD)
                                   │
                                   ├→ Plain-language summary ─┐
                                   │                           ├→ Claim decomposition → NLI verification ─→ pass → UI
                                   └→ Hybrid retrieval + rerank → Obligation↔Requirement mapping ┘         └ fail → regenerate (≤2) → flag
```

## 4. Novelty and contribution
1. **Claim-level verification inside the loop** for both summaries and compliance findings (not only final answers).
2. **Joint pipeline evaluation:** classification, retrieval, generation, and faithfulness measured together, with ablations that isolate each component's contribution.
3. **Evidence-first UX:** each statement is traceable to a text span; unsupported content is visible, not hidden.
4. **Honest verifier evaluation:** the NLI verifier is itself measured against human claim labels.

## 5. Methodology
| Stage | Method | Tools |
|-------|--------|-------|
| Segmentation | Rule-based + length-based split | Python, regex, spaCy |
| Classification | Fine-tune Legal-BERT / DeBERTa-v3, multi-label | HF Transformers, PyTorch |
| Summarization | Constrained LLM prompting | Gemini API or local Llama/Qwen via Ollama |
| Retrieval | BM25 + BGE dense, RRF, cross-encoder rerank | rank_bm25, sentence-transformers, FAISS |
| Mapping | NLI + LLM rationale | DeBERTa NLI |
| Verification | Atomic claims + NLI, threshold-tuned | HF cross-encoder NLI |
| UI/API | FastAPI backend, Streamlit frontend | — |

## 6. Datasets and corpora
- **CUAD** v1 (510 commercial contracts from 25 contract types, 41 clause categories, 13,000+ expert annotations; sourced from SEC EDGAR; CC BY 4.0) for classification.
- **Regulatory corpus:** hand-curated sections from Indian Contract Act 1872, IT Act 2000, DPDP Act 2023 and DPDP Rules 2025 (assumed; confirm jurisdiction with guide). The DPDP Act and Rules were notified in November 2025 and commence in stages, with substantive obligations from 14 May 2027; each chunk records its in-force date. Optionally GDPR for cross-check.
- **Team-built gold sets:** 50 clause summaries, 100 retrieval queries, 60 clause–requirement conflict labels, 200 claim-support labels.

## 7. Evaluation plan
| Component | Metrics | Baselines |
|-----------|---------|-----------|
| Classification | Macro/micro F1, per-class F1, AUPR | TF-IDF + LogReg; off-the-shelf BERT |
| Summarization | ROUGE-1/2/L, BERTScore | Extractive (first sentence), zero-shot LLM without constraints |
| Retrieval | Recall@K, MRR | BM25 only; dense only; hybrid w/o rerank |
| Verification | Claim faithfulness, hallucination rate, verifier accuracy | Pipeline without verifier |
| System | Ablations, latency, error analysis | — |

Hallucination rate = 1 − faithfulness = fraction of displayed claims judged unsupported by human annotators (2 annotators on a sample; report agreement).

## 8. Work plan (8 weeks)
| Week | Deliverable |
|------|-------------|
| 1 | Literature review, dataset download, environment, ingestion |
| 2 | Segmentation + CUAD→clause classification data conversion, baselines |
| 3 | Fine-tuning, classification evaluation |
| 4 | Regulatory corpus build, hybrid retrieval + rerank, retrieval eval |
| 5 | Summarization, claim decomposition, mapping |
| 6 | NLI verifier, threshold tuning, regeneration loop |
| 7 | UI, export, ablations, gold-set evaluation |
| 8 | Report, slides, demo, buffer |

## 9. Proposed team roles (adjust as agreed)
| Member | Primary | Secondary |
|--------|---------|-----------|
| A. Shiva Sai | Classification (data conversion, fine-tuning, eval) | Segmentation |
| B. V. Yashwanth Reddy | Retrieval + RAG, verification loop, system integration | Backend |
| D. Naveen Raj | Frontend/UI, evaluation harness, gold-set annotation | Report |

## 10. Resources
Kaggle Notebooks (documented weekly GPU quota of about 30 hours, on a P100 or 2×T4) and Colab's free T4 (allocation not guaranteed), HuggingFace models, GitHub repo, and a local open-weight model or a Gemini API key. No paid services are required, but the unpaid Gemini tier is for public/sample contracts only (see Section 12).

## 11. Expected outcomes
Working prototype; open evaluation scripts; results tables and ablations; project report; demo. Claims will be limited to what the measurements show.

## 12. Risks, limitations, ethics
- CUAD contracts come from U.S. SEC EDGAR filings, which its authors describe as more complicated and heavily negotiated than the general population of contracts; transfer to Indian and SME-style contracts will be measured, not assumed. CUAD annotations are also noisy in places: the LexGLUE authors excluded CUAD citing very low model F1 and annotation problems such as indirect and redacted spans.
- NLI can err on long or negated legal text; verifier errors are reported.
- Not legal advice; system abstains or flags when evidence is insufficient.
- Local-model mode keeps uploaded contracts on the user's machine. If a cloud LLM API is used, contract text is sent to it and the UI will warn the user. Under Google's terms, content sent through the unpaid Gemini API quota may be used to improve Google products and read by human reviewers, whereas a billing-enabled (Paid Services) project is not used for that. The project therefore sends only public/sample contracts to the unpaid tier.

## 13. Conclusion
LegalLens targets a concrete failure mode of current legal AI (unsupported claims) with a measurable mitigation, using free tools and a reproducible evaluation.
