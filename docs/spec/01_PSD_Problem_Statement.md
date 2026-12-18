# LegalLens — Problem Statement Document (PSD)

**Project:** LegalLens: Evidence-Grounded Contract Compliance and Hallucination Verification
**Team:** A. Shiva Sai (24P61A6601), B. V. Yashwanth Reddy (24P61A6617), D. Naveen Raj (24P61A6647)
**Institute:** Vignana Bharathi Institute of Technology (VBIT), CSE (AI & ML)
**Internal Guide:** Mrs. Yasmeen Sulthana | **HOD:** Dr. K. Shirisha Reddy
**Version:** 1.1 (fact-checked 30 Sep 2026)

---

## 1. Background
Commercial contracts are written in dense legal language that non-experts (startup founders, SMEs, students, procurement staff) cannot easily interpret. At the same time, organizations must check that contract terms comply with regulations that are complex and change frequently. Manual review by lawyers is slow and expensive, so many small organizations sign contracts they do not fully understand.

## 2. Problem Statement
Existing LLM-based tools can summarize contracts and answer compliance questions, but they:
1. **Hallucinate**: they generate claims not supported by the contract or by any regulation. Even retrieval-augmented (RAG) systems can misquote, over-generalize, or attach a real citation to an unsupported claim.
2. **Provide no verification layer**: the user cannot tell which sentences are grounded and which are invented.
3. **Do not map obligations to regulations**: summaries and compliance answers are typically disconnected.

**Core problem:** *There is no lightweight, reproducible pipeline that turns a contract into plain-language clause summaries and regulatory conflict flags in which every generated claim is checked against retrieved evidence before it reaches the user.*

## 3. Why it matters
- A hallucinated "this clause is compliant" is worse than no answer: it creates false confidence in a legal decision.
- Legal text has high stakes and low tolerance for unsupported statements.
- Published evaluations report high hallucination rates in legal settings: general-purpose LLMs asked verifiable questions about US federal court cases hallucinated 58%–88% of the time (Dahl et al., 2024; ref 21), and RAG-based commercial legal research tools from LexisNexis and Thomson Reuters hallucinated 17%–33% of the time (Magesh et al., 2025; ref 22). These studies test legal-research queries, not contract summarization, so they motivate LegalLens rather than directly measure the problem it targets.

## 4. Objectives
| # | Objective |
|---|-----------|
| O1 | Segment a contract into clauses automatically. |
| O2 | Classify each clause into legal categories using a transformer fine-tuned on CUAD. |
| O3 | Generate plain-language summaries of clauses. |
| O4 | Retrieve relevant regulatory requirements via hybrid retrieval + reranking. |
| O5 | Map contractual obligations to requirements and flag potential conflicts. |
| O6 | Verify every generated claim against evidence using NLI; flag unsupported claims and regenerate. |
| O7 | Evaluate quantitatively (F1, ROUGE/BERTScore, Recall@K, faithfulness, hallucination rate). |

## 5. Scope
**In scope**
- English-language commercial contracts (text-based PDF, DOCX, TXT).
- Clause classification over CUAD categories.
- Compliance mapping against a curated regulatory corpus (assumed: Indian Contract Act 1872, IT Act 2000, DPDP Act 2023 with the DPDP Rules 2025; extensible). Status note: the DPDP Act and Rules were notified in November 2025 with staggered commencement (14 Nov 2025, 14 Nov 2026, 14 May 2027); the substantive obligations take effect on 14 May 2027 (confirm against the Gazette notification). Until then the IT Act 2000 and the 2011 SPDI Rules continue to govern privacy, so the corpus records in-force dates and findings under provisions not yet in force are labeled as such.
- Claim-level verification with NLI; evidence-highlighting UI; exportable report.

**Out of scope**
- Scanned/handwritten contracts (no OCR in v1).
- Non-English contracts.
- Giving legal advice or binding legal conclusions.
- Contract drafting/redlining, negotiation, e-signature.
- Real-time tracking of regulatory amendments (corpus is updated manually).

## 6. Target users
1. Non-lawyer business users and students reviewing contracts.
2. Compliance analysts wanting a first-pass triage.
3. Academic evaluators (reproducible evaluation harness).

## 7. Assumptions
- CUAD (510 English commercial contracts from U.S. SEC EDGAR filings, CC BY 4.0) is the available labeled dataset; regulatory corpus will be jurisdiction-specific and small, hand-curated.
- Free/low-cost compute (Colab/Kaggle GPU, local CPU inference, free-tier LLM API or local open-weight LLM). Free GPU access is not guaranteed (Kaggle documents about 30 GPU-hours per week; Colab's free allocation is not fixed). Content sent through the unpaid Gemini API quota may be used by Google to improve its products, so real contracts are not sent to it.
- The output is decision **support**; a human reviews flagged items.

## 8. Constraints
- Academic timeline (~8 weeks), team of 3, no paid infrastructure.
- No access to annotated Indian-regulation compliance data; must build a small gold set manually.

## 9. Success criteria (targets, to be validated, not results)
| Metric | Target |
|--------|--------|
| Clause classification macro-F1 (CUAD test) | Beat TF-IDF+LR baseline; aim ≥ 0.70 |
| Retrieval Recall@5 (hybrid+rerank) | > BM25-only and dense-only baselines |
| Claim faithfulness (verified pipeline) | Higher than the same pipeline without the verifier |
| Hallucination rate | Measurably reduced vs. no-verifier baseline |
| Verifier agreement with human claim labels | Reported honestly (accuracy/F1) |

## 10. Key risks
| Risk | Mitigation |
|------|------------|
| CUAD domain (US public-company contracts filed on EDGAR) differs from target regulations and from typical SME contracts | State limitation; test on a few Indian-style contracts; evaluate cross-domain drop |
| NLI models weak on long/complex legal text | Verify at atomic-claim level, short evidence spans; measure verifier accuracy |
| Small regulatory corpus limits generalization | Document coverage; make ingestion pipeline extensible |
| LLM API rate limits | Cache outputs; support local model fallback |
| Unpaid-tier LLM data use (Google may use content to improve its products; human reviewers may read it) | Use public/sample contracts only on the unpaid tier; use local model or a billing-enabled project for real contracts |

*Disclaimer: LegalLens is an academic prototype and does not provide legal advice.*
