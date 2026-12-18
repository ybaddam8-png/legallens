# LegalLens — Product Requirements Document (PRD)

**Version:** 1.1 (fact-checked 30 Sep 2026) | **Owner:** Team LegalLens | **Status:** Draft for guide review

## 1. Product summary
LegalLens is a web application where a user uploads a contract and receives (a) a clause-by-clause breakdown with category labels and plain-language summaries, (b) regulatory conflict flags with cited requirement text, and (c) a per-claim verification badge (Supported / Unsupported / Uncertain) so the user can see what is grounded in evidence.

## 2. Goals and non-goals
**Goals:** grounded outputs; transparent evidence; reproducible evaluation; runs on modest hardware.
**Non-goals:** legal advice, drafting, OCR, multilingual, multi-tenant SaaS, auth/billing.

## 3. Personas
| Persona | Need | Success |
|---------|------|---------|
| **Anita, startup founder** | Understand a vendor agreement before signing | Reads summaries, sees flagged risks in < 5 min |
| **Ravi, compliance analyst** | Triage many contracts vs. regulations | Sees conflict list with citations, exports report |
| **Evaluator / guide** | Verify claims of the project | Runs eval scripts, gets metrics tables |

## 4. User stories
1. As a user, I upload a PDF/DOCX/TXT so the system can analyze it.
2. As a user, I see the contract split into clauses so I can navigate it.
3. As a user, I see each clause's category (e.g., Governing Law, Termination for Convenience).
4. As a user, I read a plain-language summary of each clause.
5. As a user, I see which regulatory requirements relate to a clause, with source text.
6. As a user, I see potential conflicts and a reason for each.
7. As a user, I see whether each generated claim is supported by evidence, and can click to see the evidence span.
8. As a user, I can export the analysis as PDF/JSON.
9. As an evaluator, I can run a script that reproduces all reported metrics.

## 5. Functional requirements
| ID | Requirement | Priority |
|----|-------------|----------|
| FR-1 | Accept PDF (text-based), DOCX, TXT up to 20 MB | P0 |
| FR-2 | Segment text into clauses (rule-based with fallback) | P0 |
| FR-3 | Classify clauses into CUAD categories with confidence | P0 |
| FR-4 | Generate plain-language summary per clause | P0 |
| FR-5 | Hybrid retrieval (BM25 + dense) + cross-encoder rerank over regulatory corpus | P0 |
| FR-6 | Obligation-to-requirement mapping with conflict / compliant / not-addressed labels | P0 |
| FR-7 | Decompose generated text into atomic claims | P0 |
| FR-8 | Verify each claim with NLI against evidence; label Supported/Unsupported/Uncertain | P0 |
| FR-9 | Regenerate unsupported claims with feedback (max 2 retries), else flag or abstain | P0 |
| FR-10 | UI with evidence highlighting and filters (category, risk, verification status) | P1 |
| FR-11 | Export report (PDF/JSON) | P1 |
| FR-12 | Evaluation harness producing metric tables | P0 |
| FR-13 | Add new regulation documents via CLI ingestion | P2 |

## 6. Non-functional requirements
| Area | Requirement |
|------|-------------|
| Performance | Typical 15-page contract analyzed in < 3 min on target hardware (excluding first model load) |
| Reliability | Graceful fallback if LLM API fails (cached/local model) |
| Transparency | Every displayed finding links to source text |
| Privacy | Local-model mode keeps uploaded contracts on the user's machine; cloud-LLM mode sends contract text to the provider and shows a warning. Unpaid Gemini API content may be used by Google to improve its products (human reviewers may read it), so real contracts use local mode or a billing-enabled project. Not persisted beyond session unless user exports |
| Reproducibility | Fixed seeds, pinned dependencies, documented data splits |
| Safety | Persistent "not legal advice" disclaimer; abstain rather than guess when evidence is missing |

## 7. Success metrics
See PSD §9. Product-level: % of displayed claims with Supported status; user-study (n≥5 peers) time-to-understand vs. reading raw text (optional stretch).

## 8. Release plan
| Milestone | Content |
|-----------|---------|
| M1 (wk 3) | Ingestion, segmentation, classification baseline + fine-tuned model |
| M2 (wk 5) | Summaries, regulatory retrieval, mapping |
| M3 (wk 7) | Verification loop, UI, evaluation harness |
| M4 (wk 8) | Final evaluation, report, demo |

## 9. Dependencies
CUAD dataset, HuggingFace models, regulatory texts (India Code / official gazettes), LLM (API or local), GPU for fine-tuning (Colab/Kaggle free quotas, not guaranteed).

## 10. Open questions
1. Which jurisdictions/regulations for the final demo corpus? (Assumed: India — confirm with guide.) Note: the DPDP Act 2023 and Rules 2025 commence in stages, with substantive obligations from 14 May 2027, so the corpus must record in-force dates.
2. Which LLM: free-tier API vs. local open-weight model?
3. How large a hand-labeled gold set can the team realistically build (target: 50 clause summaries, 100 retrieval queries, 200 claim labels)?
