# LegalLens — Research and References

> **Verification status (30 Sep 2026):** the dataset, model, legal-source and Gemini facts in this project, and the venue/page details of refs 6, 12, 14, 21, 22, 24 and 25, were checked against live sources (publisher pages, arXiv, HuggingFace, official documentation) and corrected where needed. Not re-checked, and still from memory: refs 3–5, 7–11, 13, 15–20, 23, 26–27, plus the venues of refs 1–2. Confirm those on Google Scholar / arXiv before submitting.

## 1. Research landscape

### 1.1 Legal contract NLP
- **CUAD** is the standard expert-annotated contract-review benchmark: 510 commercial contracts, 41 clause categories, 13,000+ annotations (13,101 labeled clauses per the paper), framed as extractive QA. Contracts are from 25 types, sourced from SEC EDGAR, under CC BY 4.0. LegalLens converts it into clause-level multi-label classification (a deliberate reformulation; state this in the report).
- **Legal-BERT** (pre-trained on 12 GB of English legal text, with contract-specific and other sub-domain variants) is a standard encoder choice for legal classification.
- **ContractNLI** frames contract review as document-level NLI, showing NLI is applicable to contracts (about 607 contracts, mostly NDAs).
- **LegalBench** benchmarks LLM legal reasoning across many tasks.

### 1.2 Retrieval-augmented generation
- RAG grounds generation in retrieved passages, but retrieved context does not guarantee the output is faithful to it.
- **Hybrid retrieval** (sparse BM25 + dense embeddings) with rank fusion and **cross-encoder reranking** is a common, well-supported recipe for improving recall and precision.

### 1.3 Hallucination and faithfulness
- Hallucination surveys distinguish *intrinsic* (contradicts source) and *extrinsic* (unverifiable) hallucination; LegalLens targets both via NLI.
- **NLI-based factuality checking** (TRUE benchmark, SummaC, AlignScore) shows entailment models can detect unsupported summary content, with known weaknesses on long inputs (hence chunking + atomic claims).
- **Atomic-fact decomposition** (FActScore) improves granularity of verification.
- **Self-RAG / SelfCheckGPT** are related self-verification approaches; LegalLens differs by using an external NLI verifier against explicit evidence.

### 1.4 Hallucination in legal AI (motivation)
- Dahl et al. (2024) found general-purpose LLMs hallucinated between 58% (ChatGPT 4) and 88% (Llama 2) of the time on direct, verifiable questions about randomly selected US federal court cases. Magesh et al. (2025) found RAG-based commercial tools (Lexis+ AI, Westlaw AI-Assisted Research, Ask Practical Law AI) each hallucinated between 17% and 33% of the time, less than general chatbots but far from "hallucination-free". Both studies cover US legal-research queries, not contract summarization or compliance mapping, so they motivate verification layers rather than measure this task.

### 1.5 Gap addressed
Few open, reproducible pipelines combine clause classification, regulatory retrieval, conflict mapping, and claim-level NLI verification with component ablations on a modest compute budget.

## 2. Reference list

**Datasets and legal NLP**
1. Hendrycks, D., Burns, C., Chen, A., Ball, S. (2021). *CUAD: An Expert-Annotated NLP Dataset for Legal Contract Review.* NeurIPS Datasets and Benchmarks. arXiv:2103.06268.
2. Chalkidis, I., et al. (2020). *LEGAL-BERT: The Muppets straight out of Law School.* Findings of EMNLP.
3. Koreeda, Y., Manning, C. (2021). *ContractNLI: A Dataset for Document-level Natural Language Inference for Contracts.* Findings of EMNLP.
4. Guha, N., et al. (2023). *LegalBench: A Collaboratively Built Benchmark for Measuring Legal Reasoning in LLMs.* NeurIPS Datasets and Benchmarks.

**Models and retrieval**
5. Devlin, J., et al. (2019). *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding.* NAACL.
6. He, P., Liu, X., Gao, J., Chen, W. (2021). *DeBERTa: Decoding-enhanced BERT with Disentangled Attention.* ICLR 2021 (arXiv:2006.03654). DeBERTaV3: He, P., Gao, J., Chen, W. (2023). *DeBERTaV3: Improving DeBERTa using ELECTRA-Style Pre-Training with Gradient-Disentangled Embedding Sharing.* ICLR 2023 (arXiv:2111.09543).
7. Lewis, P., et al. (2020). *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.* NeurIPS.
8. Karpukhin, V., et al. (2020). *Dense Passage Retrieval for Open-Domain Question Answering.* EMNLP.
9. Robertson, S., Zaragoza, H. (2009). *The Probabilistic Relevance Framework: BM25 and Beyond.* Foundations and Trends in IR.
10. Cormack, G., Clarke, C., Buettcher, S. (2009). *Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods.* SIGIR.
11. Reimers, N., Gurevych, I. (2019). *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks.* EMNLP.
12. Xiao, S., Liu, Z., Zhang, P., Muennighoff, N., Lian, D., Nie, J.-Y. (2024). *C-Pack: Packed Resources For General Chinese Embeddings* (BGE models). SIGIR 2024, pp. 641–649 (arXiv:2309.07597).
13. Nogueira, R., Cho, K. (2019). *Passage Re-ranking with BERT.* arXiv.
14. Johnson, J., Douze, M., Jégou, H. (2021). *Billion-scale similarity search with GPUs* (FAISS). IEEE Trans. Big Data 7(3):535–547. doi:10.1109/TBDATA.2019.2921572.

**NLI and faithfulness**
15. Williams, A., Nangia, N., Bowman, S. (2018). *A Broad-Coverage Challenge Corpus for Sentence Understanding through Inference* (MultiNLI). NAACL.
16. Honovich, O., et al. (2022). *TRUE: Re-evaluating Factual Consistency Evaluation.* NAACL.
17. Laban, P., et al. (2022). *SummaC: Re-Visiting NLI-based Models for Inconsistency Detection in Summarization.* TACL.
18. Zha, Y., et al. (2023). *AlignScore: Evaluating Factual Consistency with a Unified Alignment Function.* ACL.
19. Min, S., et al. (2023). *FActScore: Fine-grained Atomic Evaluation of Factual Precision in Long Form Text Generation.* EMNLP.
20. Ji, Z., et al. (2023). *Survey of Hallucination in Natural Language Generation.* ACM Computing Surveys.

**Legal hallucination**
21. Dahl, M., Magesh, V., Suzgun, M., Ho, D. E. (2024). *Large Legal Fictions: Profiling Legal Hallucinations in Large Language Models.* Journal of Legal Analysis 16(1):64–93. doi:10.1093/jla/laae003.
22. Magesh, V., Surani, F., Dahl, M., Suzgun, M., Manning, C. D., Ho, D. E. (2025). *Hallucination-Free? Assessing the Reliability of Leading AI Legal Research Tools.* Journal of Empirical Legal Studies 22(2):216–242 (preprint arXiv:2405.20362, 2024).

**Related self-verification and RAG evaluation**
23. Asai, A., et al. (2023). *Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection.* ICLR 2024.
24. Manakul, P., Liusie, A., Gales, M. (2023). *SelfCheckGPT: Zero-Resource Black-Box Hallucination Detection for Generative Large Language Models.* EMNLP 2023, pp. 9004–9017.
25. Es, S., James, J., Espinosa Anke, L., Schockaert, S. (2024). *RAGAs: Automated Evaluation of Retrieval Augmented Generation.* EACL 2024 System Demonstrations, pp. 150–158 (preprint arXiv:2309.15217, 2023).

**Evaluation metrics**
26. Lin, C.-Y. (2004). *ROUGE: A Package for Automatic Evaluation of Summaries.* ACL Workshop.
27. Zhang, T., et al. (2020). *BERTScore: Evaluating Text Generation with BERT.* ICLR.

## 3. Legal sources (regulatory corpus, assumed India)
- The Indian Contract Act, 1872 — India Code (indiacode.nic.in)
- The Information Technology Act, 2000 — India Code, and the IT (Reasonable Security Practices and Procedures and Sensitive Personal Data or Information) Rules, 2011, which continue to govern privacy until the DPDP provisions take effect
- The Digital Personal Data Protection Act, 2023 and the Digital Personal Data Protection Rules, 2025 — India Code / MeitY (Rules notified November 2025; commencement in stages on 14 Nov 2025, 14 Nov 2026 and 14 May 2027, with substantive obligations from 14 May 2027; confirm against the Gazette)
- (Optional) GDPR, Regulation (EU) 2016/679 — EUR-Lex

## 4. Suggested experiments (for the report)
1. Classification: TF-IDF+LR vs BERT vs Legal-BERT vs DeBERTa-v3.
2. Retrieval: BM25 / dense / hybrid / hybrid+rerank.
3. Summaries: unconstrained vs constrained prompt.
4. Verification: no verifier vs verifier flag-only vs verifier+regeneration.
5. Verifier threshold sweep (precision/recall of "Unsupported").
6. Error analysis: negation, cross-references ("subject to Section 5"), numbers, defined terms.

## 5. Known limitations to state upfront
- CUAD→classification is a reformulation of an extractive-QA dataset; numbers are not comparable to published CUAD leaderboards.
- CUAD contracts are U.S. SEC EDGAR filings that its authors call more complicated and heavily negotiated than the general population of contracts; expect a gap on SME-style contracts.
- CUAD annotations are noisy in places (indirect party mentions, partly or fully redacted spans); the LexGLUE authors excluded CUAD for this reason and because model F1 was very low.
- NLI verifiers are imperfect, so "Supported" means "entailed per model," not "legally correct."
- Small hand-labeled gold sets give wide confidence intervals; report them.
