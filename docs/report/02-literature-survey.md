# 2. Literature survey

<!-- Source: docs/spec/05_Research_and_References.md (§1 for what each work is about or found, §2 for the reference list, §5 for limitations). Reference numbers [n] follow that file's §2 numbering and match Chapter 11. A work is cited only for what that file says about it. Project results are from Chapters 5 to 8 (ARCH = ARCHITECTURE.md). -->

## 2.1 Motivation: hallucination in legal AI

Hallucination surveys distinguish intrinsic hallucination, where output contradicts the source, from extrinsic hallucination, where output cannot be verified against it [20]. In legal research, Dahl et al. found general-purpose LLMs hallucinated between 58% (ChatGPT 4) and 88% (Llama 2) of the time on direct, verifiable questions about randomly selected US federal court cases [21]. Magesh et al. found that RAG-based commercial tools (Lexis+ AI, Westlaw AI-Assisted Research, Ask Practical Law AI) each hallucinated between 17% and 33% of the time: less than general chatbots, but not "hallucination-free" [22]. Both studies cover US legal-research queries, not contract summarisation, so they motivate a verification layer rather than measure this task. <!-- src: spec 05 §1.3, §1.4 -->

In this project, the verifier built for that purpose was weak: on the eval claims its precision for "unsupported" was 0.284, and the confidence interval contains the 0.239 base rate (Chapter 7).

## 2.2 Contract clause classification and the CUAD dataset

CUAD is an expert-annotated contract-review benchmark: 510 commercial contracts of 25 types from SEC EDGAR, 41 clause categories and 13,101 labelled clauses, framed as extractive question answering and released under CC BY 4.0 [1]. Its contracts are U.S. filings that its authors describe as more complicated and heavily negotiated than contracts in general, and its annotations are noisy in places. LEGAL-BERT is pre-trained on 12 GB of English legal text, with contract-specific and other sub-domain variants, and is a standard encoder choice for legal classification [2]. It builds on BERT [5]; DeBERTa and DeBERTaV3 are later encoder architectures [6]. LegalBench benchmarks the legal reasoning of LLMs across many tasks [4]. <!-- src: spec 05 §1.1, §5 -->

This project reformulated CUAD as clause-level multi-label classification, so its numbers are not comparable to published CUAD results; on validation only, with thresholds tuned on the scored split, legal-bert beat a TF-IDF baseline by 0.028 macro-F1, below the 0.03 decision margin (Chapter 5).

## 2.3 Lexical, dense and hybrid retrieval with reranking

Retrieval-augmented generation grounds generation in retrieved passages [7], but retrieved context does not guarantee that the output is faithful to it. Sparse retrieval with BM25 [9] and dense retrieval with learned embeddings [8, 11] can be combined by rank fusion [10] and followed by cross-encoder re-ranking [13]; this hybrid recipe is common. This project's dense arm uses a BGE embedding model [12] with a FAISS index [14]. RAGAs is about automated evaluation of RAG systems [25]; it was not used here. <!-- src: spec 05 §1.2, §2 -->

On 60 author-written queries over a 35-chunk corpus, the hybrid-plus-rerank arm had a headline Recall@5 of 0.925, and three of its four paired Recall@5 intervals against the other arms include zero (Chapter 6).

## 2.4 NLI-based claim verification

MultiNLI is a broad-coverage corpus for natural language inference [15]. ContractNLI frames contract review as document-level NLI over about 607 contracts, mostly NDAs, which shows that NLI is applicable to contracts [3]. This project's first verifier is a DeBERTa-v3 model [6] fine-tuned for NLI. Atomic-fact decomposition, as in FActScore, breaks long-form output into atomic facts that are checked one at a time [19]; this project's claim decomposition follows the same idea. <!-- src: spec 05 §1.1, §1.3, §2 -->

The verifier was weak: on the eval claims neither the first verifier nor a second scorer (Chapter 7) demonstrably beats flagging claims at random on precision for "unsupported".

## 2.5 Factual consistency of generated text

NLI-based factuality checking (the TRUE benchmark [16], SummaC [17], AlignScore [18]) shows that entailment models can detect unsupported content in summaries, with known weaknesses on long inputs. This is the reason for checking short atomic claims against windows of clause text rather than whole summaries against whole contracts. An NLI verifier is imperfect, so "supported" means entailed according to the model, not legally correct. <!-- src: spec 05 §1.3, §5 -->

On dev, the first verifier's raw scores separated supported from unsupported claims with an AUC-ROC of only 0.588 (Chapter 7).

## 2.6 Self-verification and regeneration

Self-RAG [23] and SelfCheckGPT [24] are related self-verification approaches. This project differs by using an external NLI verifier against explicit evidence: flagged claims trigger regeneration of the summary from the clause. <!-- src: spec 05 §1.3 -->

Measured against human labels, regeneration gave no measurable reduction in unsupported claims reaching the reader; every paired interval includes zero (Chapter 8).

## 2.7 Summary evaluation metrics

ROUGE [26] and BERTScore [27] are metrics for evaluating generated summaries against references. <!-- src: spec 05 §2 -->

Neither was computed in this project; summaries were judged only through hand-labelled atomic claims (Chapters 7 and 8).

## 2.8 Positioning of this work

Few open, reproducible pipelines combine clause classification, regulatory retrieval, conflict mapping and claim-level NLI verification with component ablations on a modest compute budget. <!-- src: spec 05 §1.5 --> This project set out to build such a pipeline. It built clause classification, hybrid retrieval, claim-level verification and a regeneration ablation, each evaluated separately; conflict mapping and the end-to-end pipeline were cut (Chapter 3.5). It does not reproduce or extend any cited work. Its measured results are that the verifier was weak and that regeneration gave no measurable reduction in unsupported claims.
