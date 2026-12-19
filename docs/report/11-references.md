# 11. References

<!-- Literature: copied from docs/spec/05_Research_and_References.md §2, keeping its numbering; the [n] citations in Chapter 2 use these numbers. Never add a reference that is not in that file. Gap marks in square brackets record what the source file lacks or has not verified (its verification note, 30 Sep 2026); they are cleared in a later verification pass. Other sections list only items that exist in the repository. -->

## Literature

1. Hendrycks, D., Burns, C., Chen, A., Ball, S. (2021). *CUAD: An Expert-Annotated NLP Dataset for Legal Contract Review.* NeurIPS Datasets and Benchmarks. arXiv:2103.06268. [venue not verified]
2. Chalkidis, I., et al. (2020). *LEGAL-BERT: The Muppets straight out of Law School.* Findings of EMNLP. [author list incomplete in source] [venue not verified]
3. Koreeda, Y., Manning, C. (2021). *ContractNLI: A Dataset for Document-level Natural Language Inference for Contracts.* Findings of EMNLP. [not verified in source]
4. Guha, N., et al. (2023). *LegalBench: A Collaboratively Built Benchmark for Measuring Legal Reasoning in LLMs.* NeurIPS Datasets and Benchmarks. [author list incomplete in source] [not verified in source]
5. Devlin, J., et al. (2019). *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding.* NAACL. [author list incomplete in source] [not verified in source]
6. He, P., Liu, X., Gao, J., Chen, W. (2021). *DeBERTa: Decoding-enhanced BERT with Disentangled Attention.* ICLR 2021 (arXiv:2006.03654). DeBERTaV3: He, P., Gao, J., Chen, W. (2023). *DeBERTaV3: Improving DeBERTa using ELECTRA-Style Pre-Training with Gradient-Disentangled Embedding Sharing.* ICLR 2023 (arXiv:2111.09543).
7. Lewis, P., et al. (2020). *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.* NeurIPS. [author list incomplete in source] [not verified in source]
8. Karpukhin, V., et al. (2020). *Dense Passage Retrieval for Open-Domain Question Answering.* EMNLP. [author list incomplete in source] [not verified in source]
9. Robertson, S., Zaragoza, H. (2009). *The Probabilistic Relevance Framework: BM25 and Beyond.* Foundations and Trends in IR. [not verified in source]
10. Cormack, G., Clarke, C., Buettcher, S. (2009). *Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods.* SIGIR. [not verified in source]
11. Reimers, N., Gurevych, I. (2019). *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks.* EMNLP. [not verified in source]
12. Xiao, S., Liu, Z., Zhang, P., Muennighoff, N., Lian, D., Nie, J.-Y. (2024). *C-Pack: Packed Resources For General Chinese Embeddings* (BGE models). SIGIR 2024, pp. 641–649 (arXiv:2309.07597).
13. Nogueira, R., Cho, K. (2019). *Passage Re-ranking with BERT.* arXiv. [arXiv identifier not given in source] [not verified in source]
14. Johnson, J., Douze, M., Jégou, H. (2021). *Billion-scale similarity search with GPUs* (FAISS). IEEE Trans. Big Data 7(3):535–547. doi:10.1109/TBDATA.2019.2921572.
15. Williams, A., Nangia, N., Bowman, S. (2018). *A Broad-Coverage Challenge Corpus for Sentence Understanding through Inference* (MultiNLI). NAACL. [not verified in source]
16. Honovich, O., et al. (2022). *TRUE: Re-evaluating Factual Consistency Evaluation.* NAACL. [author list incomplete in source] [not verified in source]
17. Laban, P., et al. (2022). *SummaC: Re-Visiting NLI-based Models for Inconsistency Detection in Summarization.* TACL. [author list incomplete in source] [not verified in source]
18. Zha, Y., et al. (2023). *AlignScore: Evaluating Factual Consistency with a Unified Alignment Function.* ACL. [author list incomplete in source] [not verified in source]
19. Min, S., et al. (2023). *FActScore: Fine-grained Atomic Evaluation of Factual Precision in Long Form Text Generation.* EMNLP. [author list incomplete in source] [not verified in source]
20. Ji, Z., et al. (2023). *Survey of Hallucination in Natural Language Generation.* ACM Computing Surveys. [author list incomplete in source] [not verified in source]
21. Dahl, M., Magesh, V., Suzgun, M., Ho, D. E. (2024). *Large Legal Fictions: Profiling Legal Hallucinations in Large Language Models.* Journal of Legal Analysis 16(1):64–93. doi:10.1093/jla/laae003.
22. Magesh, V., Surani, F., Dahl, M., Suzgun, M., Manning, C. D., Ho, D. E. (2025). *Hallucination-Free? Assessing the Reliability of Leading AI Legal Research Tools.* Journal of Empirical Legal Studies 22(2):216–242 (preprint arXiv:2405.20362, 2024).
23. Asai, A., et al. (2023). *Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection.* ICLR 2024. [author list incomplete in source] [not verified in source]
24. Manakul, P., Liusie, A., Gales, M. (2023). *SelfCheckGPT: Zero-Resource Black-Box Hallucination Detection for Generative Large Language Models.* EMNLP 2023, pp. 9004–9017.
25. Es, S., James, J., Espinosa Anke, L., Schockaert, S. (2024). *RAGAs: Automated Evaluation of Retrieval Augmented Generation.* EACL 2024 System Demonstrations, pp. 150–158 (preprint arXiv:2309.15217, 2023).
26. Lin, C.-Y. (2004). *ROUGE: A Package for Automatic Evaluation of Summaries.* ACL Workshop. [workshop name not given in source] [not verified in source]
27. Zhang, T., et al. (2020). *BERTScore: Evaluating Text Generation with BERT.* ICLR. [author list incomplete in source] [not verified in source]

## Datasets

- CUAD, Hugging Face dataset `theatticusproject/cuad-qa`, parquet revision `d9c4ee0250ae2eb97bdb5b50773ab14ea62d0631` (`refs/convert/parquet`). <!-- src: SESSION-LOG 2026-10-05 -->

## Models (pinned revisions)

<!-- src: configs/models.lock.yaml; ARCH § Classifier validation result; ARCH § Config -->

- nlpaueb/legal-bert-base-uncased, `15b570cbf88259610b082a167dacc190124f60f6`
- microsoft/deberta-v3-base, `8ccc9b6f36199bec6961081d44eb72fb3f7353f3`
- MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli, `6f5cf0a2b59cabb106aca4c287eed12e357e90eb`
- BAAI/bge-small-en-v1.5, `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`
- BAAI/bge-reranker-base, `2cfc18c9415c912f9d8155881c133215df768a70`
- qwen2.5:3b via Ollama, digest `357c53fb659c5076de1d65ccb0b397446227b71a42be9d1603d46168015c9e4b`
- Gemini `models/gemini-2.5-flash`, fallback `models/gemini-2.5-flash-lite`

## Primary legal sources

<!-- src: data/regs/SOURCES.md. Copy the URLs and the "date text copied" column from that file verbatim when finalising; the IT Act page URL is marked "not verified" there. -->

- The Indian Contract Act, 1872. India Code.
- The Information Technology Act, 2000 (ss. 10A, 43A, 72A). India Code consolidated text, file A2000-21.pdf.
- Information Technology (Reasonable security practices and procedures and sensitive personal data or information) Rules, 2011 (rules 3-8).

## Software

- Python 3.11 and the pinned packages in requirements.lock (FastAPI, HF Transformers, FAISS, rank_bm25, and others). <!-- src: requirements.lock; ARCH § Stack -->
