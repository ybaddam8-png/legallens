# 11. References

<!-- Only items that exist in the repository are listed. Literature references: GAP until the list is copied into docs/spec/. Never add a reference that is not in that list. -->

## Literature

**GAP: pending the reference list in docs/spec/.**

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
