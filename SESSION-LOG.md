# Session log
Newest first. Every entry names the agent.

## 2026-10-05 — Claude (chat strategist) + Yashwanth
- Brief and architecture agreed. Scope: OCR and legal-guidance (advise) stages kept, both P1.
- Skeleton created, gates pass (ruff, mypy, import-linter, pytest, secrets), pushed as v0.0.0.
- Decisions: Indian Contract Act core + IT Act s.43A corpus; fine-tune on Kaggle; Gemini free tier on public data only; one annotator (Yashwanth) plus a 60-claim double-label subset.
