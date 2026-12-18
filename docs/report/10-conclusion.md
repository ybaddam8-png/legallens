# 10. Conclusion and future work

<!-- Future-work items come only from ARCH § Deferred, ARCH § Classifier validation result and TODO.md. -->

## 10.1 Conclusion

LegalLens built the pieces of an evidence-grounded contract pipeline (normalisation, segmentation, clause classification, retrieval over Indian statutes, claim decomposition, NLI verification and regeneration) behind a single cached, budgeted LLM path. Each piece was evaluated against frozen, hashed inputs. The end-to-end pipeline and the user-facing components were cut.

What the evaluations show:

- Retrieval over the small regulatory corpus works well: headline Recall@5 is 0.925, against 0.165 for chance.
- The legal-bert classifier beats DeBERTa-v3 on validation but barely beats TF-IDF, and has no test score.
- The NLI verifier, used as a claim checker, misses its target: eval precision for "unsupported" is 0.284, and it flags 63 of 121 supported claims. A second verifier (MiniCheck-Flan-T5-Large) missed its pre-registered dev bar; its exploratory eval precision is 0.238, against a base rate of 0.239, and a dev-only combination of the two scorers also missed the bar. Neither verifier demonstrably beats flagging at random on precision.
- Regeneration guided by the verifier gave no measurable reduction in the rate of unsupported claims; all paired intervals include zero.

The main result is therefore negative. With this verifier, claim-level NLI checking does not yet make generated clause summaries more faithful.

<!-- src: Chapters 5, 6, 7, 8, 9; ARCH § Verifier evaluation result (F8), § V2 verifier screening and exploratory eval, § V3 combiner (dev only, Addendum 3), § Regeneration ablation result (F9) -->

## 10.2 Future work

These items are recorded in the repository as deferred or open:

- Build the end-to-end `analyze_contract` pipeline, document ingest, and the other cut components (Chapter 9.1). <!-- src: ARCH § Priorities; ARCH § Key files -->
- A held-out test score for the classifier. This needs a model whose weights are saved, which the 2026-12-18 val-only decision ruled out for this report. <!-- src: ARCH § Classifier validation result -->
- Contract-level cross-validation for the rare classes with fewer than 5 val positives. <!-- src: TODO.md -->
- Compute self-consistency kappa on the 22-row blind re-label with the repository's kappa utility, and add a second annotator. <!-- src: ARCH § Known data limitations -->
- A targeted-mutation claim set (`source="mutation"`), reported separately. <!-- src: TODO.md claim-pool line -->
- A normaliser rule that collapses long single-character runs, and stripping of repeated page legends. <!-- src: TODO.md -->
- A live evaluation mode; adding seed and context parameters to the cache key; token and requests-per-minute ceilings. <!-- src: TODO.md; AGENTS.md -->
- The DPDP and GDPR corpora, cross-reference resolution between sections, and in-force date handling (DPDP s.44(2)). <!-- src: ARCH § Deferred; TODO.md -->
