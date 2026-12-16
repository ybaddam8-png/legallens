# Smoke seed (claims)

`claims.jsonl`: 10 claims, smoke eval only. Not part of the 200-claim gold set, never counted in metrics.

- Source: CUAD v1 (Atticus Project, CC BY 4.0), HF `theatticusproject/cuad-qa`, parquet revision
  `d9c4ee0250ae2eb97bdb5b50773ab14ea62d0631`, train split. Clause text is verbatim; `clause_span_raw`
  is a char offset into the raw CUAD context (not canonical-normalizer offsets).
- 3 contracts (`contract_id` = CUAD title).
- Labels by construction: `supported` = paraphrase of the clause; `unsupported` = a supported paraphrase
  with one altered number, duration, party swap, or negation (`mutation`, plus `altered_token` for
  number/duration).
- Schema: `../schema/claims.schema.json`.
