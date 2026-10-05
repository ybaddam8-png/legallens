# AGENTS.md — cross-tool rules (Claude Code, Antigravity, OpenCode)

Project: LegalLens, evidence-grounded contract analysis with claim-level NLI verification.
Session history lives in SESSION-LOG.md, not here.

## Before any work
- git pull. One agent per folder or git worktree; never share a working tree.
- Read ARCHITECTURE.md, TODO.md and SESSION-LOG.md first.
- After work, append to SESSION-LOG.md (name the agent) and update TODO.md. In this repo, "end session" means exactly that; AGENTS.md stays rules-only.

## Standards
- Python 3.11. Files <= 300 lines, functions <= 40 statements, <= 5 params, complexity <= 10 (ruff).
- snake_case modules/functions, PascalCase classes, verb-first function names (review-only, not linted).
- No TODO/FIXME comments in code (ruff `FIX`). Error classes end in `Error`.
- Conventional Commits. Branches: feat/<stage>-<desc>, fix/<desc>. main stays green.
- SemVer tags: v0.1.0 (M1), v0.2.0 (M2), v0.3.0 (M3), v1.0.0 (submission).
- `make check` (ruff, mypy, import-linter, pytest, secrets) must pass before merge or tag.

## Layers
ui -> api | evaluation -> pipeline -> stages | adapters -> domain -> config | obs.
Stages import domain only and never each other. Only pipeline wires stages to adapters.
ui talks to the API over HTTP only. Do not bypass import-linter.
evaluation sits above adapters and may construct them (replay LLM stack); pipeline wires stages to adapters for analyze_contract.
obs and config are siblings: obs takes plain arguments, never imports config.

## LLM and model rules
- Every LLM call goes through LLMClient, the cache, and the budget guard. No direct SDK calls.
- Ceilings in config: max_calls_per_job, daily_call_budget, regeneration max 2. Exceeding halts.
- Eval runs with --replay (cache only). Never call the API from tests. Live eval mode is not built.
- Replay = cache only: a miss raises CacheMissError, never falls back to the network.
- Cache key = sha256 of canonical JSON {prompt, model, params}; prompt files are expanded before keying,
  so editing a prompt is a new key. Cache files are local, gitignored, may hold contract text.
- Budget: only live calls are charged (cache hits and replay cost 0). per-job count in memory, daily count
  in SQLite per UTC day. Charge happens before the call; over a ceiling raises BudgetExceededError and halts.
  Ceilings are call counts only; token and requests-per-minute ceilings are deferred.
- Config precedence: init args > LEGALLENS_* env > .env > configs/default.yaml. Defaults live in YAML only.
- Gemini unpaid tier: CUAD and public contracts only. Real contracts use Ollama.
- Prompts are files in configs/prompts/. Model revisions pinned in configs/models.lock.yaml.
- Read NLI labels from model.config.id2label; never hard-code indices.

## Data and secrets
- Keys only in .env (gitignored). Never print, log or commit them.
- Never log contract text. Log clause ids, hashes, offsets, counts. obs/logging.py digests text keys,
  strings > 80 chars and any string containing whitespace; domain text fields use repr=False.
- Gold sets in data/gold/ and splits in data/splits/ are frozen once thresholds are tuned.
  Do not edit them to improve a metric. Freeze = record each file's sha256 in SESSION-LOG.md.
- Hand-labeled gold sets (JSON Schema in data/gold/schema/): claims, summaries, retrieval_queries,
  conflict_pairs. Clause-type labels come from CUAD, not hand gold.
- data/gold/seed/ is smoke-only: never in metrics, never in the 240-claim gold set.
- Span fields named *_span_raw are char offsets into raw source text, not canonical-normalizer offsets.
- Test split and gold test claims are read only for the final report; tune on dev.

## Quality
- No fake data, stubs, placeholders or TODO comments in code. A cut feature is not built, not faked.
- Report negative results as they are.
- Persistent "guidance, not legal advice" disclaimer on every output, including advise. The result
  schema carries `disclaimer` and `schema_version`; verdict labels include `abstain`.
- Abstain or flag when evidence is insufficient.
- Priority: P0 core pipeline; P1 advise and OCR; cut-first order is advise/OCR, UI/export, extra encoders, conflict mapping.