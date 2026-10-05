# AGENTS.md — cross-tool rules (Claude Code, Antigravity, OpenCode)

Project: LegalLens, evidence-grounded contract analysis with claim-level NLI verification.
Session history lives in SESSION-LOG.md, not here.

## Before any work
- git pull. One agent per folder or git worktree; never share a working tree.
- Read ARCHITECTURE.md, TODO.md and SESSION-LOG.md first.
- After work, append to SESSION-LOG.md and name the agent that did it.

## Standards
- Python 3.11. Files <= 300 lines, functions <= 40 lines, <= 5 params, complexity <= 10.
- snake_case modules/functions, PascalCase classes, verb-first function names.
- Conventional Commits. Branches: feat/<stage>-<desc>, fix/<desc>. main stays green.
- SemVer tags: v0.1.0 (M1), v0.2.0 (M2), v0.3.0 (M3), v1.0.0 (submission).
- `make check` (ruff, mypy, import-linter, pytest, secrets) must pass before merge or tag.

## Layers
ui -> api | evaluation -> pipeline -> stages | adapters -> domain -> config | obs.
Stages import domain only and never each other. Only pipeline wires stages to adapters.
ui talks to the API over HTTP only. Do not bypass import-linter.

## LLM and model rules
- Every LLM call goes through LLMClient, the cache, and the budget guard. No direct SDK calls.
- Ceilings in config: max_calls_per_job, daily_call_budget, regeneration max 2. Exceeding halts.
- Eval runs with --replay (cache only). Never call the API from tests.
- Gemini unpaid tier: CUAD and public contracts only. Real contracts use Ollama.
- Prompts are files in configs/prompts/. Model revisions pinned in configs/models.lock.yaml.
- Read NLI labels from model.config.id2label; never hard-code indices.

## Data and secrets
- Keys only in .env (gitignored). Never print, log or commit them.
- Never log contract text. Log clause ids, hashes, offsets, counts.
- Gold sets in data/gold/ and splits in data/splits/ are frozen once thresholds are tuned.
  Do not edit them to improve a metric.

## Quality
- No fake data, stubs, placeholders or TODO comments in code. A cut feature is not built, not faked.
- Report negative results as they are.
- Persistent "guidance, not legal advice" disclaimer on every output, including advise.
- Abstain or flag when evidence is insufficient.