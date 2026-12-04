# AGENTS.md — llm_pruning

Short agent entrypoint; keep under 150 lines. Read `STATUS.md` once per session.
New GPU server: `docs/server_handoff.md`. First task: dense `--baseline-only` on
controlled lookup. Generated `results/` data must be rebuilt after cloning.

## Project and navigation

**This repo is a general lab** for studying LLM activations, internal organization
and compression/pruning. Each research question is one application of it; design
core code so the next question can reuse it, and keep question-specific logic in
`experiments/`, `configs/` and project docs.
Current application: main paper for **ICML 2027 or IJCAI 2027** (venue undecided),
currently composition under pruning (unconfirmed). Organization→compressibility is
secondary. Side application (ICCV 2027, binding under compression) uses only time the
main paper is blocked: `docs/projects/iccv2027.md`. UCT collaboration is on hold (not closed); Waikato streaming is
independent; partner scope not agreed. Venue facts: `docs/research_strategy.md`.

`docs/README.md` routes each question to its owning document and historical versions.
`docs/code_map.md` locates code. For research design only, use the relevant sections
of `LLM_PRUNING_AGENT_RESEARCH_SPEC.md` (§0 map); literature only for research claims.
Routine fixes do not require the spec, strategy or literature audit.

- `src/llm_pruning/`: reusable core; `experiments/` and `configs/`: project entrypoints.
- `data/`: prompt sets/imports; `results/`: ignored local artifacts. Never read wholesale.
- `docs/`: current methodology and short pointers to archived history in Git.

## Rules

1. Framework, not hypothesis: do not hard-code localization or component assumptions.
2. Reusable modules over project hacks; generalize when a second use case needs it.
   `tests/test_lab_boundaries.py` fails if `src/` imports `experiments/` or names a project.
3. Separate discovery / validation / test; never select and claim on the same split.
4. Activation ≠ causal importance ≠ compressibility. Seed/demo tests are not science.
5. Every run writes `results/<name>/manifest.json` (commit/config/model revision/seed/versions)
   and `summary.md` (≤40 lines). Never overwrite result directories.
6. Add tests for new core functionality; smoke tests use tiny random models, no downloads.
7. No large experimental runs unless explicitly asked.
8. Update `STATUS.md` at milestones; keep ≤40 lines.
9. Keep one owning document per topic; link instead of copying operational instructions.
   Preserve superseded research material in Git and index its immutable version.

## Context and commands

- Find symbols with `rg` and the code map; read targeted ranges, not whole directories.
- Do not dump CSV/JSONL/parquet/logs; use manifests, summaries or short queries.
- Scripts print ≤40 lines. Long runs: background + log; inspect at most 20 recent lines.
- One task per session; do not reread material already in context.
- Tests: `python -m pytest -q -x`. CLI: `python experiments/<script>.py --help`.
