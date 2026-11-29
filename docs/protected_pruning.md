# Component-protected pruning

Owner of the protected-Wanda contract. Code: `src/llm_pruning/wanda.py`
(`ProtectedLines`, `protected_wanda_selection`, `WandaPruning.apply(..., protected=)`)
and `src/llm_pruning/protected_pruning.py`. Tests: `tests/test_protected_pruning.py`.
Generic lab tool: it does not choose what to protect and encodes no hypothesis.

## Question it answers

At a fixed pruning budget, does sparing selected components (attention heads,
MLP groups) preserve a behavior better than plain Wanda and better than sparing
random, matched components? Selection must come from discovery data only.

## Component → weights

| Component | Protected weights |
|---|---|
| Query head h | `q_proj` output rows and `o_proj` input columns of h; with `shared_kv="protect"` (default) also `k_proj`/`v_proj` rows of its GQA key/value head |
| MLP group g | `gate_proj`/`up_proj` output rows and `down_proj` input columns of g |

Biases, norms and embeddings are never pruned by Wanda. With GQA, protecting one
query head also spares the key/value weights shared with other heads; footprints
report the actual protected element counts per condition.

## Budget matching

Each projection matrix loses exactly as many weights as plain Wanda would remove
there (`out_rows × floor(in_columns × sparsity)`), so per-layer and model-level
nonzero counts are identical. Each row first loses its row budget from unprotected
entries (plain Wanda ranking). A shortfall from protected entries is removed from
the lowest remaining `|W|·‖X‖` scores of the same matrix (row-major ties). A
protection leaving too few unprotected weights fails before any mutation.
An empty mapping reproduces plain Wanda exactly. The report records protected and
reallocated elements per projection.

## Controls

`protection_conditions` returns `baseline` (no protection), `selected`, and
disjoint controls from the causal mask sampler: `random` (same kinds) and
`layer_cost_matched` (same kinds, layers and channel cost). Compare selected
against controls on held-out data at the same budget and calibration.

## Limits

Masks remain dense zeros (no memory/speed gain). Same architectures as Wanda:
full-attention Llama/Qwen2 on one device. The reallocation step sorts a whole
matrix, so its temporary memory scales with the largest projection. Matching
protection *cost* does not make the comparison a matched *selection* procedure;
target-informed calibration of plain Wanda is a separate, required baseline.
No runner integrates this yet; offline tests only.
