# Composition benchmark design — 13 Oct 2026

This is the current dataset design. The earlier station-count/affine sets are
engineering exercises; fixing their obvious shortcuts did not establish a sound
research benchmark. Implemented code: `experiments/icml2027/controlled_composition.py`.
Statistics: [validation plan](composition_validation_plan.md). Novelty:
[focused review](composition_novelty_review_2026-10-13.md).

## Question and admissible conclusions

Does pruning damage connected use of two available skills beyond constituent
damage, and can discovery-selected support protect that use at matched cost?
The initial dataset must distinguish this from hard arithmetic, context removal,
formatting failures, position/name shortcuts and extra staged computation.

Controlled context tasks let us perturb facts with known consequences. They
measure information use and task execution, not the storage of world knowledge
inside weights. Behavioral dependence on two facts does not prove that the model
uses two distinct neural modules or a particular sequential internal algorithm.
The initial benchmark is a measurement instrument, not the proposed paper's novelty.

## Two task families, evaluated separately

| Family | A | B with supplied correct intermediate | Composition | Purpose |
|---|---|---|---|---|
| `lookup_lookup`, primary | Entity → numeric code | Code → numeric value | Entity → code → value | Connected retrieval without arithmetic difficulty. |
| `lookup_add`, secondary | Entity → numeric count | Add one supplied constant to count | Retrieve count, then add | Checks whether the observation extends beyond two retrievals. |

Each reference context contains four plausible entities; the lookup family also
contains four code/value mappings. Keys and values are distinct within their
respective tables, mapping order is shuffled independently, and a mapped value
does not equal its own key. Names are fictional and have equal character length.
Intermediate and final answers are two-digit integers; addition has one operation,
not the earlier multiply-and-add bundle. Carry cases are recorded explicitly.

All A/B/composed/oracle variants within an episode receive the **same full evidence**.
B does not silently lose distractors or the retrieval context. The questions
differ, so exact tokenizer length is not equal by construction. Check query length
and tokenization under the pinned model; do not claim this controls every difficulty
or positional effect. Staged B uses its actual A output with that episode's evidence.
Oracle supplies the correct intermediate; both controls remain diagnostic and
have extra information/computation compared with direct composition.

Example from lookup validation: an entity has code 41, and code 41 has value 78.
A should return 41; B with code 41 and composition should return 78. Swapping
that entity's code with another entity's code 32 changes composition's answer to
75, while preserving the second-stage table. Swapping two other entities' codes
must leave 78 unchanged. In the addition family, count 35 plus 3 gives 38;
changing the relevant count to 51 gives 54.

## Probe block: observable predictions before any neural interpretation

Every independent source group contains five linked episodes:

| Role | Intervention on the input | Required outcome |
|---|---|---|
| Reference | Original facts and query | Correct A, B and composition. |
| Changed target | Swap queried entity's intermediate with another entity's | A and final answer change to their new gold values. |
| Changed distractor | Swap values of two unqueried entities | Correct outputs remain unchanged. |
| Reordered | Rotate evidence rows without changing facts | Correct outputs remain unchanged. |
| Renamed | Bijectively rename every entity, including the query | Correct outputs remain unchanged. |

The target intervention preserves the multiset of facts' numeric values and the
second-stage rule, reducing crude digit/count confounds. Correctness of both
reference and probe is the principal paired diagnostic: a constant wrong answer
can be invariant but does not pass. Also report the valid-pair count and prediction
change rate; exclude no cases from accuracy because the model failed a probe.
These are input counterfactuals, not causal evidence about a neural component.

Reference target positions are counterbalanced across four rows. Both sentence
and table layouts include every position; layout is not tied to position parity.
The two layouts are a robustness comparison, not a held-out-template experiment:
both appear on discovery/validation/test. New templates and composition families
must be reserved separately for a transfer claim.

## Truth, splits and primary estimates

An independent symbolic executor produces and rechecks every gold answer.
Preflight verifies canonical questions, exact shared evidence, distinct functional
keys/values, all probe roles and their intended transformations. Imported real
facts need their own evidence/source/license audit; they are not silently converted
into this controlled benchmark.

Each split and source-group index has a separate deterministic RNG. Increasing
`groups_per_split` preserves existing IDs, facts, prompts and split assignments.
Namespace, seed, family and context size form the population identity. A new
namespace identifies a fresh generated population; it does not certify independence
of externally imported aliases. Retain/audit all previous discovery/validation use
before constructing the eventual confirmation dataset.

All role episodes and all variants stay in one source group. A group cap retains
complete blocks; an episode cap that cuts a block is rejected. **Primary estimates
use reference episodes only.** Probe roles receive separate paired readouts and
source-group bootstrap intervals. Five correlated copies are not five independent
examples. Families are not pooled, and calibration uses discovery reference
A/B/composed prompts only, with no oracle/probe/output-target calibration.

## What was checked locally

Built each family with 128 independent groups per split: 640 role episodes per
split, 7680 static records per family. The current screen selects eight whole groups
(40 role episodes), but its primary estimate contains only eight reference cases.
That is a runtime/competence check, with less precision than the older 32-reference
screen; expand validation before interpreting a pruning effect.

Reviewed 16 reference cases across both families, both layouts and all four target
positions. All gold/probe contracts are checked across the complete generated
datasets; tests verify changing relevant facts, invariant irrelevant edits, intact
blocks, no probe calibration, safe expansion and runner/weight restoration.
Lookup-add validation has 56 no-carry and 72 carry reference cases. This is a
documented distribution, not an assertion that both strata are equally difficult.

Token audit (2026-11-29, tokenizer/config only, no weights): Qwen2.5-7B-Instruct at
`a09a35458c702b33eeacc393d103063234e8bc28` has the same tokenizer and chat template
(sha256 `e360e6f6…`, `cd8e9439…`) as the 3B pilot. With `tokenizer_chat_v1`, all
9600 static+staged prompts per family are 148–194 tokens (lookup) or 112–156 (add),
far below the 32768 context; all answers are two single-digit tokens with 0 boundary
failures; discovery calibration pools exceed the 4096-token budget (≥18k composed).
Tool: `experiments/icml2027/audit_composition_tokens.py`. Pretrained competence remains pending.
Tests use tiny random models and verify implementation only. Neither automatic
contracts nor this review can certify that the tasks elicit the intended computation
in a pretrained model.

## Difficulty knobs (2026-11-29)

The easy family alone cannot separate "composition is robust" from "the task is too
easy". Two generator knobs keep the two-stage contract, controls and probes unchanged:

| Knob | Range | What it adds |
|---|---|---|
| `items` | 4–16 (v1: 4) | More confusable entities and second-stage rows; names stay equal-length. |
| `filler` | 0–48 (v1: 0) | Irrelevant "Unit-… weighs N kilograms" facts between the two tables. |

Filler numbers never equal a task code, count or value (no numeric lure), filler is
identical across a probe block, and the renamed probe renames task entities only.
A filler level reuses the base case of `filler=0`, and level k is a prefix of k+1,
so levels are paired on the same facts; the group ID gains a `.fillerK` suffix.
Defaults reproduce the v1 bytes exactly (tested). Balanced target positions and
layouts need `groups_per_split` divisible by `2 × items`.

Token audit, Qwen2.5-7B, `items=16, filler=48`: 1138–1579 prompt tokens (lookup),
1109–1421 (add); answers still two digit tokens with 0 boundary failures.

Difficulty sweep calibration: `calibration_dataset_path` (2026-12-05) fixes calibration on
the v1 discovery split, so masks do not change with difficulty. A 4096-token budget
covers only about three long prompts if calibrating on a long-context level instead. Depth above two steps
is not implemented: it needs a K-stage linked contract (staged chain, Z definition)
rather than another generator option. Higher difficulty is not validated on any model.

## First dense result and question wording (2026-12-02)

Qwen2.5-3B (local pilot), validation, 128 reference groups, `plain_v1`: A .95,
B .97, staged .95, oracle .96, composed .73 (rows 34% wrong, sentences 14%).
Composed errors mostly return the intermediate code (111/155); A errors overshoot
to the value. The gate fails; no pruning was run. A dense composed-vs-staged gap
is itself a reportable property of a model, separate from pruning damage.

Generator option `question_style` (wording only; same cases, gold and layout;
group ID gains a style suffix; default `plain_v1` keeps v1 bytes):
`answer_cue_v1` appends an answer-type cue, e.g. "Answer with the value, not the
code." Composed and B/staged share one cue, so staged-vs-composed stays matched.
Validation has been seen, so styles are compared on discovery only (dense only;
the screen refuses pruned evaluation on discovery); validation then confirms the
chosen style once. Discovery result (3B, 128 groups): composed .76 plain vs .79
cued (paired discordant 4 vs 8), staged .97 vs .98, intermediate-code errors 21 vs
15 of 31/27. The cue does not close the gap, so wording is not the main cause.
Plan: 7B on the server (both styles, discovery first); report the dense gap per
model and style alongside any pruning result.

## Acceptance gate and later factual track

On discovery/validation, first run the dense model: start with eight groups, then
all available 128 reference groups. Require adequate A/B/composed competence
(candidate .90 on each), low malformed rates and correct target-change/invariance
behavior; inspect each layout, target position and carry stratum. A pooled average
can hide an unusable subgroup. Choose exact gate thresholds before examining test.
The .90 config flag is only a point-estimate screening aid, not certification.

If dense behavior fails the probes, revise elicitation/data or change model before
running the pruning grid. If a pruned effect appears, check its dependence on layout,
length, context size and constituents, then test neural interventions and matched
selectors. Absence of an effect on this easy family is not evidence that all skill
composition is robust. More difficult tasks must preserve the same identification
controls rather than merely add longer calculations.

For stored factual knowledge, a separate closed-book track (SOCRATES primary,
MuSiQue for grounded transfer) is designed in `factual_composition_design.md`;
nothing is downloaded or imported yet.

Methodological basis: [MuSiQue](https://aclanthology.org/2022.tacl-1.31/), §3–4,
requires dependence between connected steps and tests shortcut risks;
[SOCRATES](https://aclanthology.org/2025.findings-acl.205/), introduction/shortcut
discussion, motivates separate factual/composition evaluation and co-occurrence
controls. [Min et al.](https://aclanthology.org/P19-1416/), abstract-only check,
warns that compositional questions can admit single-hop solutions. We adopt these
design lessons; our small generated task is not a new version or reproduction of
those benchmarks. Full corpus/empirical checks of the proposed imports remain open.
