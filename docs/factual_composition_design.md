# Factual composition track — design (stage 0), 29 Nov 2026

Status (2026-12-10): data downloaded and imported (§9); generic alias-set answers and
fill-in-the-blank policies exist; no model run yet. This is a second application of the
same lab tools; the controlled context benchmark (`composition_benchmark_design.md`)
stays the primary instrument.

## 1. Question

Controlled tasks measure use of facts *supplied in context*. Pruning is reported to
hurt knowledge-intensive behavior early, so we also ask: does pruning damage
**closed-book** composition of two facts stored in the weights beyond the damage to
each fact alone (same Z = composed damage − staged damage)? A contrast between the
two tracks (context-supplied vs parametric) is the scientific payoff; either track
alone is a narrower claim. Behavioral results still do not identify a mechanism.

## 2. Sources checked (pages read 2026-11-29; files not downloaded)

| | SOCRATES (primary candidate) | MuSiQue (later, grounded transfer) |
|---|---|---|
| Paper | [Yang et al., Findings ACL 2025](https://aclanthology.org/2025.findings-acl.205/) | [Trivedi et al., TACL 2022](https://aclanthology.org/2022.tacl-1.31/) |
| Location | HF `soheeyang/SOCRATES`, rev `7c2cf59689afde52b16ce41222b43563ba3b49f3`, `SOCRATES_v1.csv` 13.8 MB; code `google-deepmind/latent-multi-hop-reasoning` | GitHub `StonyBrookNLP/musique`; data via `download_data.sh` (Google Drive) |
| License | Data CC BY 4.0; code Apache-2.0 | Data CC BY 4.0; code license unclear (repo-wide CC BY) |
| Setting | Closed-book cloze queries from Wikidata, 7,232 pairs, 17 composition types, 4 bridge-entity types | Open-book: question + paragraphs, 2–4 hops, answerable/unanswerable variants |
| Splits | One `train` table; we must create splits | train/dev/test; test labels apparently hidden (leaderboard) |
| Aliases | Yes, for head, bridge and answer (`e1/e2/e3.aliases`, `minimal_aliases`) | `answer_aliases` for the final answer; sub-answer aliases unconfirmed |
| Shortcut data | Pretraining co-occurrence counts (`wimbd.*`, `searchcount(e1,e3)`); null-entity prompts | Built to need connected steps; paragraph support labels |

MuSiQue's decomposition fields and normalization code (`metrics/*.py`) were not read;
verify before use. MuSiQue fits our *context-supplied* scope with natural text and
is a transfer test, not the parametric track.

## 3. Mapping SOCRATES to the linked-task contract

Fields are from the dataset viewer/feature list; verify on the pinned file.

| Our variant | SOCRATES source | Gold |
|---|---|---|
| `a` (first hop) | `r1(e1)` prompt, e.g. "The year the Eurovision Song Contest took place in Turin is" | bridge `e2` + aliases |
| `b` (second hop, gold bridge) | `r2(e2)` prompt, e.g. "In 2022, the Nobel Prize in Chemistry was awarded to" | answer `e3` + aliases |
| `composed` | `r2(r1(e1))` prompt | `e3` |
| `staged` | `r2.template` filled with the model's own `a` answer | `e3` |
| `oracle` | not provided; candidate: composed prompt plus a stated bridge (to design) | `e3` |
| guess controls | `r2(e2.null)`, `r2(r1(e1.null))`: head or bridge replaced by "the year"/"the country" | detects guessing |

Instruction-tuned models use the `.blank` variants ("… ___") with a fill-in-the-blank
instruction; that maps to a new prompt policy, not to `plain_short_v1`.
`knowledge_scope="parametric_recall"` already exists in `linked_tasks.py`.

## 4. Answer scoring (new, generic)

The integer parser does not apply. Adopt the SOCRATES evaluation rules as a named,
versioned scorer (Apache-2.0 code; reimplement with attribution, do not vendor):
lowercase, unidecode, remove articles, punctuation→space, collapse whitespace, then
word-boundary match of any gold alias. Additional rules there: multiple-choice-shaped
outputs fail single-hop queries, and a composed output that names the bridge before
the answer is not counted as latent composition.

Containment is lenient: a list of candidates could match. Before any run fix
`max_new_tokens`, first-line truncation and a rule for multiple entity mentions,
and report malformed/over-long rates. Keep exact-alias match as a secondary readout.

## 5. Splits and leakage

The table has no splits and facts repeat: one second-hop fact such as "2017 → Nobel
Chemistry laureate" serves many head entities. Split by connected components of
shared facts (`(e1,r1)` and `(e2,r2)` nodes), seeded and stratified by bridge type,
so discovery-selected components cannot see validation facts. First check after
download: component sizes; if one component dominates a type, document the
trade-off (shared second hop) before choosing.

## 6. Competence and guessing

The SOCRATES paper reports low latent composability for most bridge types except
some (e.g. countries), so a 7B model may fail many composed queries even when it
knows both hops. Planned handling, fixed before validation:
- keep only cases whose dense `a` and `b` are correct on a **discovery** knowledge
  screen per bridge type, then choose admissible types on discovery only;
- exclude cases answered correctly by the null-entity prompts (guessable), as the
  SOCRATES composability measure does;
- if dense composed accuracy stays low, the primary readout becomes conditional
  composability, and the competence gate of the controlled track does not apply.

## 7. Contamination and claims

The facts are meant to be known (Wikidata), so fact exposure is intended; the
dataset itself is public since Nov 2024 (arXiv) and may be in newer models'
training data. Qwen2.5 predates it, which is not proof of absence. Report
co-occurrence counts per case; never label the import contamination-free.

## 8. Implementation plan (after the dense controlled baseline)

1. Download `SOCRATES_v1.csv` at the pinned revision into ignored `results/`;
   record sha256; tokenizer-only audit (`audit_composition_tokens.py` analogue).
2. Generic core: answer type in linked tasks (integer | alias set), alias scorer,
   `fill_blank_v1` prompt policy, staged prompt from a template with a text bridge.
3. Project importer: SOCRATES → `PromptRecord` with component-grouped splits and
   null-entity controls; manifest and summary per AGENTS rules.
4. Dense discovery knowledge screen per bridge type (GPU), then reuse the existing
   Wanda and protected screens unchanged.
5. MuSiQue 2-hop answerable subset as a later context-supplied transfer test.

Methodological cautions from these sources remain in
`composition_benchmark_design.md` (shortcut/single-hop risks, Min et al.).

## 9. Import (2026-12-10)

- File: `SOCRATES_v1.csv` at the pinned revision, sha256 `7c24c81b…19c0` (checked by the
  importer), stored under ignored `results/external/socrates_7c2cf59/`; 7,232 rows, 77
  columns; fields in §3 confirmed. Bridge types: year 6,975, country 166, organization 58,
  city 33 rows.
- Importer `experiments/icml2027/import_socrates.py` → `results/socrates_v1_import_002/`
  (`_001` failed on cross-split prompt reuse and is kept). Variants as in §3; staged B fills
  `r2.template` + `` ___`` with the extracted A answer; oracle states the bridge in
  parentheses after the bridge description (our construction); null-entity prompts are
  stored on the composed record. Answers: `alias_answers.alias_match` (§4 rules, first
  nonempty line, whole-word), flag `mentions_intermediate` for composed outputs naming
  the bridge. Policies `tokenizer_chat_blank_v1` / `plain_blank_v1`.
- Leakage: most year bridges have an empty Wikidata QID while some rows carry the year as
  QID, so a QID-only key merged 5,203 rows into one component and still leaked prompts.
  Components now join facts by QID *and* by value, and identical prompt texts. Result:
  234 components (largest 285 episodes, 4%), seeded greedy split by bridge type:
  discovery 2,824 / validation 2,119 / test 2,114 episodes; no prompt crosses splits.
- Excluded: 173 rows whose second-hop question has a different non-alias gold in another
  row (e.g. several laureates in one year), 2 rows without a buildable oracle. Remaining
  limitation: a multi-answer fact that appears with one gold only is still scored against
  that gold (e.g. 2022 Chemistry: Meldal only), so B/composed accuracy is a lower bound.
- Non-year bridge types are small (city 11, country 49 validation episodes); per-type
  claims beyond years need care. Next: dense discovery competence (§6), then choose
  admissible types and the conditional-composability readout on discovery only.

## 10. Dense 7B competence (2026-12-11)

Qwen2.5-7B-Instruct, `tokenizer_chat_blank_v1`, discovery (2,824 episodes): A .055, B .136,
composed .014; both hops known in 17 episodes. Outputs are well-formed short answers, so this
is missing knowledge, not scoring. The track is not feasible at 7B; options: a much larger
model (PLGrid), or a different source of facts popular enough for mid-size models.
