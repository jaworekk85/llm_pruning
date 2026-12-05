"""Controlled composition benchmark: shared evidence, executable truth, paired probes.

These context tasks test use of information, not storage of parametric knowledge.
The existing lookup/affine builder remains an engineering exercise.
"""
from __future__ import annotations

import hashlib
import random
import re
from collections import defaultdict

from llm_pruning.linked_tasks import validate_linked_records
from llm_pruning.prompt_records import PromptRecord

BENCHMARK_ID = "controlled_composition_v1"
FAMILIES = ("lookup_lookup", "lookup_add")
ROLES = ("reference", "changed_target", "changed_distractor", "reordered", "renamed")
MAX_ITEMS = 16
MAX_FILLER = 48
# Question wording. plain_v1 is the original contract; answer_cue_v1 appends an
# answer-type cue to every variant (composed and B/staged share one cue), so the
# composed-vs-staged comparison stays matched. direct_b_v1 (lookup_add only) asks B
# as "What is k plus N?", mirroring the composed wording: the dense 7B solved the
# plain_v1 B ("Given an input of N units, what is k plus that input?") on only
# .45 of discovery cases vs .99 for this form (add_b_wording_probe_discovery_001).
QUESTION_STYLES = ("plain_v1", "answer_cue_v1", "direct_b_v1")
ANSWER_CUES = {
    "lookup_lookup": {"a": "Answer with the code, not its value.",
                      "b": "Answer with the value, not the code."},
    "lookup_add": {"a": "Answer with the number of units, not a sum.",
                   "b": "Answer with the sum, not the number of units."},
}


def solve(case, family):
    """Independent symbolic semantics; the model is never used to create labels."""
    entities = dict(case["entities"])
    intermediate = entities[case["target_entity"]]
    final = dict(case["values"])[intermediate] if family == "lookup_lookup" else intermediate + case["addend"]
    return intermediate, final


def render_context(case, family, layout):
    """Filler (irrelevant other-relation facts) follows the first-stage table when present."""
    filler = case.get("filler", [])
    if layout == "sentences":
        context = "\n".join(f"{name} has code {value}." if family == "lookup_lookup"
                            else f"{name} holds {value} units." for name, value in case["entities"])
        if filler:
            context += "\n" + "\n".join(f"{name} weighs {value} kilograms." for name, value in filler)
        if family == "lookup_lookup":
            context += "\n" + "\n".join(f"Code {key} has value {value}." for key, value in case["values"])
    else:
        context = "Entity | " + ("Code" if family == "lookup_lookup" else "Units") + "\n"
        context += "\n".join(f"{name} | {value}" for name, value in case["entities"])
        if filler:
            context += "\nOther entity | Kilograms\n" + "\n".join(f"{name} | {value}" for name, value in filler)
        if family == "lookup_lookup":
            context += "\nCode | Value\n" + "\n".join(f"{key} | {value}" for key, value in case["values"])
    return "Use only the following fictional records.\n" + context


def difficulty_label(case):
    label = f"{len(case['entities'])}_entities"
    return label + f"_{len(case['filler'])}_filler" if case.get("filler") else label


def _records(case, family, layout, group, role, split, seed, fixture, question_style="plain_v1"):
    intermediate, final = solve(case, family)
    context = render_context(case, family, layout)
    entity = case["target_entity"]
    if family == "lookup_lookup":
        questions = {"a": f"What code does {entity} have?",
                     "composed": f"What is the value of the code that {entity} has?"}
        b_template = context + "\nWhat is the value of code {intermediate}?"
    else:
        questions = {"a": f"How many units does {entity} hold?",
                     "composed": f"What is {case['addend']} plus the number of units held by {entity}?"}
        b_template = context + f"\nGiven an input of {{intermediate}} units, what is {case['addend']} plus that input?"
        if question_style == "direct_b_v1":
            b_template = context + f"\nWhat is {case['addend']} plus {{intermediate}}?"
    if question_style == "direct_b_v1":
        if family != "lookup_add":
            raise ValueError("direct_b_v1 applies to lookup_add only")
    elif question_style == "answer_cue_v1":
        cues = ANSWER_CUES[family]
        questions = {"a": f"{questions['a']} {cues['a']}", "composed": f"{questions['composed']} {cues['b']}"}
        b_template = f"{b_template} {cues['b']}"
    elif question_style != "plain_v1":
        raise ValueError(f"Unknown question_style: {question_style}")
    composed = context + "\n" + questions["composed"]
    prompts = {"a": context + "\n" + questions["a"],
               "b": b_template.format(intermediate=intermediate), "composed": composed,
               "oracle": composed + f"\nThe correct intermediate is {intermediate}."}
    episode_id = f"{group}.{role}"
    for variant, prompt in prompts.items():
        yield PromptRecord(id=f"{episode_id}.{variant}", domain="controlled_composition",
            prompt=prompt, split=split, source_type="synthetic", source_name=BENCHMARK_ID,
            prompt_type="short_answer", difficulty=difficulty_label(case),
            language="en", target=str(intermediate if variant == "a" else final), license="CC0-1.0",
            capability="context_lookup" if variant == "a" or (variant == "b" and family == "lookup_lookup")
                       else "addition" if variant == "b" else "composition", task=variant,
            metadata={"episode_id": episode_id, "source_group_id": group, "fact_group_id": group,
                "variant": variant, "knowledge_scope": "context_supplied",
                "dataset_role": "engineering_fixture" if fixture else "controlled_benchmark",
                "gold_intermediate": str(intermediate), "staged_b_template": b_template,
                "benchmark_id": BENCHMARK_ID, "task_family": family, "case_role": role,
                "template_id": layout, "shared_context": context, "symbolic_case": case,
                "builder_seed": seed, "carry": family == "lookup_add" and intermediate % 10 + case["addend"] >= 10,
                "research_limit": "Context use only; no parametric-storage or neural-mechanism claim.",
                **({} if question_style == "plain_v1" else {"question_style": question_style})})


def filler_records(base_group, digest, case, count):
    """Irrelevant facts from a separate RNG; nested in count and free of task numbers.

    Names use a distinct prefix and two-digit index (stable nesting); numbers never
    equal a code, count or value, so filler adds length but no numeric lure.
    """
    rng = random.Random(int(hashlib.sha256((base_group + ".filler").encode()).hexdigest(), 16))
    used = {n for pair in (*case["entities"], *case["values"]) for n in pair if type(n) is int}
    pool = [n for n in range(10, 100) if n not in used]
    rng.shuffle(pool)
    return [(f"Unit-{digest[20:30]}-{j:02d}", pool[j]) for j in range(count)]


def build_controlled_benchmark(*, family="lookup_lookup", groups_per_split=128,
                               seed=2027, namespace="composition_v1", items=4, filler=0, fixture=False,
                               question_style="plain_v1"):
    """Each split/group has its own RNG: expansion preserves old cases and splits.

    Five role episodes share a source group; all four static variants use the same
    evidence within an episode. Final and intermediate labels are two-digit integers.

    Difficulty knobs: ``items`` confusable entities (4..16) and ``filler`` irrelevant
    facts (0..48). A filler level keeps the base case of filler=0 (paired across
    levels) and filler=k is a prefix of filler=k+1. ``question_style`` changes wording
    only (same base case, gold and layout; group id gets a style suffix). Defaults
    reproduce v1 exactly.
    """
    if family not in FAMILIES or type(groups_per_split) is not int or groups_per_split < 1:
        raise ValueError("Known family and positive groups_per_split required")
    if type(seed) is not int or seed < 0 or type(items) is not int or not 4 <= items <= MAX_ITEMS:
        raise ValueError(f"Nonnegative integer seed and 4..{MAX_ITEMS} items required")
    if type(filler) is not int or not 0 <= filler <= MAX_FILLER:
        raise ValueError(f"filler must be an integer in 0..{MAX_FILLER}")
    if question_style not in QUESTION_STYLES:
        raise ValueError(f"question_style must be one of {QUESTION_STYLES}")
    if question_style == "direct_b_v1" and family != "lookup_add":
        raise ValueError("direct_b_v1 applies to lookup_add only")
    if not isinstance(namespace, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,40}", namespace):
        raise ValueError("Simple explicit namespace required")
    records = []
    for split in ("discovery", "validation", "test"):
        for i in range(groups_per_split):
            base_group = f"{namespace}.seed{seed}.{family}.items{items}.{split}.{i:06d}"
            group = base_group + (f".filler{filler}" if filler else "")
            group += "" if question_style == "plain_v1" else f".{question_style}"
            digest = hashlib.sha256(base_group.encode()).hexdigest()
            rng = random.Random(int(digest, 16))
            width = 1 if items <= 10 else 2  # equal-length names; v1 (items<=8) unchanged
            names = [f"Item-{digest[:10]}-{j:0{width}d}" for j in range(items)]
            rng.shuffle(names)
            codes = rng.sample(range(10, 80), items)
            values = rng.sample(range(10, 100), items)
            while any(code == value for code, value in zip(codes, values)):
                values = rng.sample(range(10, 100), items)
            target_index = i % items
            case = {"entities": list(zip(names, codes)), "target_entity": names[target_index],
                    "values": list(zip(codes, values)), "addend": rng.randrange(2, 10)}
            rng.shuffle(case["values"])
            if filler:
                case["filler"] = filler_records(base_group, digest, case, filler)
            layout = ("sentences", "rows")[(i // items) % 2]
            for role in ROLES:
                probe = {**case, "entities": list(case["entities"]), "values": list(case["values"])}
                if role in {"changed_target", "changed_distractor"}:
                    alternatives = [j for j in range(items) if j != target_index]
                    j, k = (target_index, alternatives[0]) if role == "changed_target" else alternatives[:2]
                    left, right = probe["entities"][j], probe["entities"][k]
                    probe["entities"][j], probe["entities"][k] = (left[0], right[1]), (right[0], left[1])
                elif role == "reordered":
                    probe["entities"] = probe["entities"][1:] + probe["entities"][:1]
                    probe["values"] = probe["values"][1:] + probe["values"][:1]
                elif role == "renamed":
                    mapping = {name: f"Item-{digest[10:20]}-{j:0{width}d}"
                               for j, (name, _) in enumerate(case["entities"])}
                    probe["entities"] = [(mapping[name], number) for name, number in probe["entities"]]
                    probe["target_entity"] = mapping[case["target_entity"]]
                records.extend(_records(probe, family, layout, group, role, split, seed, fixture,
                                        question_style))
    validate_controlled_benchmark(records)
    return records


def validate_controlled_benchmark(records):
    """Check executable gold, shared inputs and complete behavioral probe blocks."""
    episodes = validate_linked_records(records)
    groups = defaultdict(dict)
    for episode in episodes.values():
        a = episode["a"]
        m = a.metadata
        if m.get("benchmark_id") != BENCHMARK_ID or m.get("task_family") not in FAMILIES:
            raise ValueError("Invalid controlled benchmark identity/family")
        if m.get("template_id") not in {"sentences", "rows"}:
            raise ValueError("Unknown context layout")
        role = m.get("case_role")
        style = m.get("question_style", "plain_v1")
        if style not in QUESTION_STYLES or ("question_style" in m and style == "plain_v1"):
            raise ValueError("Unknown or non-canonical question_style")
        if role not in ROLES or role in groups[m["source_group_id"]]:
            raise ValueError("Invalid or duplicate probe role")
        case = m["symbolic_case"]
        names, numbers = zip(*case["entities"])
        keys, values = zip(*case["values"])
        filler = case.get("filler", [])
        filler_names = [name for name, _ in filler]
        if (("filler" in case and not filler) or len(filler) > MAX_FILLER
                or len(set(filler_names)) != len(filler_names) or set(filler_names) & set(names)
                or any(type(n) is not int or not 10 <= n < 100 or n in {*numbers, *keys, *values}
                       for _, n in filler)):
            raise ValueError("Invalid filler: unique new names, two-digit numbers, no task-number lure")
        if (not 4 <= len(names) <= MAX_ITEMS or len(set(names)) != len(names) or len({len(n) for n in names}) != 1
                or len(set(numbers)) != len(numbers) or len(set(keys)) != len(keys)
                or len(set(values)) != len(values) or set(numbers) != set(keys)
                or case["target_entity"] not in names
                or any(type(n) is not int or not 10 <= n < 100 for n in (*numbers, *keys, *values))
                or type(case["addend"]) is not int or not 2 <= case["addend"] <= 9):
            raise ValueError("Invalid symbolic case")
        expected_context = render_context(case, m["task_family"], m["template_id"])
        intermediate, final = solve(case, m["task_family"])
        canonical = {r.task: r for r in _records(case, m["task_family"], m["template_id"],
            m["source_group_id"], role, a.split, m["builder_seed"], m["dataset_role"] == "engineering_fixture", style)}
        for variant, record in episode.items():
            if any(record.metadata[key] != m[key] for key in
                   ("benchmark_id", "task_family", "case_role", "symbolic_case", "shared_context", "template_id")) \
                    or record.metadata.get("question_style") != m.get("question_style"):
                raise ValueError("Probe metadata inconsistent within episode")
            if not record.prompt.startswith(expected_context + "\n") or m["shared_context"] != expected_context:
                raise ValueError("Variants must share exact evidence")
            if record.prompt != canonical[variant].prompt:
                raise ValueError("Prompt disagrees with symbolic question contract")
            if record.target != str(intermediate if variant == "a" else final):
                raise ValueError("Gold disagrees with independent symbolic execution")
        groups[m["source_group_id"]][role] = (m, intermediate, final)
    for probes in groups.values():
        if set(probes) != set(ROLES):
            raise ValueError("Each source group needs all five probe roles")
        ref, a, final = probes["reference"]
        for role, (m, next_a, next_final) in probes.items():
            if m["task_family"] != ref["task_family"] or m["template_id"] != ref["template_id"]:
                raise ValueError("Family/layout must stay fixed within a probe block")
            original, probe = ref['symbolic_case'], m['symbolic_case']
            original_entities, probe_entities = dict(original['entities']), dict(probe['entities'])
            if dict(original['values']) != dict(probe['values']) or original['addend'] != probe['addend']:
                raise ValueError("Probe must preserve the second-stage rule")
            if original.get('filler') != probe.get('filler'):
                raise ValueError("Filler must stay identical within a probe block")
            if role in {'changed_target', 'changed_distractor'}:
                if (list(original_entities) != list(probe_entities)
                        or original['target_entity'] != probe['target_entity']
                        or sorted(original_entities.values()) != sorted(probe_entities.values())
                        or sum(original_entities[k] != v for k, v in probe_entities.items()) != 2):
                    raise ValueError("Information probes must swap exactly two entity values")
            elif role == 'reordered':
                if (original_entities != probe_entities or original['target_entity'] != probe['target_entity']
                        or original['entities'] == probe['entities']):
                    raise ValueError("Order probe must reorder unchanged facts")
            elif role == 'renamed':
                if (set(original_entities) & set(probe_entities)
                        or list(original_entities.values()) != list(probe_entities.values())
                        or list(original_entities).index(original['target_entity'])
                        != list(probe_entities).index(probe['target_entity'])):
                    raise ValueError("Name probe must bijectively rename unchanged facts and query")
            if role == "changed_target":
                if a == next_a or final == next_final:
                    raise ValueError("Target change must change both gold answers")
            elif (a, final) != (next_a, next_final):
                raise ValueError("Irrelevant/order/name changes must preserve gold answers")
    return episodes
