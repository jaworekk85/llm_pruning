"""Leakage-safe splits for linked items that share facts (generic; no dataset names).

Items (e.g. two-hop episodes) are joined into connected components whenever they share
any node (a fact key, an entity key, an exact prompt text, ...). Whole components are
then assigned to splits by a seeded greedy rule that tracks a target share of *items*
within each stratum (e.g. bridge type), so no shared node crosses splits.
"""
from __future__ import annotations

import random
from collections import Counter, defaultdict

SPLITS = ("discovery", "validation", "test")


def connected_components(node_lists, prefix="cc"):
    """One component id per item; ``node_lists[i]`` are the hashable nodes of item i.

    Ids are ``f"{prefix}{k:04d}"`` numbered by first appearance in item order.
    """
    parent = {}

    def find(node):
        parent.setdefault(node, node)
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    firsts = []
    for nodes in node_lists:
        nodes = list(nodes)
        if not nodes:
            raise ValueError("Every item needs at least one node")
        for node in nodes[1:]:
            parent[find(node)] = find(nodes[0])
        firsts.append(nodes[0])
    roots = [find(node) for node in firsts]
    order = {root: index for index, root in enumerate(dict.fromkeys(roots))}
    return [f"{prefix}{order[root]:04d}" for root in roots]


def check_fractions(fractions, splits=SPLITS):
    if set(fractions) != set(splits) or abs(sum(fractions.values()) - 1) > 1e-9 or min(fractions.values()) <= 0:
        raise ValueError(f"fractions must give positive {'/'.join(splits)} shares summing to 1")
    return dict(fractions)


def stratified_component_splits(groups, strata, seed, fractions, splits=SPLITS):
    """Map each component to a split, greedily filling the largest item deficit per stratum.

    ``groups[i]``/``strata[i]`` are item i's component and stratum. Within a stratum,
    components are visited largest first (seeded shuffle breaks size ties); ties between
    equal deficits go to the earlier split in ``splits``. A component spanning several
    strata is assigned in the first (sorted) stratum where it appears.
    """
    fractions = check_fractions(fractions, splits)
    if len(groups) != len(strata):
        raise ValueError("groups and strata must have one entry per item")
    by_stratum = defaultdict(Counter)
    for group, stratum in zip(groups, strata):
        by_stratum[stratum][group] += 1
    split_of = {}
    rng = random.Random(seed)
    for stratum in sorted(by_stratum):
        sizes = by_stratum[stratum]
        names = sorted(sizes)
        rng.shuffle(names)
        names.sort(key=lambda name: -sizes[name])
        filled = Counter()
        total = sum(sizes.values())
        for name in names:
            if name in split_of:
                filled[split_of[name]] += sizes[name]
                continue
            deficit = {split: fractions[split] * total - filled[split] for split in splits}
            choice = max(splits, key=lambda split: (deficit[split], -splits.index(split)))
            split_of[name] = choice
            filled[choice] += sizes[name]
    return split_of
