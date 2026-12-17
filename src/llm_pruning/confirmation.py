"""Pre-registered confirmation statistics: pooled cluster bootstrap and Holm control.

Each claim is one-sided, H0: theta <= 0 against H1: theta > 0. ``theta`` is a statistic of
rows that carry a ``cluster`` (independent unit, e.g. source group) and a ``stratum``
(e.g. calibration seed / mask); the pooled estimate is the unweighted mean of the
per-stratum statistics, and the bootstrap resamples whole clusters jointly across strata,
so repeated masks are not counted as independent cases. The p-value is the bootstrap
percentile p ``(1 + #{draw <= 0}) / (1 + valid draws)``; familywise error over the claim
family is controlled with Holm's step-down procedure.
"""
from __future__ import annotations

import math
import random
from collections import defaultdict

import numpy as np


def pooled_statistic(rows, per_stratum):
    """Mean over strata of ``per_stratum(rows_of_stratum)``; NaN if any stratum is undefined."""
    strata = defaultdict(list)
    for row in rows:
        strata[row["stratum"]].append(row)
    if not strata:
        return float("nan")
    values = [per_stratum(group) for _, group in sorted(strata.items(), key=lambda kv: str(kv[0]))]
    return float(np.mean(values)) if all(math.isfinite(v) for v in values) else float("nan")


def one_sided_bootstrap(rows, per_stratum, *, samples=10000, seed=0):
    """Pooled estimate, bootstrap p for H1: theta > 0, and draws (clusters resampled jointly)."""
    if type(samples) is not int or samples < 1:
        raise ValueError("samples must be a positive integer")
    rows = list(rows)
    if not rows or any("cluster" not in r or "stratum" not in r for r in rows):
        raise ValueError("Rows need 'cluster' and 'stratum'")
    clusters = defaultdict(list)
    for row in rows:
        clusters[row["cluster"]].append(row)
    keys = sorted(clusters, key=str)
    rng = random.Random(seed)
    draws = []
    for _ in range(samples):
        picked = []
        for copy, key in enumerate(rng.choices(keys, k=len(keys))):
            # Relabel resampled clusters so duplicates stay distinct units inside statistics.
            picked.extend({**row, "cluster": f"{key}#{copy}"} for row in clusters[key])
        value = pooled_statistic(picked, per_stratum)
        if math.isfinite(value):
            draws.append(value)
    estimate = pooled_statistic(rows, per_stratum)
    p = (1 + sum(d <= 0 for d in draws)) / (1 + len(draws)) if draws else 1.0
    return {"estimate": estimate, "p_value": p, "valid_draws": len(draws), "samples": samples,
            "clusters": len(keys), "strata": len({r["stratum"] for r in rows}), "draws": draws}


def lower_bound(draws, alpha):
    """One-sided percentile lower bound at level 1 - alpha (NaN without draws)."""
    return float(np.quantile(draws, alpha)) if draws else float("nan")


def holm(p_values, alpha=0.05):
    """Holm step-down: returns (adjusted p, reject) per input, in input order."""
    p = [float(v) for v in p_values]
    if not p or any(not 0 <= v <= 1 for v in p) or not 0 < alpha < 1:
        raise ValueError("p-values in [0, 1] and alpha in (0, 1) required")
    order = sorted(range(len(p)), key=lambda i: p[i])
    adjusted, running = [0.0] * len(p), 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[index]))
        adjusted[index] = running
    return [(a, a <= alpha) for a in adjusted]
