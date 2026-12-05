"""Damage contrasts adjusted for a dense difficulty covariate (e.g. answer margin).

Rows are dicts with ``cluster`` (resampling unit), ``margin`` (dense covariate),
``is_target`` (bool: the contrast group, e.g. composed; else reference, e.g. the
weaker constituent chain), ``dense_correct`` and ``pruned_correct`` (0/1).
Damage is dense_correct - pruned_correct, so improvements stay negative.

Two pre-specifiable readouts:
- ``margin_matched_contrast``: within fixed margin bins, mean target damage minus
  mean reference damage, averaged with target-count weights over bins that contain
  both groups; reports how much of the target mass had a margin match.
- ``margin_adjusted_effect``: among dense-correct rows, Firth-penalized logistic
  regression of pruned failure on standardized margin and the target indicator;
  the indicator coefficient (log-odds) is the effect beyond margin. Firth keeps
  estimates finite under (quasi-)separation, which is common here: a near-perfect
  constituent chain has zero or few failures. Per-group failure counts are reported
  and ``sparse_events`` flags fits with fewer than ``min_events`` failures in a group.
Neither identifies a neural mechanism; both depend on the covariate's validity.
"""
from __future__ import annotations

import math
import random
from collections import defaultdict

import numpy as np


def _rows(rows):
    rows = list(rows)
    if not rows:
        raise ValueError("Provide at least one row")
    for row in rows:
        if (not isinstance(row.get("cluster"), str) or not math.isfinite(float(row["margin"]))
                or type(row.get("is_target")) is not bool
                or row.get("dense_correct") not in (0, 1) or row.get("pruned_correct") not in (0, 1)):
            raise ValueError("Rows need cluster, finite margin, bool is_target and 0/1 correctness")
    return rows


def quantile_edges(values, n_bins):
    """Interior bin edges at equal quantiles; duplicates removed (fewer bins if ties)."""
    values = np.asarray(list(values), dtype=float)
    if type(n_bins) is not int or n_bins < 1 or values.size == 0 or not np.isfinite(values).all():
        raise ValueError("Finite values and a positive integer n_bins required")
    edges = np.quantile(values, np.arange(1, n_bins) / n_bins) if n_bins > 1 else np.array([])
    return sorted({float(e) for e in edges})


def _bin(value, edges):
    return int(np.searchsorted(np.asarray(edges, dtype=float), value, side="right"))


def margin_matched_contrast(rows, edges):
    rows = _rows(rows)
    edges = sorted(float(e) for e in edges)
    groups = defaultdict(lambda: {True: [], False: []})
    for row in rows:
        groups[_bin(float(row["margin"]), edges)][row["is_target"]].append(row["dense_correct"] - row["pruned_correct"])
    total_target = sum(len(g[True]) for g in groups.values())
    usable = {b: g for b, g in groups.items() if g[True] and g[False]}
    matched = sum(len(g[True]) for g in usable.values())
    bins = [{"bin": b, "target_count": len(g[True]), "reference_count": len(g[False]),
             "target_damage": float(np.mean(g[True])) if g[True] else None,
             "reference_damage": float(np.mean(g[False])) if g[False] else None,
             "used": b in usable} for b, g in sorted(groups.items())]
    estimate = (sum(len(g[True]) * (np.mean(g[True]) - np.mean(g[False])) for g in usable.values()) / matched
                if matched else float("nan"))
    target = [r["dense_correct"] - r["pruned_correct"] for r in rows if r["is_target"]]
    reference = [r["dense_correct"] - r["pruned_correct"] for r in rows if not r["is_target"]]
    raw = float(np.mean(target) - np.mean(reference)) if target and reference else float("nan")
    return {"estimate": float(estimate), "raw_difference": raw, "edges": edges, "bins": bins,
            "matched_target_fraction": matched / total_target if total_target else 0.0}


def logistic_fit(features, outcome, *, l2=1e-3, max_iter=100, tol=1e-10):
    """Newton/IRLS logistic regression; column 0 must be the unpenalized intercept."""
    x = np.asarray(features, dtype=float)
    y = np.asarray(outcome, dtype=float)
    if x.ndim != 2 or y.shape != (x.shape[0],) or not np.isin(y, (0, 1)).all():
        raise ValueError("features must be 2D and outcome a matching 0/1 vector")
    beta = np.zeros(x.shape[1])
    penalty = np.full(x.shape[1], l2)
    penalty[0] = 0.0
    converged = False
    for _ in range(max_iter):
        p = 1.0 / (1.0 + np.exp(-np.clip(x @ beta, -35, 35)))
        gradient = x.T @ (y - p) - penalty * beta
        hessian = (x * (p * (1 - p))[:, None]).T @ x + np.diag(penalty) + 1e-12 * np.eye(x.shape[1])
        step = np.linalg.solve(hessian, gradient)
        beta = beta + step
        if np.max(np.abs(step)) < tol:
            converged = True
            break
    return beta, converged


def firth_logistic_fit(features, outcome, *, max_iter=200, tol=1e-8):
    """Firth (Jeffreys-prior) penalized logistic regression by modified-score Newton
    steps with step halving; finite under complete or quasi-separation."""
    x = np.asarray(features, dtype=float)
    y = np.asarray(outcome, dtype=float)
    if x.ndim != 2 or y.shape != (x.shape[0],) or not np.isin(y, (0, 1)).all():
        raise ValueError("features must be 2D and outcome a matching 0/1 vector")

    def penalized_loglik(beta):
        eta = np.clip(x @ beta, -35, 35)
        p = 1.0 / (1.0 + np.exp(-eta))
        info = (x * (p * (1 - p))[:, None]).T @ x
        sign, logdet = np.linalg.slogdet(info)
        loglik = float(np.sum(y * eta - np.logaddexp(0.0, eta)))
        return loglik + 0.5 * logdet if sign > 0 else -np.inf

    beta = np.zeros(x.shape[1])
    current = penalized_loglik(beta)
    converged = False
    for _ in range(max_iter):
        p = 1.0 / (1.0 + np.exp(-np.clip(x @ beta, -35, 35)))
        w = p * (1 - p)
        info = (x * w[:, None]).T @ x + 1e-12 * np.eye(x.shape[1])
        inverse = np.linalg.inv(info)
        leverage = np.einsum("ij,jk,ik->i", x, inverse, x) * w
        step = inverse @ (x.T @ (y - p + leverage * (0.5 - p)))
        scale = 1.0
        while scale > 1e-6:
            candidate = beta + scale * step
            value = penalized_loglik(candidate)
            if value >= current - 1e-12:
                break
            scale /= 2
        beta, current = beta + scale * step, value
        if np.max(np.abs(scale * step)) < tol:
            converged = True
            break
    return beta, converged


def margin_adjusted_effect(rows, *, method="firth", l2=1e-3, min_events=5):
    if method not in ("firth", "ridge"):
        raise ValueError("method must be 'firth' or 'ridge'")
    rows = [r for r in _rows(rows) if r["dense_correct"] == 1]
    flags = {r["is_target"] for r in rows}
    failed = [1 - r["pruned_correct"] for r in rows]
    counts = {"target_rows": sum(r["is_target"] for r in rows),
              "reference_rows": sum(not r["is_target"] for r in rows),
              "target_failures": sum(f for f, r in zip(failed, rows) if r["is_target"]),
              "reference_failures": sum(f for f, r in zip(failed, rows) if not r["is_target"])}
    if flags != {True, False} or len(set(failed)) < 2:
        return {"coefficient": float("nan"), "odds_ratio": float("nan"), "status": "not_estimable",
                "method": method, "row_count": len(rows), **counts}
    margins = np.array([float(r["margin"]) for r in rows])
    scale = margins.std() or 1.0
    z = (margins - margins.mean()) / scale
    x = np.column_stack([np.ones(len(rows)), z, [float(r["is_target"]) for r in rows]])
    if method == "firth":
        beta, converged = firth_logistic_fit(x, failed)
    else:
        beta, converged = logistic_fit(x, failed, l2=l2)
    coefficient = float(beta[2])
    status = "converged" if converged else "not_converged"
    if min(counts["target_failures"], counts["reference_failures"]) < min_events:
        status += "_sparse_events"
    if abs(coefficient) > 10 or abs(beta[1]) > 10:
        status += "_possible_separation"
    return {"coefficient": coefficient, "odds_ratio": math.exp(max(min(coefficient, 700), -700)),
            "margin_coefficient_per_sd": float(beta[1]), "margin_sd": float(scale),
            "status": status, "method": method, "row_count": len(rows), **counts}


def cluster_bootstrap(rows, statistic, *, samples=1000, seed=0, confidence=0.95):
    """Percentile interval of ``statistic(rows)`` resampling whole clusters with replacement."""
    rows = _rows(rows)
    if type(samples) is not int or samples < 1 or not 0 < confidence < 1:
        raise ValueError("Positive integer samples and confidence in (0, 1) required")
    clusters = defaultdict(list)
    for row in rows:
        clusters[row["cluster"]].append(row)
    keys = sorted(clusters)
    rng = random.Random(seed)
    values = []
    for _ in range(samples):
        draw = [row for key in rng.choices(keys, k=len(keys)) for row in clusters[key]]
        value = statistic(draw)
        if math.isfinite(value):
            values.append(value)
    if not values:
        return {"estimate": statistic(rows), "ci_low": float("nan"), "ci_high": float("nan"),
                "valid_samples": 0, "samples": samples, "clusters": len(keys)}
    alpha = (1 - confidence) / 2
    low, high = np.quantile(values, [alpha, 1 - alpha])
    return {"estimate": statistic(rows), "ci_low": float(low), "ci_high": float(high),
            "valid_samples": len(values), "samples": samples, "clusters": len(keys)}
