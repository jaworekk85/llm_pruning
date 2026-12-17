"""Pooled cluster bootstrap and Holm control for pre-registered claims."""
import pytest

from llm_pruning.confirmation import holm, lower_bound, one_sided_bootstrap, pooled_statistic


def mean_diff(rows):
    return sum(r["x"] for r in rows) / len(rows)


def test_holm_matches_hand_computation():
    result = holm([0.01, 0.04, 0.03, 0.2], alpha=0.05)
    adjusted = [a for a, _ in result]
    assert adjusted == pytest.approx([0.04, 0.09, 0.09, 0.2])
    assert [r for _, r in result] == [True, False, False, False]
    with pytest.raises(ValueError):
        holm([1.5])


def test_pooled_bootstrap_resamples_clusters_jointly_across_strata():
    rows = [{"cluster": c, "stratum": s, "x": 1.0 if c < 8 else 0.0} for c in range(10) for s in (11, 23, 37)]
    assert pooled_statistic(rows, mean_diff) == pytest.approx(0.8)
    out = one_sided_bootstrap(rows, mean_diff, samples=400, seed=1)
    assert out["clusters"] == 10 and out["strata"] == 3 and out["valid_draws"] == 400
    assert out["p_value"] < 0.01 and lower_bound(out["draws"], 0.05) > 0.4
    null = [{"cluster": c, "stratum": 0, "x": 1.0 if c % 2 else -1.0} for c in range(20)]
    assert one_sided_bootstrap(null, mean_diff, samples=400, seed=2)["p_value"] > 0.2
    # Each draw keeps one row per resampled cluster per stratum (duplicates relabelled).
    counts = []
    one_sided_bootstrap(rows, lambda g: counts.append(len(g)) or 0.0, samples=5, seed=3)
    assert set(counts) == {10}
    with pytest.raises(ValueError):
        one_sided_bootstrap([{"x": 1}], mean_diff)


def test_confirmation_script_on_fixture_runs(tmp_path, tiny_loaded):
    import csv
    import json
    from unittest.mock import patch
    from experiments.icml2027.analyze_composition_confirmation import run_confirmation
    from experiments.icml2027.analyze_composition_margins import run_analysis
    from experiments.icml2027.build_controlled_composition import build_dataset
    from experiments.icml2027.composition_config import CompositionConfig
    from experiments.icml2027.compute_composition_margins import run_margins
    from experiments.icml2027.run_composition_screen import run_screen
    path = build_dataset(tmp_path / 'data', groups_per_split=4, fixture=True)
    config = CompositionConfig('controlled', path, 'offline-random', fixture_run=True,
        prompt_policy='plain_short_v1', max_new_tokens=2, max_eval_source_groups=4,
        retained_fractions=(1., .5), calibration_modes=('composed',), calibration_seeds=(7, 8),
        calibration_token_budget=64, bootstrap_samples=10)
    root = tmp_path / 'results'
    with patch('experiments.icml2027.run_composition_screen.load_model', return_value=tiny_loaded):
        screen = run_screen(config, root)
    with patch('experiments.icml2027.compute_composition_margins.load_model', return_value=tiny_loaded):
        margins = run_margins(config, 'margins', root)
    edges = run_analysis(margins, screen, 'edges', root, n_bins=2, bootstrap_samples=5)
    run_dir = root / 'bp'
    run_dir.mkdir()
    with (run_dir / 'episodes.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=['model_state', 'patch', 'record_id', 'source_group_id',
                                                    'variant', 'correct'])
        writer.writeheader()
        for i in range(12):
            for p, ok in (('none', False), ('heldout_mean_state', i % 4 != 0)):
                writer.writerow({'model_state': 'pruned', 'patch': p, 'record_id': f'r{i}',
                                 'source_group_id': f'g{i // 2}', 'variant': 'composed', 'correct': ok})
    plan = {'alpha': 0.05, 'bootstrap_samples': 200, 'seed': 1,
            'primary': [{'id': 'extra', 'kind': 'matched_extra_damage', 'margins': str(margins), 'screen': str(screen),
                         'conditions': ['composed_seed7_retained0.5', 'composed_seed8_retained0.5'],
                         'edges_from': str(edges / 'analysis.json')},
                        {'id': 'repair', 'kind': 'patch_gain', 'runs': [str(run_dir)], 'patch': 'heldout_mean_state',
                         'baseline': 'none', 'variant': 'composed'}]}
    plan_path = tmp_path / 'plan.json'
    plan_path.write_text(json.dumps(plan))
    output = run_confirmation(plan_path, 'confirm', root)
    claims = json.loads((output / 'confirmation.json').read_text())['claims']
    assert claims['repair']['estimate'] == pytest.approx(0.75) and claims['repair']['confirmed']
    assert claims['extra']['strata'] == 2 and 'holm_adjusted_p' in claims['extra']
    bad = {**plan, 'primary': [{**plan['primary'][0], 'conditions': ['missing']}]}
    plan_path.write_text(json.dumps(bad))
    with pytest.raises(ValueError):
        run_confirmation(plan_path, 'confirm_bad', root)
