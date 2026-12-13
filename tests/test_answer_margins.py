"""Closed-set answer margins, margin-adjusted contrasts and the composition scripts."""
import csv
import json
import random
from unittest.mock import patch

import pytest

from experiments.icml2027.analyze_composition_margins import run_analysis
from experiments.icml2027.build_controlled_composition import build_dataset
from experiments.icml2027.composition_config import CompositionConfig
from experiments.icml2027.compute_composition_margins import candidate_numbers, reference_records, run_margins
from experiments.icml2027.run_composition_screen import run_screen
from llm_pruning.answer_margins import answer_margins
from llm_pruning.answer_probes import AnswerExample, answer_nll
from llm_pruning.margin_analysis import (cluster_bootstrap, firth_logistic_fit, logistic_fit, margin_adjusted_effect,
                                         margin_matched_contrast, quantile_edges)


def test_margin_equals_gold_minus_best_alternative(tiny_loaded):
    examples = [AnswerExample('x', 'Q: 1+1?\nA:', ' 2', 'a', 'g1'), AnswerExample('y', 'Pick:', ' 7', 'b', 'g2')]
    alternatives = {'x': [' 3', ' 11'], 'y': [' 8']}
    margins = answer_margins(tiny_loaded, examples, alternatives, add_special_tokens=False, batch_size=2)
    for example, margin in zip(examples, margins):
        options = [example.answer, *alternatives[example.id]]
        nll = answer_nll(tiny_loaded, [AnswerExample(f'{example.id}{i}', example.prompt, o, 'l', 'c')
                                       for i, o in enumerate(options)], add_special_tokens=False)
        best = min(range(1, len(options)), key=lambda i: nll[i])
        assert margin.margin == pytest.approx(nll[best] - nll[0], abs=1e-9)
        assert margin.best_alternative == options[best] and margin.candidate_count == len(options) - 1
    for bad in ({'x': [' 2'], 'y': [' 8']}, {'x': [], 'y': [' 8']}, {'x': [' 3', ' 3'], 'y': [' 8']}, {'x': [' 3']}):
        with pytest.raises(ValueError):
            answer_margins(tiny_loaded, examples, bad, add_special_tokens=False)


def _synthetic(extra, seed=0, n=400):
    """Failure probability depends on margin only, plus ``extra`` for targets."""
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        is_target = i % 2 == 0
        margin = rng.uniform(-1, 2) if is_target else rng.uniform(0, 3)  # targets are weaker
        fail = min(1.0, max(0.0, 0.6 - 0.2 * margin + (extra if is_target else 0)))
        rows.append({'cluster': f'g{i // 2}', 'margin': margin, 'is_target': is_target,
                     'dense_correct': 1, 'pruned_correct': int(rng.random() >= fail)})
    return rows


def test_margin_controls_remove_pure_difficulty_effect_and_keep_real_one():
    null = _synthetic(0.0)
    edges = quantile_edges([r['margin'] for r in null], 5)
    assert len(edges) == 4
    result = margin_matched_contrast(null, edges)
    assert result['raw_difference'] > 0.15  # weaker targets fail more without any extra effect
    assert abs(result['estimate']) < 0.1 and 0 < result['matched_target_fraction'] <= 1
    assert abs(margin_adjusted_effect(null)['coefficient']) < 0.5
    real = _synthetic(0.3, seed=1)
    assert margin_matched_contrast(real, edges)['estimate'] > 0.15
    assert margin_adjusted_effect(real)['coefficient'] > 0.8
    first = cluster_bootstrap(real, lambda r: margin_matched_contrast(r, edges)['estimate'], samples=50, seed=3)
    again = cluster_bootstrap(real, lambda r: margin_matched_contrast(r, edges)['estimate'], samples=50, seed=3)
    assert first == again and first['ci_low'] <= first['estimate'] <= first['ci_high'] and first['clusters'] == 200


def test_degenerate_inputs_are_explicit():
    rows = [{'cluster': 'g', 'margin': 1.0, 'is_target': True, 'dense_correct': 1, 'pruned_correct': 1},
            {'cluster': 'h', 'margin': 5.0, 'is_target': False, 'dense_correct': 1, 'pruned_correct': 1}]
    assert margin_adjusted_effect(rows)['status'] == 'not_estimable'
    import math
    assert math.isnan(margin_matched_contrast(rows, [3.0])['estimate'])  # no shared bin
    assert margin_matched_contrast(rows, [3.0])['matched_target_fraction'] == 0
    beta, converged = logistic_fit([[1, 0], [1, 1], [1, 0], [1, 1]], [0, 1, 1, 0])
    assert converged and abs(beta[1]) < 1e-6
    for bad in ([], [{**rows[0], 'is_target': 1}], [{**rows[0], 'margin': float('nan')}]):
        with pytest.raises(ValueError):
            margin_adjusted_effect(bad)


def test_firth_matches_haldane_2x2_and_stays_finite_under_separation():
    # One binary covariate: the Firth estimate equals the log odds ratio with 0.5 added to each cell.
    x, y = [], []
    for group, fails, total in ((0, 2, 50), (1, 9, 40)):
        x += [[1.0, float(group)]] * total
        y += [1] * fails + [0] * (total - fails)
    beta, converged = firth_logistic_fit(x, y)
    import math
    expected = math.log(((9.5) / (31.5)) / ((2.5) / (48.5)))
    assert converged and abs(beta[1] - expected) < 1e-6
    # Reference chain never fails: ridge drifts far, Firth stays finite and flagged sparse.
    rows = [{'cluster': f'g{i}', 'margin': float(i % 7), 'is_target': i % 2 == 0, 'dense_correct': 1,
             'pruned_correct': 0 if (i % 2 == 0 and i % 6 == 0) else 1} for i in range(240)]
    firth = margin_adjusted_effect(rows)
    ridge = margin_adjusted_effect(rows, method='ridge')
    assert firth['method'] == 'firth' and 'sparse_events' in firth['status']
    assert firth['reference_failures'] == 0 and firth['target_failures'] == 40
    assert 0 < firth['coefficient'] < ridge['coefficient']
    with pytest.raises(ValueError):
        margin_adjusted_effect(rows, method='lasso')


@pytest.mark.parametrize('family', ['lookup_lookup', 'lookup_add'])
def test_candidates_are_rendered_numbers_without_gold(tmp_path, family):
    path = build_dataset(tmp_path / 'data', family=family, groups_per_split=2, filler=2, fixture=True)
    config = CompositionConfig('m', path, 'offline-random', fixture_run=True, max_eval_source_groups=1,
                               calibration_token_budget=64, bootstrap_samples=10)
    for record in reference_records(config):
        numbers = candidate_numbers(record)
        assert int(record.target) not in numbers and len(numbers) == len(set(numbers))
        context = record.metadata['shared_context']
        rendered = [n for n in numbers if str(n) in context]
        if family == 'lookup_lookup':
            assert rendered == numbers  # every candidate appears in the evidence
        else:
            assert len(numbers) >= len(rendered) >= len(record.metadata['symbolic_case']['entities'])


def test_margin_and_analysis_scripts_align_with_screen(tmp_path, tiny_loaded):
    path = build_dataset(tmp_path / 'data', groups_per_split=2, fixture=True)
    config = CompositionConfig('controlled', path, 'offline-random', fixture_run=True,
        prompt_policy='plain_short_v1', max_new_tokens=2, max_eval_source_groups=2,
        retained_fractions=(1., .5), calibration_modes=('composed',), calibration_seeds=(7,),
        calibration_token_budget=64, bootstrap_samples=10)
    root = tmp_path / 'results'
    with patch('experiments.icml2027.run_composition_screen.load_model', return_value=tiny_loaded):
        screen = run_screen(config, root)
    with patch('experiments.icml2027.compute_composition_margins.load_model', return_value=tiny_loaded):
        margins = run_margins(config, 'margins', root)
    with (margins / 'margins.csv').open(encoding='utf-8') as handle:
        rows = list(csv.DictReader(handle))
    assert {r['variant'] for r in rows} == {'a', 'b', 'composed', 'oracle'} and len(rows) == 8
    assert len((margins / 'summary.md').read_text(encoding='utf-8').splitlines()) <= 40
    output = run_analysis(margins, screen, 'margin_analysis', root, n_bins=2, bootstrap_samples=20)
    analysis = json.loads((output / 'analysis.json').read_text(encoding='utf-8'))
    assert list(analysis['conditions']) == ['composed_seed7_retained0.5']
    assert analysis['conditions']['composed_seed7_retained0.5']['episode_count'] == 2
    assert json.loads((output / 'manifest.json').read_text())['status'] == 'complete'
    frozen = run_analysis(margins, screen, 'margin_frozen', root, edges_from=output / 'analysis.json',
                          bootstrap_samples=5)
    assert json.loads((frozen / 'analysis.json').read_text())['edges'] == analysis['edges']
    with pytest.raises(FileExistsError):
        run_analysis(margins, screen, 'margin_analysis', root)
    manifest = json.loads((margins / 'manifest.json').read_text())
    manifest['dataset']['sha256'] = 'different'
    (margins / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
    with pytest.raises(ValueError, match='dataset_sha256'):
        run_analysis(margins, screen, 'mismatch', root)


def test_shared_prompt_nll_matches_full_sequence_scoring(tiny_loaded):
    from llm_pruning.answer_margins import alias_set_margin, shared_prompt_nll
    prompt, answers = 'Q: capital?\nA:', [' Paris', ' R', ' Rome and more', ' Bern']
    shared = shared_prompt_nll(tiny_loaded, prompt, answers, add_special_tokens=False, batch_size=3)
    full = answer_nll(tiny_loaded, [AnswerExample(f'e{i}', prompt, a, 'l', 'c') for i, a in enumerate(answers)],
                      add_special_tokens=False)
    assert shared == pytest.approx(full, abs=1e-4)
    margin = alias_set_margin(tiny_loaded, prompt, [' Paris', ' R'], [' Rome and more', ' Bern'],
                              add_special_tokens=False, batch_size=2)
    assert margin.margin == pytest.approx(min(full[2:]) - min(full[:2]), abs=1e-4)
    assert margin.candidate_count == 2
    with pytest.raises(ValueError):
        alias_set_margin(tiny_loaded, prompt, [' Paris'], [' Paris'], add_special_tokens=False)
