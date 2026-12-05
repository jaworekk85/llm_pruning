"""Executable semantics, genuine dependency, complete paired blocks and runner integration."""
import json
from dataclasses import replace
from unittest.mock import patch

import pytest
import torch

from experiments.icml2027.build_controlled_composition import build_dataset
from experiments.icml2027.composition_config import CompositionConfig
from experiments.icml2027.composition_controls import control_summary, reference_rows
from experiments.icml2027.controlled_composition import build_controlled_benchmark, solve, validate_controlled_benchmark
from experiments.icml2027.run_composition_screen import evaluate_episodes, make_calibration, preflight, run_screen, main


def config_for(tmp_path, family='lookup_lookup'):
    path = build_dataset(tmp_path / 'data', family=family, groups_per_split=2, fixture=True)
    assert b'\r\n' not in path.read_bytes()  # Cross-server fingerprints do not depend on OS.
    return CompositionConfig('controlled', path, 'offline-random', fixture_run=True,
        prompt_policy='plain_short_v1', max_new_tokens=2, max_eval_source_groups=1,
        retained_fractions=(1., .5), calibration_modes=('composed',), calibration_seeds=(7,),
        calibration_token_budget=64, bootstrap_samples=10)


@pytest.mark.parametrize('family', ['lookup_lookup', 'lookup_add'])
def test_dependency_invariance_shared_context_and_balanced_positions(family):
    episodes = validate_controlled_benchmark(build_controlled_benchmark(family=family, groups_per_split=8))
    blocks = {}
    for e in episodes.values():
        a = e['a']
        m = a.metadata
        intermediate, final = solve(m['symbolic_case'], family)
        assert a.target == str(intermediate) and e['composed'].target == str(final)
        assert all(r.prompt.startswith(m['shared_context'] + '\n') for r in e.values())
        assert all(10 <= int(r.target) < 100 for r in e.values())
        blocks.setdefault(m['source_group_id'], {})[m['case_role']] = e
    for block in blocks.values():
        ref = block['reference']['a'].metadata['symbolic_case']
        for role, e in block.items():
            case = e['a'].metadata['symbolic_case']
            if role == 'changed_target':
                assert dict(ref['entities'])[ref['target_entity']] != dict(case['entities'])[case['target_entity']]
                assert dict(ref['values']) == dict(case['values'])
                assert sum(dict(ref['entities'])[k] != v for k, v in case['entities']) == 2
                assert block['reference']['composed'].target != e['composed'].target
            elif role == 'changed_distractor':
                assert dict(ref['entities'])[ref['target_entity']] == dict(case['entities'])[case['target_entity']]
                assert sum(dict(ref['entities'])[k] != v for k, v in case['entities']) == 2
            elif role == 'reordered':
                assert dict(ref['entities']) == dict(case['entities']) and ref['entities'] != case['entities']
            elif role == 'renamed':
                assert not set(dict(ref['entities'])) & set(dict(case['entities']))
        assert len(block) == 5
    val = [e['a'] for e in episodes.values() if e['a'].split == 'validation' and e['a'].metadata['case_role'] == 'reference']
    assert {r.metadata['template_id'] for r in val} == {'rows', 'sentences'}
    assert {next(i for i, (name, _) in enumerate(r.metadata['symbolic_case']['entities'])
                if name == r.metadata['symbolic_case']['target_entity']) for r in val} == set(range(4))


def test_expanding_population_preserves_exact_existing_cases_and_splits():
    small = build_controlled_benchmark(groups_per_split=2, seed=11, namespace='reserved')
    large = {r.id: r for r in build_controlled_benchmark(groups_per_split=5, seed=11, namespace='reserved')}
    assert all(large[r.id] == r for r in small)
    new = build_controlled_benchmark(groups_per_split=2, seed=11, namespace='fresh')
    assert not {r.metadata['source_group_id'] for r in small} & {r.metadata['source_group_id'] for r in new}


@pytest.mark.parametrize('problem', ['missing_probe', 'wrong_question', 'wrong_context', 'wrong_label'])
def test_benchmark_audit_rejects_corrupted_semantics(problem):
    rows = build_controlled_benchmark(groups_per_split=1)
    if problem == 'missing_probe':
        rows = [r for r in rows if not (r.split == 'validation' and r.metadata['case_role'] == 'reordered')]
    else:
        i = next(i for i, r in enumerate(rows) if r.task == 'b')
        r = rows[i]
        if problem == 'wrong_question':
            # Keep B/template linked consistency while changing the task itself.
            old = r.metadata['staged_b_template']
            new = old.replace('What is the value of code', 'What is the code after')
            episode = r.metadata['episode_id']
            rows = [replace(x, prompt=new.format(intermediate=x.metadata['gold_intermediate']) if x.task == 'b' else x.prompt,
                            metadata={**x.metadata, 'staged_b_template': new})
                    if x.metadata['episode_id'] == episode else x for x in rows]
        elif problem == 'wrong_context':
            rows[i] = replace(r, prompt='No evidence.\n' + r.prompt)
        else:
            rows[i] = replace(r, target='99')
    with pytest.raises(ValueError):
        validate_controlled_benchmark(rows)


def test_group_cap_keeps_every_probe_and_calibration_uses_reference_only(tmp_path, tiny_loaded):
    config = config_for(tmp_path)
    episodes, discovery = preflight(config)
    assert len(episodes) == 5
    assert {e['a'].metadata['case_role'] for e in episodes.values()} == {
        'reference', 'changed_target', 'changed_distractor', 'reordered', 'renamed'}
    with pytest.raises(ValueError, match='cuts a source'):
        preflight(replace(config, max_eval_source_groups=None, max_eval_episodes=1))
    with pytest.raises(ValueError, match='not both'):
        replace(config, max_eval_episodes=1)
    _, ledger = make_calibration(tiny_loaded, discovery, config, 'mixed', 7)
    assert all(discovery[row['episode_id']]['a'].metadata['case_role'] == 'reference' for row in ledger)


def test_wrong_but_invariant_predictions_do_not_pass_controls(tmp_path, tiny_loaded):
    config = config_for(tmp_path)
    episodes, _ = preflight(config)
    gold = {r.prompt: r.target for e in episodes.values() for r in e.values()}
    with patch('experiments.icml2027.run_composition_screen.generate_short_answers',
               side_effect=lambda loaded, prompts, **kwargs: [gold[p] for p in prompts]):
        rows = evaluate_episodes(tiny_loaded, episodes, config)
    wrong = [{**row, 'correct': False, 'prediction': 999} for row in rows]
    report = control_summary(rows, wrong, seed=0, bootstrap_samples=10, confidence=.95)
    assert len(reference_rows(rows)) == 5
    assert report['paired_probe_groups'] == 1
    assert all(r['composed_pair_both_correct_rate'] == 0 for r in report['roles'].values())
    assert all(r['prediction_changed_rate_given_valid_pair'] == 0 for r in report['roles'].values())
    correct = control_summary(rows, rows, seed=0, bootstrap_samples=10, confidence=.95)
    assert correct['roles']['changed_target']['prediction_changed_rate_given_valid_pair'] == 1
    assert correct['roles']['changed_distractor']['prediction_changed_rate_given_valid_pair'] == 0


def test_random_model_screen_separates_reference_and_probes_and_restores(tmp_path, tiny_loaded):
    config = config_for(tmp_path)
    original = {name: p.clone() for name, p in tiny_loaded.model.named_parameters()}
    with patch('experiments.icml2027.run_composition_screen.load_model', return_value=tiny_loaded):
        output = run_screen(config, tmp_path / 'results')
    metrics = json.loads((output / 'metrics.json').read_text())
    assert all(m['episode_count'] == 1 and m['source_group_count'] == 1 for m in metrics)
    assert all(m['behavioral_controls']['paired_probe_groups'] == 1 for m in metrics)
    assert all(len(m['behavioral_controls']['roles']) == 4 for m in metrics)
    assert all(m['cohort'] == 'reference_cases_only' for m in metrics)
    assert all(torch.equal(p, original[name]) for name, p in tiny_loaded.model.named_parameters())
    assert json.loads((output / 'manifest.json').read_text())['status'] == 'complete'


def test_baseline_only_cli_never_constructs_pruner(tmp_path, tiny_loaded, monkeypatch, capsys):
    config = config_for(tmp_path)
    path = tmp_path / 'config.json'
    path.write_text(json.dumps(config.to_dict()), encoding='utf-8')
    monkeypatch.setattr('sys.argv', ['screen', '--config', str(path), '--results-root', str(tmp_path / 'results'), '--baseline-only'])
    with patch('experiments.icml2027.run_composition_screen.load_model', return_value=tiny_loaded), \
         patch('experiments.icml2027.run_composition_screen.WandaPruning') as pruner:
        main()
        pruner.assert_not_called()
    output = tmp_path / 'results/controlled_dense'
    metrics = json.loads((output / 'metrics.json').read_text())
    assert len(metrics) == 1 and metrics[0]['retained_fraction'] == 1
    assert len(capsys.readouterr().out.splitlines()) <= 40


V1_SHA = {'lookup_lookup': '581e54ee', 'lookup_add': 'f352a146'}


@pytest.mark.parametrize('family', ['lookup_lookup', 'lookup_add'])
def test_default_difficulty_reproduces_documented_v1_bytes(family):
    import hashlib
    from dataclasses import asdict
    records = build_controlled_benchmark(family=family)
    data = ''.join(json.dumps(asdict(r), ensure_ascii=False, allow_nan=False) + '\n' for r in records).encode()
    assert hashlib.sha256(data).hexdigest().startswith(V1_SHA[family])
    assert all('filler' not in r.metadata['symbolic_case'] for r in records)


@pytest.mark.parametrize('family', ['lookup_lookup', 'lookup_add'])
def test_filler_is_paired_nested_lure_free_and_irrelevant(family):
    base = validate_controlled_benchmark(build_controlled_benchmark(family=family, groups_per_split=4))
    small = validate_controlled_benchmark(build_controlled_benchmark(family=family, groups_per_split=4, filler=8))
    large = validate_controlled_benchmark(build_controlled_benchmark(family=family, groups_per_split=4, filler=16))
    assert len(base) == len(small) == len(large)
    for key, episode in base.items():
        group = episode['a'].metadata['source_group_id']
        role = episode['a'].metadata['case_role']
        s = small[f'{group}.filler8.{role}']
        l = large[f'{group}.filler16.{role}']
        case, s_case, l_case = (e['a'].metadata['symbolic_case'] for e in (episode, s, l))
        assert {k: v for k, v in s_case.items() if k != 'filler'} == case  # same base case
        assert l_case['filler'][:8] == s_case['filler'] and len(l_case['filler']) == 16
        task_numbers = {n for pair in (*case['entities'], *case['values']) for n in pair if type(n) is int}
        assert not {n for _, n in l_case['filler']} & task_numbers
        assert all(e[v].target == episode[v].target for e in (s, l) for v in episode)
        assert all(name in l['composed'].prompt for name, _ in l_case['filler'])
        assert s['a'].difficulty == '4_entities_8_filler'
        assert len(l['composed'].prompt) > len(s['composed'].prompt) > len(episode['composed'].prompt)


def test_many_items_have_equal_length_names_and_balanced_design():
    records = build_controlled_benchmark(groups_per_split=32, items=16)
    episodes = validate_controlled_benchmark(records)
    reference = [e['a'] for e in episodes.values() if e['a'].metadata['case_role'] == 'reference']
    names = {n for r in reference for n, _ in r.metadata['symbolic_case']['entities']}
    assert len({len(n) for n in names}) == 1
    positions = [[n for n, _ in r.metadata['symbolic_case']['entities']].index(
        r.metadata['symbolic_case']['target_entity']) for r in reference if r.split == 'validation']
    assert sorted(positions) == sorted(list(range(16)) * 2)
    for bad in ({'items': 17}, {'filler': 49}, {'filler': -1}, {'filler': True}):
        with pytest.raises(ValueError):
            build_controlled_benchmark(groups_per_split=1, **bad)


@pytest.mark.parametrize('problem', ['lure', 'reused_name', 'probe_mismatch'])
def test_filler_audit_rejects_lures_and_inconsistent_blocks(problem):
    records = build_controlled_benchmark(groups_per_split=1, filler=4)
    target = records[0].metadata['symbolic_case']
    if problem == 'lure':
        bad = {**target, 'filler': [(target['filler'][0][0], target['entities'][0][1]), *target['filler'][1:]]}
    elif problem == 'reused_name':
        bad = {**target, 'filler': [(target['entities'][0][0], target['filler'][0][1]), *target['filler'][1:]]}
    else:
        bad = {**target, 'filler': target['filler'][:3]}
    episode = records[0].metadata['episode_id']
    from experiments.icml2027.controlled_composition import _records
    m = records[0].metadata
    fresh = {r.task: r for r in _records(bad, m['task_family'], m['template_id'], m['source_group_id'],
                                          m['case_role'], records[0].split, m['builder_seed'], False)}
    tampered = [fresh[r.task] if r.metadata['episode_id'] == episode else r for r in records]
    with pytest.raises(ValueError):
        validate_controlled_benchmark(tampered)


@pytest.mark.parametrize('family', ['lookup_lookup', 'lookup_add'])
def test_answer_cue_style_changes_wording_only_and_matches_staged_cue(family):
    from experiments.icml2027.controlled_composition import ANSWER_CUES
    plain = validate_controlled_benchmark(build_controlled_benchmark(family=family, groups_per_split=2))
    cued = validate_controlled_benchmark(build_controlled_benchmark(
        family=family, groups_per_split=2, question_style='answer_cue_v1'))
    cues = ANSWER_CUES[family]
    assert len(plain) == len(cued)
    for episode in plain.values():
        m = episode['a'].metadata
        c = cued[f"{m['source_group_id']}.answer_cue_v1.{m['case_role']}"]
        assert c['a'].metadata['symbolic_case'] == m['symbolic_case']
        assert all(c[v].target == episode[v].target for v in episode)
        assert c['a'].prompt == episode['a'].prompt + ' ' + cues['a']
        assert c['composed'].prompt == episode['composed'].prompt + ' ' + cues['b']
        assert c['b'].prompt == episode['b'].prompt + ' ' + cues['b']
        assert c['a'].metadata['staged_b_template'].endswith(' ' + cues['b'])
        assert c['oracle'].prompt.startswith(c['composed'].prompt + '\n')
        assert c['a'].metadata['question_style'] == 'answer_cue_v1'
        assert 'question_style' not in m
    with pytest.raises(ValueError):
        build_controlled_benchmark(groups_per_split=1, question_style='unknown')


def test_direct_b_style_changes_only_lookup_add_b_wording():
    plain = validate_controlled_benchmark(build_controlled_benchmark(family='lookup_add', groups_per_split=2))
    direct = validate_controlled_benchmark(build_controlled_benchmark(
        family='lookup_add', groups_per_split=2, question_style='direct_b_v1'))
    assert len(plain) == len(direct)
    for episode in plain.values():
        m = episode['a'].metadata
        d = direct[f"{m['source_group_id']}.direct_b_v1.{m['case_role']}"]
        assert d['a'].metadata['symbolic_case'] == m['symbolic_case']
        assert all(d[v].target == episode[v].target for v in episode)
        assert all(d[v].prompt == episode[v].prompt for v in ('a', 'composed', 'oracle'))
        addend = m['symbolic_case']['addend']
        assert d['b'].prompt == f"{m['shared_context']}\nWhat is {addend} plus {m['gold_intermediate']}?"
        assert d['a'].metadata['staged_b_template'].endswith(f"What is {addend} plus {{intermediate}}?")
        assert d['a'].metadata['question_style'] == 'direct_b_v1'
    with pytest.raises(ValueError):
        build_controlled_benchmark(family='lookup_lookup', groups_per_split=1, question_style='direct_b_v1')


def test_validator_rejects_mixed_question_styles_within_episode():
    records = build_controlled_benchmark(groups_per_split=1, question_style='answer_cue_v1')
    episode = records[0].metadata['episode_id']
    tampered = [replace(r, metadata={k: v for k, v in r.metadata.items() if k != 'question_style'})
                if r.metadata['episode_id'] == episode and r.task == 'b' else r for r in records]
    with pytest.raises(ValueError):
        validate_controlled_benchmark(tampered)


def test_discovery_split_is_dense_baseline_only(tmp_path, tiny_loaded):
    config = replace(config_for(tmp_path), split='discovery')
    with pytest.raises(ValueError, match='dense only'):
        run_screen(config, tmp_path / 'results')
    assert not (tmp_path / 'results').exists()


@pytest.mark.parametrize('family', ['lookup_lookup', 'lookup_add'])
def test_error_analysis_features_match_rendered_context(family):
    from dataclasses import asdict
    from experiments.icml2027.analyze_composition_errors import episode_features
    records = [asdict(r) for r in build_controlled_benchmark(family=family, groups_per_split=8)
               if r.metadata['case_role'] == 'reference' and r.metadata['variant'] == 'composed']
    for record in records:
        m = record['metadata']
        f = episode_features(record)
        lines = m['shared_context'].split('\n')
        entity_line = next(i for i, line in enumerate(lines) if m['symbolic_case']['target_entity'] in line)
        assert f['rows_layout'] == (m['template_id'] == 'rows')
        assert lines[entity_line].split()[0] == m['symbolic_case']['entities'][f['entity_pos']][0]
        if family == 'lookup_lookup':
            code = m['gold_intermediate']
            value_line = next(i for i, line in enumerate(lines)
                              if line.startswith(f'Code {code} has') or line.startswith(f'{code} |'))
            assert f['hop_lines'] == value_line - entity_line
        else:
            assert f['carry'] == m['carry']


def test_calibration_dataset_supplies_discovery_and_is_locked(tmp_path):
    base = config_for(tmp_path)
    other = build_dataset(tmp_path / 'filler', family='lookup_lookup', groups_per_split=2, fixture=True, filler=3)
    config = replace(base, dataset_path=other, calibration_dataset_path=base.dataset_path)
    selected, discovery = preflight(config)
    assert all('.filler3' in e['a'].metadata['source_group_id'] for e in selected.values())
    assert discovery and all('.filler' not in e['a'].metadata['source_group_id'] for e in discovery.values())
    assert all(e['a'].split == 'discovery' for e in discovery.values())
    protocol = config.protocol()
    assert protocol['calibration_dataset_sha256'] != protocol['dataset_sha256']
    assert 'calibration_dataset_sha256' not in base.protocol()
    assert config.to_dict()['calibration_dataset_path'] == str(base.dataset_path)
    add = build_dataset(tmp_path / 'add', family='lookup_add', groups_per_split=2, fixture=True)
    with pytest.raises(ValueError, match='same benchmark and task family'):
        preflight(replace(base, calibration_dataset_path=add))
