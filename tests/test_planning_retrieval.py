"""Host-only retrieval and frozen-plan checks; no models, network or execution."""
from copy import deepcopy
from pathlib import Path
import json

import pytest

from taskpilot import planning
from taskpilot.contracts import ContractError
from taskpilot.planning_retrieval import retrieve_candidates, terms
from test_batch_planning import example, Fake, response, run, write_ref, no_network


def documents(tmp_path, terminal=False):
    path, config, taxonomy, batch_plan = example(tmp_path, terminal)
    profile = json.loads(open(config['profile_ref']['path']).read())
    catalog = json.loads(open(config['catalog_ref']['path']).read())
    return path, config, taxonomy, batch_plan, profile, catalog


def test_dynamic_terminal_types_retrieve_without_benchmark_assumptions(tmp_path):
    _, _, taxonomy, _, profile, catalog = documents(tmp_path, terminal=True)
    before = deepcopy((taxonomy, profile, catalog))
    result = retrieve_candidates(taxonomy, profile, catalog)
    assert not result['coverage_gaps'] and len(result['by_type']) == 3
    assert [r['candidates'][0]['environment_id'] for r in result['by_type']] == ['env-0', 'env-1', 'env-2']
    assert (taxonomy, profile, catalog) == before
    assert result['by_type'][0]['candidates'][0]['readiness'] == 'unknown'


def test_retrieval_is_bounded_deterministic_and_keeps_positive_matches(tmp_path):
    _, _, taxonomy, _, profile, catalog = documents(tmp_path)
    original = catalog['environments']
    catalog['environments'] = [dict(deepcopy(original[i % 2]), environment_id=f'item-{i:03}') for i in range(100)]
    a = retrieve_candidates(taxonomy, profile, catalog)
    catalog['environments'].reverse()
    b = retrieve_candidates(taxonomy, profile, catalog)
    assert a == b and all(len(r['candidates']) == 50 for r in a['by_type'])
    assert all(c['score'] > 0 and c['matched_terms'] for r in a['by_type'] for c in r['candidates'])
    assert all(r['positive_matches'] == 50 for r in a['by_type'])


def test_blocked_and_wrong_adapter_candidates_never_return(tmp_path):
    _, _, taxonomy, _, profile, catalog = documents(tmp_path)
    bad = dict(deepcopy(catalog['environments'][0]), environment_id='blocked', readiness='blocked')
    other = dict(deepcopy(catalog['environments'][0]), environment_id='wrong-adapter', adapter_id='another')
    catalog['environments'] += [bad, other]
    result = retrieve_candidates(taxonomy, profile, catalog)
    assert result['eligible_environments'] == 2
    assert {c['environment_id'] for r in result['by_type'] for c in r['candidates']} == {'env-0', 'env-1'}


def test_opaque_ids_and_source_paths_are_not_search_documents(tmp_path):
    _, _, taxonomy, _, profile, catalog = documents(tmp_path)
    for row in catalog['environments']:
        row.update(description='Quasar telemetry', capabilities=['Proton counting'])
        row['environment_id'] = row['environment_id'] + '-value-semantics-protocol-boundaries'
        row['source_ref']['path'] = '/value/semantics/protocol/boundaries'
    result = retrieve_candidates(taxonomy, profile, catalog)
    assert len(result['coverage_gaps']) == len(taxonomy['types'])
    assert all(not row['candidates'] for row in result['by_type'])


@pytest.mark.parametrize('limit', [0, 301, True, '20'])
def test_invalid_candidate_limit_rejected(tmp_path, limit):
    _, _, taxonomy, _, profile, catalog = documents(tmp_path)
    with pytest.raises(ContractError):
        retrieve_candidates(taxonomy, profile, catalog, per_type=limit)


def test_gap_blocks_before_allocation_model_request(tmp_path):
    path, config, taxonomy, _, _, catalog = documents(tmp_path)
    for row in catalog['environments']:
        row.update(description='Quasar telemetry', capabilities=['Proton counting'])
    config['catalog_ref'] = write_ref(tmp_path/'catalog.json', catalog)
    write_ref(path, config)
    fake = Fake(response(taxonomy))
    with pytest.raises(ContractError): planning.plan(path, tmp_path/'output', transport=fake)
    assert len(fake.calls) == 1
    assert json.loads((tmp_path/'output/candidate-retrieval.json').read_text())['coverage_gaps']
    assert not (tmp_path/'output/manifest.json').exists()


def test_model_cannot_select_another_types_candidate(tmp_path):
    path, _, taxonomy, batch_plan, _, _ = documents(tmp_path)
    batch_plan['directions'][0]['environment_ids'] = ['env-1']
    fake = Fake(response(taxonomy), response(batch_plan))
    with pytest.raises(ContractError): planning.plan(path, tmp_path/'output', transport=fake)
    assert len(fake.calls) == 2 and not (tmp_path/'output/manifest.json').exists()


def test_retrieval_tampering_rejected_even_with_rehashed_references(tmp_path):
    receipt, _, _, _, _ = run(tmp_path)
    ref = receipt['manifest_ref']
    manifest = json.loads(open(ref['path']).read())
    report_ref = manifest['retrieval_ref']
    report = json.loads(open(report_ref['path']).read())
    report['by_type'][0]['candidates'][0]['score'] += 1
    manifest['retrieval_ref'] = write_ref(Path(report_ref['path']), report)
    changed = write_ref(Path(ref['path']), manifest)
    with pytest.raises(ContractError, match='retrieval differs'):
        planning.load_manifest(changed)


def test_legacy_manifest_without_retrieval_remains_loadable(tmp_path):
    receipt, _, _, taxonomy, _ = run(tmp_path)
    ref = receipt['manifest_ref'];path = Path(ref['path'])
    manifest = json.loads(path.read_text());manifest.pop('retrieval_ref')
    assert planning.load_manifest(write_ref(path, manifest))['taxonomy'] == taxonomy


def test_camel_case_and_metadata_noise_tokenization():
    assert terms('tests/test_APIContract_valueSemantics.py') == ['api', 'contract', 'value', 'semantics']
