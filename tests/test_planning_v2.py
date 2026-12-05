"""Doc 80: real host orchestration with injected model transport, no network/GPU."""
from copy import deepcopy
import json
from pathlib import Path
import random
import threading
import time

import pytest

from taskpilot import planning
from taskpilot.contracts import ContractError
from taskpilot.generation import planned
from taskpilot.planning_pools import DEFAULT_SAMPLING, probabilities
from taskpilot.planning_v2 import local_counter
from test_batch_planning import example, response, write_ref
from test_generation import author
from test_refinement import round_setup


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    import socket
    def forbidden(*a, **kw):
        raise AssertionError('Real network forbidden')
    monkeypatch.setattr(socket, 'create_connection', forbidden)
    monkeypatch.setattr(planning, 'http_transport', forbidden)


def fixture(tmp_path, *, terminal=False, limit=300):
    path, cfg, taxonomy, allocation = example(tmp_path, terminal)
    cfg.update(schema_version=2, candidates_per_type=limit, sampling=deepcopy(DEFAULT_SAMPLING),
               token_budget=dict(tokenizer_path=str(tmp_path), context_tokens=131072))
    write_ref(path, cfg)
    allocation['schema_version'] = 2
    for d in allocation['directions']:
        del d['environment_ids']
    return path, cfg, taxonomy, allocation


class Model:
    def __init__(self, taxonomy, allocation, *, barrier=None, mutate=None, decision='recommended'):
        self.taxonomy, self.allocation = taxonomy, allocation
        self.barrier, self.mutate, self.decision = barrier, mutate, decision
        self.calls = []
        self.lock = threading.Lock()

    def __call__(self, payload, config, credential):
        data = json.loads(payload['messages'][1]['content'])['data']
        system = payload['messages'][0]['content']
        stage = 'A' if 'Stage A:' in system else 'B' if 'Stage B:' in system else 'C'
        with self.lock:
            self.calls.append((stage, deepcopy(data)))
        if stage == 'A':
            result = deepcopy(self.taxonomy)
        elif stage == 'B':
            if self.barrier:
                self.barrier.wait(timeout=5)
            result = dict(schema_version=1, type_id=data['task_type']['type_id'],
                assessments=[dict(environment_id=e['environment_id'], decision=self.decision,
                    reason='Synthetic explicit evidence') for e in data['candidates']],
                capability_summary=['Public behavior'], limitations=['Metadata only, not certified'])
        else:
            result = deepcopy(self.allocation)
        if self.mutate:
            result = self.mutate(stage, data, result)
        return response(result)


def run_v2(path, root, model, count=lambda payload: 100):
    return planning.plan(path, root, transport=model, token_counter=count)


@pytest.mark.parametrize('terminal', [False, True])
def test_concurrent_directions_global_c_and_automatic_report(tmp_path, terminal):
    path, cfg, tax, allocation = fixture(tmp_path, terminal=terminal)
    model = Model(tax, allocation, barrier=threading.Barrier(len(tax['types'])))
    receipt = run_v2(path, tmp_path/'out', model)
    assert receipt['request_count'] == len(tax['types']) + 2
    assert receipt['status'] == 'completed'
    assert receipt['token_budget_verified'] is True
    graph = planning.load_manifest(receipt['manifest_ref'])
    assert graph['manifest']['schema_version'] == 2
    assert model.calls[0][0] == 'A' and model.calls[-1][0] == 'C'
    for stage, data in model.calls:
        if stage == 'B':
            assert set(data) == {'task_type', 'candidates'}
            assert all('source_ref' not in e for e in data['candidates'])
        if stage == 'C':
            assert 'catalog' not in data and 'targets' not in data and 'candidate_sets_by_type' not in data
            assert len(data['environment_summary']['directions']) == len(tax['types'])
    metrics = json.loads((tmp_path/'out/metrics.json').read_text())
    assert metrics['peak_requests'] == len(tax['types'])
    assert len(metrics['stages']) == receipt['request_count']
    text = Path(receipt['report_path']).read_text()
    assert '无需人工确认' in text and '单优先环境' in text
    for d in allocation['directions']:
        assert d['author_brief'] in text
    assert (tmp_path/'out').stat().st_mode & 0o777 == 0o700
    assert all(f.stat().st_mode & 0o777 == 0o600 for f in (tmp_path/'out').rglob('*') if f.is_file())


def test_top300_full_catalog_exploration_and_direction_local_exclusion(tmp_path):
    path, cfg, tax, allocation = fixture(tmp_path)
    catpath = Path(cfg['catalog_ref']['path'])
    catalog = json.loads(catpath.read_text())
    prototype = catalog['environments'][0]
    catalog['environments'] = [dict(deepcopy(prototype), environment_id=f'env-{i:04}',
        description='Value semantics Protocol boundaries', capabilities=['Value semantics Protocol boundaries'])
        for i in range(700)]
    cfg['catalog_ref'] = write_ref(catpath, catalog)
    write_ref(path, cfg)
    def mutate(stage, data, result):
        if stage == 'B' and result['type_id'] == tax['types'][0]['type_id']:
            result['assessments'][0]['decision'] = 'incompatible'
            result['assessments'][1]['decision'] = 'uncertain'
        return result
    model = Model(tax, allocation, mutate=mutate)
    graph = planning.load_manifest(run_v2(path, tmp_path/'out', model)['manifest_ref'])
    pools = {p['type_id']: p for p in graph['pools']['directions']}
    a, b = [pools[t['type_id']] for t in tax['types']]
    assert [len(d['candidates']) for stage, d in model.calls if stage == 'B'] == [300, 300]
    assert len(a['priority']) == 298 and len(a['excluded']) == 1 and len(a['exploration']) == 401
    assert a['excluded'][0] in b['priority']  # No cross-direction dedup or exclusion.
    assert not set(a['priority']) & set(a['exploration'])
    assert len(set(a['priority'] + a['exploration'] + a['excluded'])) == 700
    assert 'env-0699' in a['exploration']  # Outside top300 is still eligible.


@pytest.mark.parametrize('n,expected', [(2,.02),(20,.2),(49,.49),(50,.5),(100,.5),(250,.5),(251,.502),(300,.6)])
def test_probability_bounds(n, expected):
    p = probabilities(n, 4708-n, DEFAULT_SAMPLING)
    assert p['priority_probability'] == pytest.approx(expected)
    assert .002 <= p['priority_environment_probability'] <= .01
    assert n*p['priority_environment_probability']+(4708-n)*p['exploration_environment_probability'] == pytest.approx(1)


def test_empty_pools_and_invalid_mass():
    assert probabilities(0, 10, DEFAULT_SAMPLING)['exploration_environment_probability'] == .1
    assert probabilities(2, 0, DEFAULT_SAMPLING)['priority_environment_probability'] == .5
    assert probabilities(0, 0, DEFAULT_SAMPLING)['fallback'] == 'both_empty'
    with pytest.raises(ContractError): probabilities(500, 1, DEFAULT_SAMPLING)
    with pytest.raises(ContractError): probabilities(2, 2, dict(priority_mass=.5,priority_min=.1,priority_max=.01))


def test_zero_lexical_match_skips_b_without_random_fallback_or_blocking(tmp_path):
    path, cfg, tax, allocation = fixture(tmp_path)
    catpath = Path(cfg['catalog_ref']['path'])
    cat = json.loads(catpath.read_text())
    for e in cat['environments']:
        e.update(description='zzzzzz', capabilities=['qqqqqq'])
    cfg['catalog_ref'] = write_ref(catpath, cat); write_ref(path,cfg)
    model = Model(tax,allocation)
    graph = planning.load_manifest(run_v2(path,tmp_path/'out',model)['manifest_ref'])
    assert [s for s,d in model.calls] == ['A','C']
    assert all(not p['priority'] and len(p['exploration']) == 2 for p in graph['pools']['directions'])


@pytest.mark.parametrize('mutation', ['wrong-type','bad-quota'])
def test_protocol_failure_never_commits_or_silently_degrades(tmp_path, mutation):
    path,cfg,tax,allocation=fixture(tmp_path)
    def mutate(stage,data,result):
        if stage=='B':
            if mutation=='missing': result['assessments']=[]
            if mutation=='duplicate': result['assessments']*=2
            if mutation=='extra': result['assessments'][0]['environment_id']='intruder'
            if mutation=='wrong-type': result['type_id']='absent'
        if stage=='C':
            if mutation=='bad-quota': result['directions'][0]['quota']=100
            if mutation=='gaps': result['coverage_gaps']=[dict(type_id=tax['types'][0]['type_id'],reason='Genuine gap')]
        return result
    model=Model(tax,allocation,mutate=mutate)
    with pytest.raises(ContractError): run_v2(path,tmp_path/'out',model)
    assert not (tmp_path/'out/manifest.json').exists()
    assert (tmp_path/'out/failure.json').exists() and (tmp_path/'out/plan.md').exists()
    if mutation not in ('bad-quota','gaps'): assert not any(s=='C' for s,d in model.calls)


def test_dispatched_sibling_evidence_survives_failure(tmp_path):
    path,cfg,tax,allocation=fixture(tmp_path)
    barrier=threading.Barrier(2)
    base=Model(tax,allocation,barrier=barrier)
    def transport(payload,config,key):
        data=json.loads(payload['messages'][1]['content'])['data']
        result=base(payload,config,key)
        if 'task_type' in data:
            if data['task_type']['type_id']==tax['types'][0]['type_id']:
                raise RuntimeError('private transport detail')
            time.sleep(.05)
        return result
    with pytest.raises(ContractError): run_v2(path,tmp_path/'out',transport)
    assert len(list((tmp_path/'out/stage-b').glob('*/timing.json')))==2
    assert len(list((tmp_path/'out/stage-b').glob('*/result.json')))==1
    assert not (tmp_path/'out/stage-c').exists()
    assert all('private transport detail' not in p.read_text() for p in (tmp_path/'out').rglob('*') if p.is_file())


def test_token_overflow_fails_before_transport(tmp_path):
    path,cfg,tax,allocation=fixture(tmp_path)
    model=Model(tax,allocation)
    with pytest.raises(ContractError): run_v2(path,tmp_path/'out',model,count=lambda p:131000)
    assert model.calls==[]
    assert json.loads((tmp_path/'out/metrics.json').read_text())['token_budget_verified'] is False
    assert json.loads((tmp_path/'out/stage-a/timing.json').read_text())['request_sent'] is False


def test_taxonomy_reuse_checks_public_statements_but_refreshes_evidence(tmp_path):
    path,cfg,tax,allocation=fixture(tmp_path)
    old=json.loads(Path(cfg['targets_ref']['path']).read_text())
    oldref=write_ref(tmp_path/'old-targets.json',old)
    cfg['taxonomy_reuse']=dict(taxonomy_ref=write_ref(tmp_path/'reuse.json',tax),targets_ref=oldref)
    changed=deepcopy(old);changed['tasks'][0]['evidence']='New checkpoint result'
    cfg['targets_ref']=write_ref(Path(cfg['targets_ref']['path']),changed);write_ref(path,cfg)
    model=Model(tax,allocation)
    receipt=run_v2(path,tmp_path/'out',model)
    assert all(s!='A' for s,d in model.calls)
    assert planning.load_manifest(receipt['manifest_ref'])['targets']==changed
    changed['tasks'][0]['statement']='Different public task'
    cfg['targets_ref']=write_ref(Path(cfg['targets_ref']['path']),changed);write_ref(path,cfg)
    with pytest.raises(ContractError): run_v2(path,tmp_path/'bad',model)
    assert not (tmp_path/'bad').exists()


@pytest.mark.parametrize('artifact', ['pools_ref','reviews_ref','retrieval_ref','plan_ref','summary_ref'])
def test_rehashed_semantic_tampering_rejected(tmp_path, artifact):
    path,cfg,tax,allocation=fixture(tmp_path)
    receipt=run_v2(path,tmp_path/'out',Model(tax,allocation))
    manifest=json.loads(Path(receipt['manifest_ref']['path']).read_text())
    ref=manifest[artifact];value=json.loads(Path(ref['path']).read_text())
    if artifact=='pools_ref': value['directions'][0]['priority']=[]
    if artifact=='reviews_ref': value['reviews'][0]['assessments']=[]
    if artifact=='retrieval_ref': value['per_type']=20
    if artifact=='plan_ref': value['directions'][0]['quota']+=1
    if artifact=='summary_ref': value['catalog_size']+=1
    manifest[artifact]=write_ref(Path(ref['path']),value)
    newref=write_ref(Path(receipt['manifest_ref']['path']),manifest)
    with pytest.raises(ContractError): planning.load_manifest(newref)


def test_input_drift_during_c_prevents_manifest(tmp_path):
    path,cfg,tax,allocation=fixture(tmp_path)
    def mutate(stage,data,result):
        if stage=='C': Path(cfg['context_ref']['path']).write_text('changed')
        return result
    with pytest.raises(ContractError):run_v2(path,tmp_path/'out',Model(tax,allocation,mutate=mutate))
    assert not (tmp_path/'out/manifest.json').exists()
    assert '未完成' in (tmp_path/'out/plan.md').read_text()


def test_pool_sampling_distribution_recompute_and_no_prompt_leak(tmp_path, monkeypatch):
    path,cfg,tax,allocation=fixture(tmp_path)
    graph=planning.load_manifest(run_v2(path,tmp_path/'out',Model(tax,allocation))['manifest_ref'])
    monkeypatch.setattr(planned,'load',lambda config:graph)
    config=dict(planning={'path':'/fake','sha256':'0'*64},planning_policy=dict(candidate_multiplier=2,type_check_mode='assigned_fit'))
    records=[dict(environment_ref=dict(environment_id=e['environment_id'])) for e in graph['catalog']['environments']]
    run=planned.PlannedRound(config,dict(sampling_records=records),tmp_path/'run')
    rng=random.Random(42)
    counts={}
    for _ in range(20000):
        direction,record,sample=run.choose(rng)
        counts[sample['source_pool']]=counts.get(sample['source_pool'],0)+1
        assert sample['priority_probability']==.01
    assert .007 < counts['priority']/20000 < .013
    choice=run.choose(rng)
    assignment=run.reserve('task-1',choice[0],tmp_path/'candidate',choice[1]['environment_ref']['environment_id'],selection=choice[2])
    assert 'sampling' not in assignment and 'source_pool' not in json.dumps(assignment)
    saved=json.loads((tmp_path/'candidate/assignment.json').read_text())
    assert saved['sampling']==choice[2]
    assert run.prepare_commit('task-1')
    run.finish('task-1',dict(state='target_met'),accepted=True,environment_id=choice[1]['environment_ref']['environment_id'])
    assert sum(row['selected'] for row in run.summary()['directions'])==1
    # Block all but one environment; empty-pool fallback recalculates, no stale .01 mass.
    run.blocked.add(records[0]['environment_ref']['environment_id'])
    direction,record,sample=run.choose(rng)
    assert sample['environment_probability']==1
    assert sample['fallback'] in ('priority_empty','exploration_empty_bounds_not_applicable')
    run.blocked.add(records[1]['environment_ref']['environment_id'])
    assert run.choose(rng) is None


def test_real_local_chat_tokenizer_counts_without_weights(tmp_path, monkeypatch):
    # Model a CPU tokenizer-only installation; optional framework discovery must
    # not import torch or trigger the production-dependency guard.
    import importlib.util
    find_spec = importlib.util.find_spec
    def tokenizer_only(name, *args, **kwargs):
        if name.split('.')[0] in {'torch', 'torchvision', 'torchaudio', 'tensorflow', 'jax', 'flax'}:
            return None
        return find_spec(name, *args, **kwargs)
    monkeypatch.setattr(importlib.util, 'find_spec', tokenizer_only)
    pytest.importorskip('tokenizers')
    pytest.importorskip('transformers')
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast
    tok=Tokenizer(WordLevel({'[UNK]':0,'hello':1,'user':2,'assistant':3},unk_token='[UNK]'))
    tok.pre_tokenizer=Whitespace()
    fast=PreTrainedTokenizerFast(tokenizer_object=tok,unk_token='[UNK]')
    fast.chat_template="{% for m in messages %}{{ m['role'] }} {{ m['content'] }} {% endfor %}{% if add_generation_prompt %}assistant{% endif %}"
    fast.save_pretrained(tmp_path/'tokenizer')
    count=local_counter(dict(token_budget=dict(tokenizer_path=str(tmp_path/'tokenizer'))))
    assert count(dict(messages=[dict(role='user',content='hello')]))==3


def test_all_new_schema_copies_validate_graph(tmp_path):
    import jsonschema
    from taskpilot.contracts.shapes import validate_document, schema_document, schema_filename
    from taskpilot.planning_contracts import DOCUMENTS
    path,cfg,tax,allocation=fixture(tmp_path)
    receipt=run_v2(path,tmp_path/'out',Model(tax,allocation))
    graph=planning.load_manifest(receipt['manifest_ref'])
    values={'batch-planning-config-v2':cfg,'batch-plan-v2':graph['plan'],
            'batch-plan-manifest-v2':graph['manifest'],'batch-environment-pools':graph['pools'],
            'batch-environment-reviews':graph['reviews'],
            'direction-environment-review':graph['reviews']['reviews'][0]}
    for kind,value in values.items():
        jsonschema.validate(value,DOCUMENTS[kind]);validate_document(kind,value)
        assert json.loads((Path(__file__).parents[1]/'schemas'/schema_filename(kind)).read_text())==schema_document(kind)


def test_v2_swe_preparation_cli_is_offline_and_version_explicit(round_setup, tmp_path, monkeypatch, capsys):
    from test_planned_round import configure_planned
    from taskpilot import cli
    from taskpilot.generation.environments import encoded
    config,_=configure_planned(round_setup,tmp_path)
    graph=planning.load_manifest(config.pop('planning'))
    config.pop('planning_policy', None)
    runpath=tmp_path/'unplanned.json';runpath.write_bytes(encoded(config))
    targets=tmp_path/'targets-v2.json';targets.write_bytes(encoded(graph['targets']))
    out=tmp_path/'prepared-v2'
    assert cli.main(['prepare-swe-planning',str(runpath),str(targets),str(out),
        '--planner-version','2','--tokenizer-path',str(tmp_path),'--context-tokens','131072'])==0
    capsys.readouterr()
    cfg=json.loads((out/'planner-config.json').read_text())
    assert cfg['schema_version']==2 and cfg['candidates_per_type']==300
    assert cfg['sampling']==DEFAULT_SAMPLING
    assert cfg['planner']['max_tokens']==32768
    assert cli.main(['plan-batch',str(out/'planner-config.json'),str(tmp_path/'never'),'--dry-run'])==0
    assert json.loads(capsys.readouterr().out)['requests']==0
    assert not (tmp_path/'never').exists()


def test_real_round_v2_selection_archive_current_fit_and_solver_isolation(round_setup, tmp_path):
    from test_planned_round import configure_planned, execute, planned_transport
    from taskpilot.generation.environments import encoded
    x=round_setup
    config,cfgpath=configure_planned(x,tmp_path)
    old=planning.load_manifest(config['planning'])
    cfg=json.loads(cfgpath.read_text())
    cfg.update(schema_version=2,token_budget=dict(tokenizer_path=str(tmp_path),context_tokens=131072))
    write_ref(cfgpath,cfg)
    allocation=deepcopy(old['plan']);allocation['schema_version']=2
    for row in allocation['directions']:row.pop('environment_ids')
    # Both directions can recommend the same physical environment.
    receipt=run_v2(cfgpath,tmp_path/'new-plan',Model(old['taxonomy'],allocation))
    config['planning']=receipt['manifest_ref']
    config['planning_policy']=dict(candidate_multiplier=2,type_check_mode='assigned_fit')
    x['run_path'].write_bytes(encoded(config))
    transport,calls=planned_transport(x,schema=4)
    result=execute(x,transport)
    assert result['target_met'] and len(result['selected'])==2
    assert result['planning']['complete']
    assert result['planning']['sampling']=='planned_direction_then_bounded_dual_pool'
    assert result['selection']['sampling']==result['planning']['sampling']
    assert not result['terminal_persistence_failures']
    for surplus in result['surplus']:
        folder=x['output']/'candidates'/surplus['task_id']
        assert (folder/'result.json').exists()
        assert json.loads((folder/'quota-closure.json').read_text())['state']=='target_closed'
    for f in (x['output']/'candidates').glob('*/selection.json'):
        draw=json.loads(f.read_text())
        assert draw['sampling']['fallback']=='exploration_empty_bounds_not_applicable'
        assert draw['sampling']['environment_probability']==1
    for runtime in x['runtime_instances']:
        for request in runtime.requests:
            assert 'source_pool' not in json.dumps(request.solver_input)
            assert 'author_brief' not in json.dumps(request.solver_input)
    for _,_,body,_ in calls:
        assert 'source_pool' not in json.dumps(body)
    assert sum(r['selected'] for r in result['planning']['directions'])==2
    assert sum(p['revision_fit_counts'].get('match',0) for r in result['planning']['directions']
               for p in r['pool_metrics'].values())>=2


def test_serial_concurrency_limit_and_completion_order_do_not_change_graph(tmp_path):
    path,cfg,tax,allocation=fixture(tmp_path)
    def delayed(stage,data,result):
        if stage=='B' and result['type_id']==sorted(t['type_id'] for t in tax['types'])[0]:
            time.sleep(.03)
        return result
    parallel=planning.load_manifest(run_v2(path,tmp_path/'parallel',Model(tax,allocation,mutate=delayed))['manifest_ref'])
    cfg['direction_concurrency']=1;write_ref(path,cfg)
    serial=planning.load_manifest(run_v2(path,tmp_path/'serial',Model(tax,allocation))['manifest_ref'])
    for key in ('plan','pools','reviews','environment_summary'):
        assert serial[key]==parallel[key]
    assert json.loads((tmp_path/'serial/metrics.json').read_text())['peak_requests']==1


def test_exclusion_survives_empty_priority_fallback_without_cross_direction_leak(tmp_path,monkeypatch):
    path,cfg,tax,allocation=fixture(tmp_path)
    def classify(stage,data,result):
        if stage=='B' and result['type_id']==tax['types'][0]['type_id']:
            for a in result['assessments']:a['decision']='incompatible'
        return result
    graph=planning.load_manifest(run_v2(path,tmp_path/'out',Model(tax,allocation,mutate=classify))['manifest_ref'])
    excluded=set(graph['pools']['directions'][0]['excluded'])
    assert excluded
    monkeypatch.setattr(planned,'load',lambda config:graph)
    config=dict(planning={'path':'/fake','sha256':'0'*64},planning_policy=dict(candidate_multiplier=2,type_check_mode='assigned_fit'))
    records=[dict(environment_ref=dict(environment_id=e['environment_id'])) for e in graph['catalog']['environments']]
    runtime=planned.PlannedRound(config,dict(sampling_records=records),tmp_path/'round')
    seed=random.Random(17)
    sequences=[]
    for _ in range(100):
        direction,record,draw=runtime.choose(seed)
        if runtime.ledger.directions[direction]['type_id']==tax['types'][0]['type_id']:
            assert record['environment_ref']['environment_id'] not in excluded
            assert draw['fallback']=='priority_empty'
        sequences.append((direction,record,draw))
    runtime.draw_count=0;seed=random.Random(17)
    assert sequences==[runtime.choose(seed) for _ in range(100)]


def test_v2_rejects_legacy_fit_policy_before_runtime(round_setup,tmp_path):
    from test_planned_round import configure_planned
    config,cfgpath=configure_planned(round_setup,tmp_path)
    old=planning.load_manifest(config['planning'])
    cfg=json.loads(cfgpath.read_text());cfg.update(schema_version=2,token_budget=dict(tokenizer_path=str(tmp_path),context_tokens=131072))
    write_ref(cfgpath,cfg)
    allocation=deepcopy(old['plan']);allocation['schema_version']=2
    for d in allocation['directions']:d.pop('environment_ids')
    config['planning']=run_v2(cfgpath,tmp_path/'v2',Model(old['taxonomy'],allocation))['manifest_ref']
    config['planning_policy']=dict(candidate_multiplier=2,type_check_mode='primary_id')
    with pytest.raises(ContractError,match='assigned_fit'):planned.load(config)
    assert round_setup['runtime_instances']==[]


def test_v1_manifest_cannot_smuggle_v2_plan_without_environment_whitelist(tmp_path):
    from test_batch_planning import Fake
    path,cfg,tax,allocation=example(tmp_path,False)
    receipt=planning.plan(path,tmp_path/'old',transport=Fake(response(tax),response(allocation)))
    manifest=json.loads(Path(receipt['manifest_ref']['path']).read_text())
    value=json.loads(Path(manifest['plan_ref']['path']).read_text());value['schema_version']=2
    for d in value['directions']:d.pop('environment_ids')
    manifest['plan_ref']=write_ref(Path(manifest['plan_ref']['path']),value)
    ref=write_ref(Path(receipt['manifest_ref']['path']),manifest)
    with pytest.raises(ContractError,match='v1'):planning.load_manifest(ref)


@pytest.mark.parametrize('omit_all', [False, True])
def test_omitted_reviews_continue_to_c_as_exploration_with_raw_evidence(tmp_path, omit_all):
    path, cfg, tax, allocation = fixture(tmp_path)
    def mutate(stage, data, result):
        if stage == 'B':
            result['assessments'] = [] if omit_all else result['assessments'][1:]
        return result
    model = Model(tax, allocation, mutate=mutate)
    receipt = run_v2(path, tmp_path/'out', model)
    graph = planning.load_manifest(receipt['manifest_ref'])
    assert any(stage == 'C' for stage, _ in model.calls)
    for pool in graph['pools']['directions']:
        folder = tmp_path/'out/stage-b'/pool['type_id']
        audit = json.loads((folder/'missing-assessments.json').read_text())
        missing = set(audit['missing_environment_ids'])
        assert missing and missing <= set(pool['exploration'])
        assert not missing.intersection(pool['priority'] + pool['excluded'])
        raw = json.loads((folder/'model-response.json').read_text())
        response_ids = {a['environment_id'] for a in json.loads(raw['choices'][0]['message']['content'])['assessments']}
        assert not missing.intersection(response_ids)
        normalized = json.loads((folder/'result.json').read_text())
        assert any('Host fallback' in x for x in normalized['limitations'])
        if omit_all:
            assert not pool['priority']


@pytest.mark.parametrize('mutation', ['same', 'conflict', 'extra', 'over300', 'invalid-row'])
def test_review_normalization_before_c_and_canonical_manifest(tmp_path, mutation):
    path, cfg, tax, allocation = fixture(tmp_path)
    def mutate(stage, data, result):
        if stage != 'B': return result
        first = deepcopy(result['assessments'][0])
        if mutation in ('same', 'conflict', 'over300'):
            first['reason'] = 'Additional original reason'
            if mutation == 'conflict': first['decision'] = 'incompatible'
            result['assessments'].extend([deepcopy(first) for _ in range(301 if mutation == 'over300' else 1)])
        elif mutation == 'extra':
            first['environment_id'] = 'intruder'
            result['assessments'].append(first)
        else:
            result['assessments'][0]['decision'] = 'invalid'
        return result
    model = Model(tax, allocation, mutate=mutate)
    if mutation == 'invalid-row':
        with pytest.raises(ContractError): run_v2(path, tmp_path/'out', model)
        assert not any(s == 'C' for s, _ in model.calls)
        return
    receipt = run_v2(path, tmp_path/'out', model)
    graph = planning.load_manifest(receipt['manifest_ref'])
    assert any(s == 'C' for s, _ in model.calls)
    for pool in graph['pools']['directions']:
        folder = tmp_path/'out/stage-b'/pool['type_id']
        audit = json.loads((folder/'normalization.json').read_text())
        normalized = json.loads((folder/'result.json').read_text())
        ids = [a['environment_id'] for a in normalized['assessments']]
        assert len(ids) == len(set(ids)) <= 300
        assert 'intruder' not in pool['priority'] + pool['exploration'] + pool['excluded']
        if mutation == 'conflict':
            assert set(audit['conflicting_environment_ids']) <= set(pool['exploration'])
            assert not set(audit['conflicting_environment_ids']).intersection(pool['priority'] + pool['excluded'])
        elif mutation == 'extra':
            assert audit['dropped_out_of_candidate_rows'][0]['assessment']['environment_id'] == 'intruder'
        else:
            assert audit['duplicate_groups'][0]['resolution'] == 'consistent_merge'
            assert audit['duplicate_groups'][0]['source_rows'][-1]['assessment']['reason'] == 'Additional original reason'
        if mutation == 'over300':
            raw = json.loads((folder/'model-response.json').read_text())
            assert len(json.loads(raw['choices'][0]['message']['content'])['assessments']) > 300


def test_v2_coverage_gaps_are_preserved_advisory_warnings(tmp_path):
    path, cfg, tax, allocation = fixture(tmp_path)
    gap = dict(type_id=tax['types'][0]['type_id'], reason='Thin recommendations and unverified exploration')
    def mutate(stage, data, result):
        if stage == 'C': result['coverage_gaps'] = [gap]
        return result
    receipt = run_v2(path, tmp_path/'out', Model(tax, allocation, mutate=mutate))
    graph = planning.load_manifest(receipt['manifest_ref'])
    assert graph['plan']['coverage_gaps'] == [gap]
    text = Path(receipt['report_path']).read_text()
    assert gap['reason'] in text and '模型告警，不阻断计划' in text


def test_coverage_warning_cannot_reference_unknown_direction(tmp_path):
    path, cfg, tax, allocation = fixture(tmp_path)
    def mutate(stage, data, result):
        if stage == 'C': result['coverage_gaps'] = [dict(type_id='unknown', reason='risk')]
        return result
    with pytest.raises(ContractError):
        run_v2(path, tmp_path/'out', Model(tax, allocation, mutate=mutate))
    assert not (tmp_path/'out/manifest.json').exists()


def test_v2_empty_both_pools_still_blocks():
    from taskpilot.planning_pools import build_pools
    taxonomy = dict(types=[dict(type_id='direction')])
    retrieval = dict(by_type=[dict(type_id='direction', candidates=[dict(environment_id='env')])])
    reviews = dict(schema_version=1, reviews=[dict(schema_version=1, type_id='direction',
        assessments=[dict(environment_id='env', decision='incompatible', reason='Explicit incompatibility')],
        capability_summary=[], limitations=['Metadata only'])])
    with pytest.raises(ContractError, match='no available environments'):
        build_pools(dict(adapter_id='adapter'), dict(environments=[dict(environment_id='env',
                    adapter_id='adapter', readiness='unknown')]), taxonomy, retrieval, reviews)
