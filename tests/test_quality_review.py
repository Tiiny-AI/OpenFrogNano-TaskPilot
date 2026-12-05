"""Thin reviewer protocol and host-owned audit conversion, entirely offline."""

import asyncio
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from jsonschema import Draft202012Validator

from taskpilot.contracts import ContractError, load_task_package, validate_document
from taskpilot.contracts.shapes import schema_document, schema_filename
from taskpilot.generation import quality, quality_review
from taskpilot.generation.environments import encoded
from test_generation import author
from test_quality import (LocalClient, configure_round, execute_round, metadata, quality_bundle,
                          quality_config, review_report)
from test_refinement import round_setup


IDENTITY = dict(task_id='fixture', task_revision=1, task_sha256='a'*64,
    grading_sha256='b'*64, gold_patch_sha256='c'*64,
    solver_patch_sha256=None, input_manifest_sha256='d'*64)
STATEMENT = 'Expected: `dogwrap` preserves buffered output.\n\nInvalid UTF-8 uses replacement characters.'


def model_report(statement=STATEMENT, verdict='clean', kind='gold_error'):
    sid = quality_review.statement_index(statement, '')['statements'][0]['paragraphs'][0]['statement_id']
    report = dict(schema_version=2, verdict=verdict,
        requirements=[dict(statement_id=sid, explanation='Checked stated behavior, examples and alternatives.')],
        findings=[])
    if verdict != 'clean':
        report['counterexample'] = verdict == 'defect' and kind in {'gold_error', 'test_gap'}
    if verdict == 'defect':
        report['findings'] = [dict(kind=kind, statement_id=sid,
            explanation='Independent behavioral evidence', expected='stated result', actual='different result')]
    return report


def parse(report, source=None, **kwargs):
    files = {'review.json': encoded(report)}
    if source is not None:
        files['counterexample.py'] = source
    return quality.parse_report(metadata(files), IDENTITY, STATEMENT, 'Retired requirement.', **kwargs)


@pytest.mark.parametrize('verdict,kind', [('clean','gold_error'), ('uncertain','gold_error'),
    ('defect','gold_error'), ('defect','test_gap'), ('defect','contradiction'), ('defect','requirement_drift')])
def test_model_schema_and_adapter_agree_with_exported_schema(verdict, kind):
    report = model_report(verdict=verdict, kind=kind)
    validate_document('quality-review', report)
    schema = schema_document('quality-review')
    Draft202012Validator.check_schema(schema)
    Draft202012Validator(schema).validate(report)
    path = Path(__file__).parents[1]/'schemas'/schema_filename('quality-review')
    assert json.loads(path.read_text()) == schema
    converted, _ = parse(report, b'def test_case():\n    assert True\n' if report.get('counterexample') else None)
    assert converted['binding'] == IDENTITY
    assert converted['requirements'][0]['quote'] == STATEMENT.split('\n\n')[0]
    if report.get('counterexample'):
        assert converted['counterexample']['test_ids'] == []  # Internal discovery draft only.
        with pytest.raises(ContractError):
            validate_document('quality-report', converted)
    else:
        validate_document('quality-report', converted)


@pytest.mark.parametrize('fault', ['binding', 'quote', 'test_file', 'ids', 'extra', 'version',
    'clean_findings', 'clean_counter', 'defect_empty', 'defect_missing', 'gap_without_source',
    'gap_uncertain', 'contradiction_counter', 'counter_null', 'counter_int', 'missing_verdict',
    'requirements_empty', 'requirement_extra', 'finding_extra', 'bad_id_shape'])
def test_thin_protocol_rejects_ambiguous_or_machine_owned_fields(fault):
    report = model_report()
    if fault in {'binding','quote','test_file','ids','extra'}:
        report[{'ids':'test_ids'}.get(fault,fault)] = IDENTITY if fault == 'binding' else 'not permitted'
    elif fault == 'version': report['schema_version'] = 3
    elif fault == 'clean_findings': report['findings'] = model_report(verdict='defect')['findings']
    elif fault == 'clean_counter': report['counterexample'] = True
    elif fault == 'defect_empty': report.update(verdict='defect',counterexample=False)
    elif fault == 'defect_missing': report = model_report(verdict='defect',kind='contradiction'); report.pop('counterexample')
    elif fault == 'gap_without_source': report = model_report(verdict='defect'); report['counterexample'] = False
    elif fault == 'gap_uncertain': report = model_report(verdict='defect'); report['verdict'] = 'uncertain'
    elif fault == 'contradiction_counter': report = model_report(verdict='defect',kind='contradiction'); report['counterexample'] = True
    elif fault == 'counter_null': report['counterexample'] = None
    elif fault == 'counter_int': report['counterexample'] = 0
    elif fault == 'missing_verdict': report.pop('verdict')
    elif fault == 'requirements_empty': report['requirements'] = []
    elif fault == 'requirement_extra': report['requirements'][0]['quote'] = 'do not guess'
    elif fault == 'finding_extra': report = model_report(verdict='defect'); report['findings'][0]['test_ids'] = []
    elif fault == 'bad_id_shape': report['requirements'][0]['statement_id'] = 'paragraph 1'
    with pytest.raises(ContractError):
        validate_document('quality-review', report)
    assert not Draft202012Validator(schema_document('quality-review')).is_valid(report)


@pytest.mark.parametrize('fault', ['unknown', 'changed_statement', 'original', 'previous'])
def test_exact_index_lookup_rejects_stale_invented_and_out_of_scope_ids(fault):
    report = model_report()
    if fault == 'unknown': sid = 'C' + '0'*12 + '-999'
    elif fault == 'changed_statement': sid = model_report(STATEMENT + '!')['requirements'][0]['statement_id']
    else:
        index = quality_review.statement_index(STATEMENT, 'Retired requirement.',
            parent_statement='Parent requirement.', stage='refinement_check')
        source = next(row for row in index['statements'] if row['source'] == fault)
        sid = source['paragraphs'][0]['statement_id']
    report['requirements'][0]['statement_id'] = sid
    with pytest.raises(ContractError, match='out-of-scope'):
        parse(report)


def test_refinement_can_reference_history_but_pre_post_cannot():
    index = quality_review.statement_index(STATEMENT, 'Retired requirement.',
        parent_statement='Parent requirement.', stage='refinement_check')
    report = model_report(verdict='defect', kind='requirement_drift')
    report['findings'][0]['statement_id'] = index['statements'][2]['paragraphs'][0]['statement_id']
    converted, _ = parse(report, parent_statement='Parent requirement.', stage='refinement_check')
    assert converted['findings'][0]['requirement_quote'] == 'Parent requirement.'
    for stage in ['pre_review','post_review']:
        with pytest.raises(ContractError,match='out-of-scope'):
            parse(report, parent_statement='Parent requirement.', stage=stage)


def test_index_covers_exact_text_and_is_deterministic_not_a_paraphrase_match():
    index = quality_review.statement_index(STATEMENT, '')
    assert index == quality_review.statement_index(STATEMENT, '')
    assert [p['text'] for p in index['statements'][0]['paragraphs']] == STATEMENT.split('\n\n')
    converted, _ = parse(model_report())
    assert '`dogwrap`' in converted['requirements'][0]['quote']
    legacy = review_report(IDENTITY, STATEMENT.replace('`', ''))
    with pytest.raises(ContractError, match='not anchored'):
        parse(legacy)  # The legacy path remains literal, not fuzzy.


@pytest.mark.parametrize('verdict', ['clean','uncertain','defect'])
def test_legacy_only_unambiguous_clean_can_omit_counterexample(verdict):
    report = review_report(IDENTITY, STATEMENT, verdict, 'contradiction')
    report.pop('counterexample')
    if verdict == 'clean':
        converted, _ = parse(report)
        assert converted['counterexample'] is None
        validate_document('quality-report', converted)
    else:
        with pytest.raises(ContractError, match='counterexample'):
            parse(report)


def test_legacy_clean_missing_counter_still_rejects_binding_mismatch():
    report = review_report(dict(IDENTITY, task_sha256='e'*64), STATEMENT)
    report.pop('counterexample')
    with pytest.raises(ContractError, match='binding mismatch'):
        parse(report)


@pytest.mark.parametrize('stage', ['pre_review','post_review','refinement_check','repair'])
def test_slim_context_keeps_machine_environment_out_of_model_prompt(quality_bundle, tmp_path, stage):
    x = quality_bundle
    package = load_task_package(x['root'], x['path'])
    identity, ref = quality.snapshot(x['root'],x['path'],tmp_path/'input',STATEMENT,
        parent_statement='Parent.', stage=stage)
    prompt = dict(prompt_version='fixture',system='stable',user_template='{{QUALITY_CONTEXT_JSON}}')
    rendered = quality.render(prompt, package, identity, stage, x['config']['author_environment'],parent_statement='Parent.')
    context = json.loads(rendered['user'])
    assert set(context['environment']) == {'repo','base_commit','cwd'}
    assert 'binding' not in context and all(v is not None for v in context.values())
    assert not any(key in rendered['user'] for key in ('initialization','content_b64','solver_patch_sha256'))
    assert ('original_statement_path' in context) is (stage == 'refinement_check')
    assert ('previous_statement_path' in context) is (stage == 'refinement_check')
    assert 'solver_patch_path' not in context
    assert ('authoring' in context) is (stage == 'repair')
    assert ('counterexample_test_file' in context) is (stage != 'repair')
    body, _ = quality.payload(x['config'], package, rendered, tmp_path/'input', ref, stage)
    assert body['tasks'][0]['docker_init_command']  # Actual machine bootstrap was not removed.
    index = json.loads((tmp_path/'input/statement-index.json').read_text())
    expected = quality_review.statement_index(package.task['problem_statement'],STATEMENT,
        parent_statement='Parent.',stage=stage)
    assert index == expected
    manifest = json.loads((tmp_path/'input/input-manifest.json').read_text())
    assert manifest['files']['statement-index.json'] == hashlib.sha256(encoded(index)).hexdigest()
    assert body['system_prompt'] == 'stable'


@pytest.fixture
def gate(quality_bundle, tmp_path):
    x = quality_bundle
    config = deepcopy(x['config'])
    config.update(quality=quality_config(),validation=dict(timeout_seconds=10),
                  execution=dict(grading_endpoint='http://never-called.invalid'))
    state = dict(report=None,source=None,status='{"status":"ready_for_export"}',calls=0)
    async def transport(config, body, episode):
        state['calls'] += 1
        source = Path(body['tasks'][0]['docker_volumes'][0].split(':/taskpilot-input:ro')[0])
        statement = (source/'parent/problem_statement.md').read_text()
        report = state['report'] if state['report'] is not None else model_report(statement)
        if callable(report): report = report(statement)
        files = {'review.json': report if isinstance(report,bytes) else encoded(report)}
        if state['source'] is not None: files['counterexample.py'] = state['source']
        state['raw'] = files.copy()
        state['body'] = body
        return dict(results=[dict(task_id=episode,success=True,completed=True,partial=False,
            metadata=dict(metadata(files),last_model_response=dict(content=state['status'])))])
    async def run(stage, task_id, revision, call): return await call()
    async def measure(stage, task_id, revision, call): return await call()
    instance = quality.QualityGate(config,x['config'],SimpleNamespace(run=run),transport,measure)
    return SimpleNamespace(instance=instance,x=x,state=state,folder=x['root'].parent,tmp=tmp_path)


def test_gate_saves_raw_model_bytes_and_valid_host_canonical_report(gate):
    record, files = asyncio.run(gate.instance.review(gate.folder,gate.x['path'],'pre_review','Original.'))
    root = gate.folder/'quality/pre_review'
    assert record['decision'] == 'clean' and record['canonical_report_status'] == 'complete'
    canonical = json.loads(files['review.json'])
    validate_document('quality-report',canonical)
    assert canonical['binding'] == record['binding']
    assert canonical['schema_version'] == 1
    assert (root/'export/review.json').read_bytes() == gate.state['raw']['review.json']
    assert json.loads((root/'export/review.json').read_text())['schema_version'] == 2
    assert (root/'canonical-review.json').read_bytes() == files['review.json']
    assert gate.state['calls'] == 1


@pytest.mark.parametrize('fault', ['invalid_json','stale_id','binding','bad_status','missing_source','bad_python'])
def test_invalid_review_preserves_raw_evidence_without_retry_or_canonical_report(gate,fault):
    if fault == 'invalid_json': gate.state['report'] = b'{not-json'
    elif fault == 'stale_id':
        gate.state['report'] = lambda statement: dict(model_report(statement),requirements=[
            dict(statement_id='C'+'0'*12+'-001',explanation='stale')])
    elif fault == 'binding': gate.state['report'] = lambda statement: dict(model_report(statement),binding=IDENTITY)
    elif fault == 'bad_status': gate.state['status'] = 'missing final status'
    else:
        gate.state['report'] = lambda statement: model_report(statement,verdict='defect')
        if fault == 'bad_python': gate.state['source'] = b'def invalid syntax'
    with pytest.raises(quality.InvalidReview):
        asyncio.run(gate.instance.review(gate.folder,gate.x['path'],'pre_review','Original.'))
    root = gate.folder/'quality/pre_review'
    assert (root/'export/review.json').read_bytes() == gate.state['raw']['review.json']
    assert (root/'trace.json').is_file()
    result = json.loads((root/'result.json').read_text())
    assert result['error']['kind'] == 'invalid_review'
    assert result['decision'] == 'incomplete' and result['report'] is None
    assert not (root/'canonical-review.json').exists()
    assert gate.state['calls'] == 1


@pytest.mark.parametrize('mode', ['supported','unsupported','empty','inventory_drift','skip','foreign_id'])
def test_program_path_and_whole_file_discovery_never_accept_bad_inventory(gate,mode,monkeypatch):
    x = gate.x
    gate.state['report'] = lambda statement:model_report(statement,verdict='defect',kind='test_gap')
    gate.state['source'] = (b'import pytest\nfrom lib import value\n'
        b'def test_case():\n    assert value == 2\n'
        b'@pytest.mark.parametrize("n", [1,2])\n'
        b'def test_control(n):\n    assert n in (1,2)\n')
    if mode == 'unsupported': gate.state['source'] = b'def test_case():\n    assert True\n'
    elif mode == 'empty': gate.state['source'] = b'value = 1\n'
    elif mode == 'inventory_drift': gate.state['source'] = (b'from lib import value\n'
        b'def test_case():\n    assert value == 2\n'
        b'if value == 1:\n    def test_extra():\n        assert True\n')
    elif mode == 'skip': gate.state['source'] += b'@pytest.mark.skip(reason="not evidence")\ndef test_skipped():\n    assert True\n'
    # No collection is executed on this host from model data in production. The
    # LocalClient is a test-only grader replacing Docker with trusted fixture code.
    client = LocalClient(x['repo'],x['root'],gate.tmp)
    if mode in {'empty','foreign_id'}:
        fixed = load_task_package(x['root'],x['path']).grading['p2p_tests']
        from taskpilot.adapters.http_grader import HTTPGrader
        def execute(self, *args):
            tests=[dict(test_id=t,outcome='pass') for t in fixed]
            if mode=='foreign_id': tests.append(dict(test_id='other.py::test_foreign',outcome='fail'))
            return dict(state='completed',report=dict(outcome='tests_complete',tests=tests))
        # Exercise replay's own defense even if the adapter's earlier inventory
        # validation is bypassed; normal HTTPGrader also rejects these cases.
        monkeypatch.setattr(HTTPGrader, 'execute', execute)
    async def replay(folder,task_path,report,source,name,**kwargs):
        gate.state['path'] = report['counterexample']['test_file']
        assert report['counterexample']['test_ids'] == []
        return quality.replay(x['root'],task_path,report,source,x['root']/'quality-audits'/name,
            'http://never-called.invalid',dict(timeout_s=10,cpus=1,memory_mb=512),client=client,**kwargs)
    gate.instance.replay = replay
    record, files = asyncio.run(gate.instance.review(gate.folder,x['path'],'pre_review','Original.'))
    assert gate.state['path'] == quality_review.counterexample_file(record['binding'])
    assert '/' not in gate.state['path'] and gate.state['path'].endswith('.py')
    if mode in {'supported','unsupported'}:
        expected = 'repairable' if mode=='supported' else 'rejected'
        assert record['decision'] == expected
        validate_document('quality-report',record['report'])
        ids = record['report']['counterexample']['test_ids']
        assert ids == record['replay']['counterexample_tests']
        assert len(ids) == (3 if mode=='supported' else 1)
        assert json.loads(files['review.json']) == record['report']
    else:
        assert record['decision'] == record['canonical_report_status'] == 'incomplete'
        assert record['report'] is None
        assert not (gate.folder/'quality/pre_review/canonical-review.json').exists()
    assert gate.state['calls'] == 1


@pytest.mark.parametrize('verdict,kind', [('uncertain','gold_error'),('defect','contradiction'),
    ('defect','requirement_drift')])
def test_uncertain_or_semantic_defect_is_never_clean_or_repaired(gate,verdict,kind):
    gate.state['report'] = lambda statement:model_report(statement,verdict=verdict,kind=kind)
    async def forbidden(*args,**kwargs): raise AssertionError('No replay or repair')
    gate.instance.replay = forbidden
    record, _ = asyncio.run(gate.instance.review(gate.folder,gate.x['path'],'pre_review','Original.'))
    assert record['verdict'] == verdict and record['decision'] == 'rejected'
    validate_document('quality-report',record['report'])


def test_refinement_executable_defect_is_rejected_without_fabricating_inventory(gate):
    gate.state['report'] = lambda statement:model_report(statement,verdict='defect')
    gate.state['source'] = b'def test_case():\n    assert False\n'
    async def forbidden(*args,**kwargs): raise AssertionError('Refinement does not replay')
    gate.instance.replay = forbidden
    record, _ = asyncio.run(gate.instance.review(gate.folder,gate.x['path'],'refinement_check','Original.'))
    assert record['decision'] == 'rejected' and record['verdict'] == 'defect'
    assert record['report'] is None and record['canonical_report_status'] == 'not_replayed'


@pytest.mark.parametrize('stage', ['pre_review','post_review','refinement_check'])
def test_round_separates_protocol_failure_from_task_quality_and_does_not_retry(round_setup,stage):
    x=round_setup;configure_round(x)
    x['controls']['successes']={1:4} if stage!='refinement_check' else {}
    calls=[]
    async def transport(config,body,episode):
        name=next((s for s in ['pre_review','post_review','refinement_check'] if episode.endswith('-'+s)),None)
        if name is None:return await x['transport'](config,body,episode)
        calls.append(name)
        inputs=Path(body['tasks'][0]['docker_volumes'][0].split(':/taskpilot-input:ro')[0])
        statement=(inputs/'parent/problem_statement.md').read_text()
        raw=b'{not-json' if name==stage else encoded(model_report(statement))
        return dict(results=[dict(task_id=episode,success=True,completed=True,partial=False,
            metadata=dict(metadata({'review.json':raw}),last_model_response=dict(content='{"status":"ready_for_export"}')))])
    result=execute_round(x,transport)
    outcome=result['results'][0]
    assert not result['admitted'] and outcome['state']=='incomplete'
    assert outcome['error']['kind']=='invalid_review' and outcome['error']['phase']==stage
    assert result['terminal_error_counts']=={'invalid_review':1}
    assert result['automatic_retries']==result['quality_repair_calls']==0
    assert calls.count(stage)==1
    assert result['window']['final_inflight']==result['teacher_admission']['active']==0


@pytest.mark.parametrize('raw', [b'{"schema_version":2,"schema_version":2}',
    b'{"schema_version":2,"verdict":NaN}', b'[]', b'null'])
def test_non_object_duplicate_keys_and_nonfinite_reports_are_preserved_and_rejected(gate,raw):
    gate.state['report'] = raw
    with pytest.raises(quality.InvalidReview):
        asyncio.run(gate.instance.review(gate.folder,gate.x['path'],'pre_review','Original.'))
    assert (gate.folder/'quality/pre_review/export/review.json').read_bytes() == raw


@pytest.mark.parametrize('fault', ['wrong_episode','failed_result','timeout','sha','traversal','duplicate','bad_envelope'])
def test_transport_and_unsafe_export_fail_closed_without_writing_unsafe_names(gate,fault):
    original = gate.instance.transport
    async def transport(config,body,episode):
        if fault=='timeout': raise TimeoutError('Teacher deadline')
        response = await original(config,body,episode)
        result = response['results'][0]
        if fault=='wrong_episode': result['task_id'] = 'unrelated-episode'
        elif fault=='failed_result': result['success'] = False
        else:
            export = result['metadata']['patch_export']
            envelope = json.loads(export['output'])
            if fault=='sha': envelope['files'][0]['sha256'] = '0'*64
            elif fault=='traversal': envelope['files'][0]['name'] = '../../unsafe.py'
            elif fault=='duplicate': envelope['files'].append(envelope['files'][0])
            elif fault=='bad_envelope': envelope['files'] = [None]
            export['output'] = json.dumps(envelope)
        return response
    gate.instance.transport = transport
    expected = (TimeoutError if fault=='timeout' else RuntimeError if fault=='failed_result' else quality.InvalidReview)
    with pytest.raises(expected):
        asyncio.run(gate.instance.review(gate.folder,gate.x['path'],'pre_review','Original.'))
    assert not (gate.folder/'unsafe.py').exists()
    assert not (gate.folder/'quality/pre_review/canonical-review.json').exists()
    assert not (gate.folder/'quality/pre_review/export/review.json').exists()
    if fault!='timeout': assert (gate.folder/'quality/pre_review/trace.json').exists()


@pytest.mark.parametrize('stage', ['pre_review','post_review'])
def test_model_v2_repair_consumes_host_v1_and_keeps_single_shot_round_flow(round_setup,monkeypatch,stage):
    x=round_setup
    config=configure_round(x)
    config['refinement']['max_revisions']=1
    x['run_path'].write_bytes(encoded(config))
    x['controls']['successes']={1:4,2:4}
    source=b'def test_case():\n    from lib import value\n    assert value == 2\n'
    seen=[]; replays=[]; canonical_inputs=[]
    async def replay(self,folder,task_path,report,raw,name,**kwargs):
        replays.append(name)
        assert raw==source
        counter=report['counterexample']
        return dict(status='complete',decision='repairable',gold_failed=False,solver_failed=False,
            supported_test_gap=True,counterexample_tests=[counter['test_file']+'::test_case'])
    monkeypatch.setattr(quality.QualityGate,'replay',replay)
    async def transport(config,body,episode):
        name=next((s for s in ['pre_review','post_review','refinement_check'] if episode.endswith('-'+s)),None)
        if name is None and not episode.endswith('-quality-repair'):
            return await x['transport'](config,body,episode)
        inputs=Path(body['tasks'][0]['docker_volumes'][0].split(':/taskpilot-input:ro')[0])
        package=load_task_package(inputs/'parent','task.json')
        if name:
            seen.append((name,package.task['revision']))
            report=model_report(package.task['problem_statement'],
                verdict='defect' if name==stage and package.task['revision']==1 else 'clean',kind='test_gap')
            files={'review.json':encoded(report)}
            if report.get('counterexample'): files['counterexample.py']=source
        else:
            canonical=json.loads((inputs/'review.json').read_text())
            validate_document('quality-report',canonical)
            assert canonical['schema_version']==1 and 'statement_id' not in json.dumps(canonical)
            assert (inputs/'counterexample.py').read_bytes()==source
            canonical_inputs.append(canonical)
            candidate=json.loads((inputs/'parent/generation/candidate.json').read_text())
            counter=canonical['counterexample']
            candidate['hidden_test_files'].append(counter['test_file'])
            files={'problem_statement.md':package.task['problem_statement'].encode(),
                'candidate.json':encoded(candidate),
                'implementation.patch':(inputs/'parent'/package.gold['patch']['path']).read_bytes(),
                'hidden-tests.patch':(inputs/'parent'/package.grading['hidden_test_patch']['path']).read_bytes()
                    +quality.counterexample_patch(counter,source)}
        return dict(results=[dict(task_id=episode,success=True,completed=True,partial=False,
            metadata=dict(metadata(files),last_model_response=dict(content='{"status":"ready_for_export"}')))])
    result=execute_round(x,transport)
    assert result['target_met'], result['results']
    assert result['quality_repair_calls']==1 and result['automatic_retries']==0
    assert len(canonical_inputs)==1
    assert replays==[stage,'repair-regression']
    assert ('pre_review',2) not in seen
    assert seen==([('pre_review',1),('post_review',2)] if stage=='pre_review'
        else [('pre_review',1),('post_review',1)])
    assert result['selected'][0]['revision']==2
    assert result['terminal_error_counts']=={}
    root=Path(result['selected'][0]['bundle_root'])
    repaired=load_task_package(root,result['selected'][0]['task_path'])
    assert canonical_inputs[0]['counterexample']['test_file'] in repaired.grading['hidden_test_files']


@pytest.mark.parametrize('fault', ['exit_124','exit_137','collector_infra','invalid_candidate'])
def test_exporter_process_failure_stays_infrastructure_not_model_protocol(gate,fault):
    original=gate.instance.transport
    async def transport(config,body,episode):
        response=await original(config,body,episode)
        export=response['results'][0]['metadata']['patch_export']
        if fault.startswith('exit_'):
            export.update(passed=False,status='failed',exit_code=int(fault.split('_')[1]),output='')
        else:
            export['output']=json.dumps(dict(export_version=1,
                status='infra_error' if fault=='collector_infra' else 'invalid_candidate',error='fixture'))
        return response
    gate.instance.transport=transport
    expected=quality.InvalidReview if fault=='invalid_candidate' else RuntimeError
    with pytest.raises(expected):
        asyncio.run(gate.instance.review(gate.folder,gate.x['path'],'pre_review','Original.'))
    result=gate.folder/'quality/pre_review/result.json'
    if fault=='invalid_candidate':
        assert json.loads(result.read_text())['error']['kind']=='invalid_review'
    else:
        assert not result.exists()
    assert (gate.folder/'quality/pre_review/trace.json').is_file()
    assert gate.state['calls']==1
