"""Synthetic, transport-injected tests only: no network, models or services."""
from copy import deepcopy
import json
import socket
from pathlib import Path

import pytest

from taskpilot.contracts.shapes import ContractError, validate_document
from taskpilot.analysis.context import json_bytes, sha256, strict_json
from taskpilot import planning
from taskpilot.planning_contracts import DOCUMENTS


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError('Real network forbidden in planning tests')
    monkeypatch.setattr(socket, 'socket', forbidden)
    monkeypatch.setattr(planning, 'http_transport', forbidden)


def write_ref(path, value, raw=False):
    data = value if raw else json_bytes(value)
    path.write_bytes(data)
    return dict(path=str(path), sha256=sha256(data))


def response(value, **message_fields):
    return json_bytes(dict(choices=[dict(finish_reason='stop', message=dict(
        role='assistant', content=json_bytes(value).decode(), **message_fields))]))


def example(tmp_path, terminal=False):
    # Deliberately different type cardinalities, identifiers, workflows and settings.
    names = ['Workflow composition', 'Permission repair', 'State recovery'] if terminal else ['Value semantics', 'Protocol boundaries']
    adapter = 'synthetic-terminal' if terminal else 'synthetic-library'
    profile = dict(schema_version=1, profile_id='terminal-v2' if terminal else 'library-v1',
        adapter_id=adapter, solver_id='synthetic-solver', settings=(
            dict(delivery='filesystem-state', allowed_tools=['shell'], reset={'kind': 'snapshot'})
            if terminal else dict(delivery='patch', budget={'turns': 7}, custom_flag=True)))
    tasks = dict(schema_version=1, tasks=[dict(task_id=f'target-{i}',
        statement=f'Public task requirement {name}', evidence='Synthetic observed feedback only')
        for i, name in enumerate(names)])
    taxonomy = dict(schema_version=1, types=[dict(type_id=f'capability-{10-i}', name=name,
        definition=f'Reusable skill {name}', includes=['Mechanism-dependent operations'],
        excludes=['Unrelated operation'], evidence_task_ids=[f'target-{i}'])
        for i, name in enumerate(names)], task_assignments=[
            dict(task_id=f'target-{i}', type_id=f'capability-{10-i}') for i in range(len(names))],
        unknown_task_ids=[], limitations=['Synthetic sample-induced taxonomy, not benchmark-wide coverage.'])
    source = write_ref(tmp_path / 'adapter-metadata.json', dict(synthetic=True, delivery=profile['settings']['delivery']))
    catalog = dict(schema_version=1, environments=[dict(environment_id=f'env-{i}', adapter_id=adapter,
        description=f'Environment supporting {name}', capabilities=[name],
        readiness='unknown' if i == 0 else 'passed', source_ref=source)
        for i, name in enumerate(names)])
    batch_plan = dict(schema_version=1, directions=[dict(direction_id=f'direction-{i}',
        type_id=f'capability-{10-i}', quota=i+1, environment_ids=[f'env-{i}'],
        author_brief=f'Produce an original task exercising {name}',
        rationale='Synthetic capability match; unknown readiness requires adapter gates.')
        for i, name in enumerate(names)], coverage_gaps=[], limitations=['No actual adapter execution demonstrated.'])
    config = dict(schema_version=1,
        profile_ref=write_ref(tmp_path / 'profile.json', profile),
        targets_ref=write_ref(tmp_path / 'targets.json', tasks),
        catalog_ref=write_ref(tmp_path / 'catalog.json', catalog),
        context_ref=write_ref(tmp_path / 'global.md', b'# Synthetic observations\nUnproven hypotheses only.\n', raw=True),
        target_selected=sum(d['quota'] for d in batch_plan['directions']), planner=dict(
            endpoint='https://planner.invalid/v1', request_model='operator-selected-model',
            credential_env=None, temperature=0, max_tokens=1234, timeout_seconds=5,
            reasoning_effort='high'))
    config_path = tmp_path / 'config.json'
    write_ref(config_path, config)
    return config_path, config, taxonomy, batch_plan


class Fake:
    def __init__(self, *values):
        self.values = iter(values)
        self.calls = []

    def __call__(self, payload, planner_config, credential):
        self.calls.append((deepcopy(payload), deepcopy(planner_config), credential))
        value = next(self.values)
        if isinstance(value, Exception):
            raise value
        return value


def run(tmp_path, terminal=False):
    config_path, config, taxonomy, batch_plan = example(tmp_path, terminal)
    fake = Fake(response(taxonomy), response(batch_plan))
    receipt = planning.plan(config_path, tmp_path / 'out', transport=fake)
    return receipt, fake, config, taxonomy, batch_plan


@pytest.mark.parametrize('terminal', [False, True])
def test_dynamic_profiles_complete_graph_and_target_first(tmp_path, terminal):
    receipt, fake, config, taxonomy, batch_plan = run(tmp_path, terminal)
    assert receipt['request_count'] == 2
    assert receipt['token_budget_verified'] is False
    graph = planning.load_manifest(receipt['manifest_ref'])
    assert set(graph) == {'manifest', 'profile', 'targets', 'catalog', 'context_text', 'taxonomy', 'plan'}
    assert graph['taxonomy'] == taxonomy and graph['plan'] == batch_plan
    assert graph['manifest']['bindings']['context_ref'] == config['context_ref']
    first = json.loads(fake.calls[0][0]['messages'][1]['content'])['data']
    second = json.loads(fake.calls[1][0]['messages'][1]['content'])['data']
    assert set(first) == {'profile', 'targets', 'context_text'}
    assert 'catalog' not in first and 'target_selected' not in first
    assert second['target_count_by_type'] == {row['type_id']: 1 for row in taxonomy['types']}
    assert 'task_assignments' not in second['taxonomy_summary']
    assert all('evidence_task_ids' not in row for row in second['taxonomy_summary']['types'])
    assert all('source_ref' not in row for row in second['catalog']['environments'])
    assert second['full_catalog_size'] == len(graph['catalog']['environments'])
    assert 'retrieval_ref' in graph['manifest']
    assert all('tools' not in c[0] and c[0]['temperature'] == 0 and
               c[0]['reasoning_effort'] == 'high' for c in fake.calls)
    assert 'unknown' in (tmp_path / 'out' / 'plan.md').read_text()
    assert (tmp_path / 'out').stat().st_mode & 0o777 == 0o700
    assert all(p.stat().st_mode & 0o777 == 0o600 for p in (tmp_path / 'out').iterdir())


def test_registered_schemas_match_core_and_standalone_jsonschema(tmp_path):
    import jsonschema
    receipt, _, config, taxonomy, batch_plan = run(tmp_path)
    graph = planning.load_manifest(receipt['manifest_ref'])
    values = {'batch-planning-config': config, 'planning-profile': graph['profile'],
        'planning-targets': graph['targets'], 'planning-catalog': graph['catalog'],
        'batch-taxonomy': taxonomy, 'batch-plan': batch_plan,
        'batch-plan-manifest': graph['manifest']}
    for kind, value in values.items():
        jsonschema.Draft202012Validator.check_schema(DOCUMENTS[kind])
        jsonschema.validate(value, DOCUMENTS[kind])
        validate_document(kind, value)


@pytest.mark.parametrize('mutation', ['missing', 'extra', 'duplicate', 'unknown-type', 'wrong-evidence',
    'empty-evidence', 'duplicate-type', 'unknown-target', 'unknown-residual', 'unused-type'])
def test_taxonomy_mapping_fail_closed(tmp_path, mutation):
    path, _, taxonomy, batch_plan = example(tmp_path)
    if mutation == 'missing': taxonomy['task_assignments'].pop()
    if mutation == 'extra': taxonomy['task_assignments'].append(dict(task_id='intruder', type_id='capability-10'))
    if mutation == 'duplicate': taxonomy['task_assignments'].append(deepcopy(taxonomy['task_assignments'][0]))
    if mutation == 'unknown-type': taxonomy['task_assignments'][0]['type_id'] = 'other'
    if mutation == 'wrong-evidence': taxonomy['types'][0]['evidence_task_ids'] = ['target-1']
    if mutation == 'empty-evidence': taxonomy['types'][0]['evidence_task_ids'] = []
    if mutation == 'duplicate-type': taxonomy['types'].append(deepcopy(taxonomy['types'][0]))
    if mutation == 'unknown-target': taxonomy['types'][0]['evidence_task_ids'] = ['absent']
    if mutation == 'unknown-residual':
        taxonomy['task_assignments'].pop()
        taxonomy['types'].pop()
        taxonomy['unknown_task_ids'] = ['target-1']
    if mutation == 'unused-type':
        extra = deepcopy(taxonomy['types'][0]); extra['type_id'] = 'unused'
        taxonomy['types'].append(extra)
    fake = Fake(response(taxonomy), response(batch_plan))
    with pytest.raises(ContractError): planning.plan(path, tmp_path / 'out', transport=fake)
    assert len(fake.calls) == 1
    assert not (tmp_path / 'out' / 'manifest.json').exists()
    assert (tmp_path / 'out' / 'failure.json').exists()


@pytest.mark.parametrize('mutation', ['missing-type', 'duplicate-type', 'duplicate-direction', 'zero', 'negative',
    'float', 'bool', 'quota-sum', 'unknown-env', 'empty-env', 'duplicate-env', 'blocked', 'adapter', 'gaps', 'extra-field'])
def test_plan_quota_environment_and_coverage_rejection(tmp_path, mutation):
    path, config, taxonomy, batch_plan = example(tmp_path)
    if mutation == 'missing-type': batch_plan['directions'].pop()
    if mutation == 'duplicate-type': batch_plan['directions'][1]['type_id'] = batch_plan['directions'][0]['type_id']
    if mutation == 'duplicate-direction': batch_plan['directions'][1]['direction_id'] = batch_plan['directions'][0]['direction_id']
    if mutation in {'zero', 'negative', 'float', 'bool'}:
        batch_plan['directions'][0]['quota'] = {'zero': 0, 'negative': -1, 'float': 1.0, 'bool': True}[mutation]
    if mutation == 'quota-sum': batch_plan['directions'][0]['quota'] = 99
    if mutation == 'unknown-env': batch_plan['directions'][0]['environment_ids'] = ['absent']
    if mutation == 'empty-env': batch_plan['directions'][0]['environment_ids'] = []
    if mutation == 'duplicate-env': batch_plan['directions'][0]['environment_ids'] *= 2
    if mutation in {'blocked', 'adapter'}:
        cat = json.loads(Path(config['catalog_ref']['path']).read_text())
        cat['environments'][0]['readiness' if mutation == 'blocked' else 'adapter_id'] = 'blocked' if mutation == 'blocked' else 'other-adapter'
        config['catalog_ref'] = write_ref(Path(config['catalog_ref']['path']), cat)
        write_ref(path, config)
    if mutation == 'gaps': batch_plan['coverage_gaps'] = [dict(type_id='capability-10', reason='Required capability missing')]
    if mutation == 'extra-field': batch_plan['execute_command'] = 'never execute'
    fake = Fake(response(taxonomy), response(batch_plan))
    with pytest.raises(ContractError): planning.plan(path, tmp_path / 'out', transport=fake)
    assert len(fake.calls) == (1 if mutation in {'blocked', 'adapter'} else 2)
    assert not (tmp_path / 'out' / 'manifest.json').exists()


@pytest.mark.parametrize('bad', [b'not json', b'{"choices":[],"choices":[]}', b'{"x":NaN}', b'[]',
    b'{"choices":[]}', b'{"choices":[{}]}', b'\xff', b'x' * (planning.RESPONSE_BYTES + 1), 'not bytes'])
def test_bad_transport_responses_no_retry(tmp_path, bad):
    path, _, _, _ = example(tmp_path)
    fake = Fake(bad)
    with pytest.raises(ContractError): planning.plan(path, tmp_path / 'out', transport=fake)
    assert len(fake.calls) == 1
    assert (tmp_path / 'out' / 'failure.json').exists()


@pytest.mark.parametrize('finish', ['length', 'tool_calls', 'function_call', None, 'content_filter'])
def test_incomplete_finish_forbidden(tmp_path, finish):
    path, _, taxonomy, _ = example(tmp_path)
    wire = strict_json(response(taxonomy), planning.RESPONSE_BYTES)
    wire['choices'][0]['finish_reason'] = finish
    fake = Fake(json_bytes(wire))
    with pytest.raises(ContractError): planning.plan(path, tmp_path / 'out', transport=fake)
    assert len(fake.calls) == 1


@pytest.mark.parametrize('field', ['tool_calls', 'function_call', 'function_calls', 'tools', 'refusal'])
def test_tool_fields_and_refusal_forbidden(tmp_path, field):
    path, _, taxonomy, _ = example(tmp_path)
    fake = Fake(response(taxonomy, **{field: ['unexpected']}))
    with pytest.raises(ContractError): planning.plan(path, tmp_path / 'out', transport=fake)


def test_transport_exception_never_retries_or_persists_message(tmp_path):
    path, _, _, _ = example(tmp_path)
    fake = Fake(RuntimeError('sensitive transport message'))
    with pytest.raises(ContractError) as exc: planning.plan(path, tmp_path / 'out', transport=fake)
    assert 'sensitive' not in str(exc.value)
    assert len(fake.calls) == 1
    assert all(b'sensitive transport message' not in p.read_bytes() for p in (tmp_path / 'out').iterdir())


def test_output_never_reused(tmp_path):
    receipt, fake, _, _, _ = run(tmp_path)
    before = (tmp_path / 'out' / 'manifest.json').read_bytes()
    with pytest.raises(FileExistsError): planning.plan(tmp_path / 'config.json', tmp_path / 'out', transport=fake)
    assert len(fake.calls) == 2 and before == Path(receipt['manifest_ref']['path']).read_bytes()


@pytest.mark.parametrize('which', ['profile_ref', 'targets_ref', 'catalog_ref', 'context_ref', 'taxonomy_ref', 'plan_ref', 'source_ref', 'manifest'])
def test_manifest_graph_sha_tampering(tmp_path, which):
    receipt, _, _, _, _ = run(tmp_path)
    ref = receipt['manifest_ref']
    manifest = json.loads(Path(ref['path']).read_text())
    if which in manifest['bindings']: target = manifest['bindings'][which]['path']
    elif which in {'taxonomy_ref', 'plan_ref'}: target = manifest[which]['path']
    elif which == 'source_ref': target = tmp_path / 'adapter-metadata.json'
    else: target = ref['path']
    with Path(target).open('ab') as stream: stream.write(b' ')
    with pytest.raises(ContractError): planning.load_manifest(ref)


def test_manifest_logic_checked_even_when_attacker_updates_hashes(tmp_path):
    receipt, _, _, _, _ = run(tmp_path)
    manifest_path = Path(receipt['manifest_ref']['path'])
    manifest = json.loads(manifest_path.read_text())
    batch_plan = json.loads(Path(manifest['plan_ref']['path']).read_text())
    batch_plan['directions'][0]['quota'] = 500
    manifest['plan_ref'] = write_ref(Path(manifest['plan_ref']['path']), batch_plan)
    ref = write_ref(manifest_path, manifest)
    with pytest.raises(ContractError): planning.load_manifest(ref)


def test_drift_between_calls_has_no_manifest(tmp_path):
    path, config, taxonomy, batch_plan = example(tmp_path)
    fake = Fake(response(taxonomy), response(batch_plan))
    def mutate(payload, planner_config, credential):
        raw = fake(payload, planner_config, credential)
        if len(fake.calls) == 2: Path(config['context_ref']['path']).write_text('Changed context')
        return raw
    with pytest.raises(ContractError): planning.plan(path, tmp_path / 'out', transport=mutate)
    assert len(fake.calls) == 2 and not (tmp_path / 'out' / 'manifest.json').exists()


def test_too_fine_taxonomy_rejects_before_environment_request(tmp_path):
    path, config, taxonomy, batch_plan = example(tmp_path)
    config['target_selected'] = 1
    write_ref(path, config)
    fake = Fake(response(taxonomy), response(batch_plan))
    with pytest.raises(ContractError): planning.plan(path, tmp_path / 'out', transport=fake)
    assert len(fake.calls) == 1


@pytest.mark.parametrize('location', ['unset', 'input', 'escaped-input', 'source'])
def test_credentials_fail_before_persistence(tmp_path, monkeypatch, location):
    path, config, taxonomy, _ = example(tmp_path)
    secret = 'fake-private-token-123456'
    config['planner']['credential_env'] = 'SYNTHETIC_PLANNER_KEY'
    write_ref(path, config)
    if location != 'unset': monkeypatch.setenv('SYNTHETIC_PLANNER_KEY', secret)
    if location in {'input', 'escaped-input'}:
        profile = json.loads(Path(config['profile_ref']['path']).read_text())
        profile['settings']['unsafe'] = secret
        raw = json_bytes(profile)
        if location == 'escaped-input': raw = raw.replace(secret.encode(), ''.join(f'\\u{ord(c):04x}' for c in secret).encode())
        config['profile_ref'] = write_ref(Path(config['profile_ref']['path']), raw, raw=True)
        write_ref(path, config)
    if location == 'source':
        catalog = json.loads(Path(config['catalog_ref']['path']).read_text())
        source = write_ref(tmp_path / 'adapter-metadata.json', secret.encode(), raw=True)
        for env in catalog['environments']: env['source_ref'] = source
        config['catalog_ref'] = write_ref(Path(config['catalog_ref']['path']), catalog)
        write_ref(path, config)
    fake = Fake(response(taxonomy))
    with pytest.raises(ContractError): planning.plan(path, tmp_path / 'out', transport=fake)
    assert not fake.calls and not (tmp_path / 'out').exists()


def test_response_credentials_redacted_in_nested_json_before_validation(tmp_path, monkeypatch):
    path, config, taxonomy, batch_plan = example(tmp_path)
    secret = 'fake-private-token-123456'
    monkeypatch.setenv('SYNTHETIC_PLANNER_KEY', secret)
    config['planner']['credential_env'] = 'SYNTHETIC_PLANNER_KEY'; write_ref(path, config)
    taxonomy['limitations'].append('echo ' + secret)
    wire = response(taxonomy).replace(secret.encode(), ''.join(f'\\\\u{ord(c):04x}' for c in secret).encode())
    fake = Fake(wire, response(batch_plan))
    receipt = planning.plan(path, tmp_path / 'out', transport=fake)
    assert fake.calls[0][2] == secret
    loaded = planning.load_manifest(receipt['manifest_ref'])
    assert loaded['taxonomy']['limitations'][-1] == 'echo [REDACTED]'
    for entry in (tmp_path / 'out').iterdir():
        assert secret.encode() not in entry.read_bytes()
    assert 'Authorization' not in (tmp_path / 'out' / 'stage-a-request.json').read_text()


def test_unparseable_credential_response_never_saved(tmp_path, monkeypatch):
    path, config, _, _ = example(tmp_path)
    secret = 'fake-private-token-123456'
    monkeypatch.setenv('SYNTHETIC_PLANNER_KEY', secret)
    config['planner']['credential_env'] = 'SYNTHETIC_PLANNER_KEY'; write_ref(path, config)
    fake = Fake(b'invalid ' + secret.encode())
    with pytest.raises(ContractError): planning.plan(path, tmp_path / 'out', transport=fake)
    assert all(secret.encode() not in p.read_bytes() for p in (tmp_path / 'out').iterdir())


@pytest.mark.parametrize('mutation', ['endpoint-auth', 'endpoint-query', 'endpoint-control', 'temperature', 'version', 'settings-type', 'duplicate-target', 'duplicate-env', 'oversize-text', 'nonfinite-settings', 'unknown-field'])
def test_strict_input_contracts(tmp_path, mutation):
    path, config, _, _ = example(tmp_path)
    if mutation == 'endpoint-auth': config['planner']['endpoint'] = 'https://user:pass@planner.invalid/v1'
    if mutation == 'endpoint-query': config['planner']['endpoint'] += '?token=oops'
    if mutation == 'endpoint-control': config['planner']['endpoint'] += '\n'
    if mutation == 'temperature': config['planner']['temperature'] = 0.6
    if mutation == 'version': config['schema_version'] = 2
    if mutation == 'unknown-field': config['execute'] = True
    if mutation in {'settings-type', 'nonfinite-settings'}:
        profile = json.loads(Path(config['profile_ref']['path']).read_text())
        profile['settings'] = [] if mutation == 'settings-type' else {'bad': float('inf')}
        raw = json.dumps(profile).encode()
        config['profile_ref'] = write_ref(Path(config['profile_ref']['path']), raw, raw=True)
    if mutation in {'duplicate-target', 'oversize-text'}:
        targets = json.loads(Path(config['targets_ref']['path']).read_text())
        if mutation == 'duplicate-target': targets['tasks'].append(deepcopy(targets['tasks'][0]))
        else: targets['tasks'][0]['statement'] = 'x' * 262145
        config['targets_ref'] = write_ref(Path(config['targets_ref']['path']), targets)
    if mutation == 'duplicate-env':
        catalog = json.loads(Path(config['catalog_ref']['path']).read_text())
        catalog['environments'].append(deepcopy(catalog['environments'][0]))
        config['catalog_ref'] = write_ref(Path(config['catalog_ref']['path']), catalog)
    write_ref(path, config)
    fake = Fake()
    with pytest.raises(ContractError): planning.plan(path, tmp_path / 'out', transport=fake)
    assert not fake.calls and not (tmp_path / 'out').exists()


def test_context_is_arbitrary_utf8_markdown_not_swe_schema(tmp_path):
    receipt, _, _, _, _ = run(tmp_path, True)
    assert planning.load_manifest(receipt['manifest_ref'])['context_text'].startswith('# Synthetic')


def test_dry_run_and_help_never_create_output(tmp_path, capsys):
    path, _, _, _ = example(tmp_path)
    assert planning.main(['--config', str(path), '--output', str(tmp_path / 'out'), '--dry-run']) == 0
    assert not (tmp_path / 'out').exists()
    assert json.loads(capsys.readouterr().out)['requests'] == 0
    with pytest.raises(SystemExit) as exc: planning.main(['--help'])
    assert exc.value.code == 0
    assert not (tmp_path / 'out').exists()


def test_large_catalog_is_preserved_not_truncated(tmp_path):
    path, config, taxonomy, batch_plan = example(tmp_path)
    catalog = json.loads(Path(config['catalog_ref']['path']).read_text())
    prototypes = catalog['environments']
    catalog['environments'] = [dict(deepcopy(prototypes[i % len(prototypes)]), environment_id=f'env-{i}')
                               for i in range(4708)]
    config['catalog_ref'] = write_ref(Path(config['catalog_ref']['path']), catalog)
    write_ref(path, config)
    fake = Fake(response(taxonomy), response(batch_plan))
    receipt = planning.plan(path, tmp_path / 'out', transport=fake)
    data = json.loads(fake.calls[1][0]['messages'][1]['content'])['data']
    assert len(data['catalog']['environments']) == 40
    assert all(len(ids) == 20 for ids in data['candidate_sets_by_type'].values())
    assert len(planning.load_manifest(receipt['manifest_ref'])['catalog']['environments']) == 4708


@pytest.mark.parametrize('raw', [bytes([255]), bytes([32, 32, 10])])
def test_context_requires_nonempty_utf8(tmp_path, raw):
    path, config, _, _ = example(tmp_path)
    config['context_ref'] = write_ref(Path(config['context_ref']['path']), raw, raw=True)
    write_ref(path, config)
    with pytest.raises(ContractError): planning.plan(path, tmp_path / 'out', transport=Fake())
    assert not (tmp_path / 'out').exists()


def test_ref_sha_failure_precedes_any_transport(tmp_path):
    path, config, _, _ = example(tmp_path)
    config['profile_ref']['sha256'] = '0' * 64
    write_ref(path, config)
    with pytest.raises(ContractError): planning.plan(path, tmp_path / 'out', transport=Fake())
    assert not (tmp_path / 'out').exists()


def test_redaction_revalidates_identifier_contract(tmp_path, monkeypatch):
    path, config, taxonomy, _ = example(tmp_path)
    secret = 'secret-id'
    monkeypatch.setenv('SYNTHETIC_PLANNER_KEY', secret)
    config['planner']['credential_env'] = 'SYNTHETIC_PLANNER_KEY'
    write_ref(path, config)
    taxonomy['types'][0]['type_id'] = secret
    taxonomy['task_assignments'][0]['type_id'] = secret
    fake = Fake(response(taxonomy))
    with pytest.raises(ContractError): planning.plan(path, tmp_path / 'out', transport=fake)
    assert len(fake.calls) == 1
    assert all(secret.encode() not in p.read_bytes() for p in (tmp_path / 'out').iterdir())


def test_output_artifact_drift_prevents_manifest(tmp_path):
    path, _, taxonomy, batch_plan = example(tmp_path)
    fake = Fake(response(taxonomy), response(batch_plan))
    def mutate(payload, planner_config, credential):
        raw = fake(payload, planner_config, credential)
        if len(fake.calls) == 2:
            with (tmp_path / 'out' / 'taxonomy.json').open('ab') as stream: stream.write(b' ')
        return raw
    with pytest.raises(ContractError): planning.plan(path, tmp_path / 'out', transport=mutate)
    assert not (tmp_path / 'out' / 'manifest.json').exists()


def test_oversize_input_ref_rejected_without_truncation(tmp_path):
    path, config, _, _ = example(tmp_path)
    config['context_ref'] = write_ref(Path(config['context_ref']['path']), b'x' * (planning.CONTEXT_BYTES+1), raw=True)
    write_ref(path, config)
    with pytest.raises(ContractError): planning.plan(path, tmp_path / 'out', transport=Fake())
    assert not (tmp_path / 'out').exists()
