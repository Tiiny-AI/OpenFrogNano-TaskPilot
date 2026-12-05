"""Offline bounded-parallel analysis, frozen taxonomy, and failure-drain checks."""

from copy import deepcopy
import json
import threading

import pytest

from taskpilot.analysis.analyzer import analyze, deterministic_report
from taskpilot.analysis.context import json_bytes, load_config, load_context, sha256
from taskpilot.contracts.shapes import ContractError, schema_document, validate_document
from test_analysis import FakeModel, config_for, evidence, model_response  # noqa: F401


TAXONOMY = {'path-handling': 'Path parsing and normalization'}
TAXONOMY_RESPONSE = {'task_types': [
    {'type_id': 'path-handling', 'description': TAXONOMY['path-handling']},
]}
WAIT_SECONDS = 10


@pytest.fixture(autouse=True)
def forbid_network(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail('Parallel analysis tests must not use sockets or production transports')
    monkeypatch.setattr('socket.socket', forbidden)
    monkeypatch.setattr('socket.create_connection', forbidden)
    monkeypatch.setattr('urllib.request.OpenerDirector.open', forbidden)


def parallel_config(tmp_path, evidence_data, max_concurrency):
    path = config_for(tmp_path, evidence_data)
    data = json.loads(path.read_bytes())
    data['analyst']['max_concurrency'] = max_concurrency
    path.write_bytes(json_bytes(data))
    return path


def synthetic_evidence(evidence_data, count):
    result = deepcopy(evidence_data)
    tasks = []
    for index in range(count):
        # Keep mixed pass, budget/protocol failure, and excluded infra outcomes
        # so scheduling checks also exercise nontrivial per-seed metrics.
        task = deepcopy(evidence_data['tasks'][index % len(evidence_data['tasks'])])
        task.update(task_id=f'task-{index:04d}', statement=f'Normalize path boundary case {index}.')
        tasks.append(task)
    # Deliberately unsorted input: completion order and source order must not leak
    # into deterministic classification, metric, or context ordering.
    result['tasks'] = list(reversed(tasks))
    result['expected_task_ids'] = [task['task_id'] for task in tasks]
    return result


def classification(task_id):
    return dict(task_id=task_id, type_id='path-handling',
        type_description='Noncanonical wording returned by a mapper',
        analysis='UNPROVEN: boundary handling hypothesis.')


class ParallelModel:
    """Thread-safe transport recorder; synchronization uses bounded events only."""

    def __init__(self, evidence_data, on_map=None, taxonomy_response=None):
        self.task_ids = sorted(task['task_id'] for task in evidence_data['tasks'])
        self.on_map = on_map
        self.taxonomy_response = (deepcopy(TAXONOMY_RESPONSE) if taxonomy_response is None
                                  else taxonomy_response)
        self.lock = threading.Lock()
        self.inputs = []
        self.map_started = []
        self.map_finished = []
        self.finished_events = {task_id: threading.Event() for task_id in self.task_ids}
        self.inflight = 0
        self.peak = 0
        self.reduce_calls = 0

    def __call__(self, payload, analyst, credential):
        data = json.loads(payload['messages'][1]['content'])
        with self.lock:
            self.inputs.append(deepcopy(data))
        if 'tasks' in data:
            assert set(data) == {'tasks', 'total_tasks'}
            assert data['total_tasks'] == len(self.task_ids)
            assert [task['task_id'] for task in data['tasks']] == self.task_ids
            assert all(set(task) == {'task_id', 'repository', 'statement'} for task in data['tasks'])
            return model_response(self.taxonomy_response)
        if 'task' in data:
            assert set(data) == {'task', 'taxonomy'}
            assert data['taxonomy'] == TAXONOMY
            task_id = data['task']['task_id']
            with self.lock:
                self.map_started.append(task_id)
                self.inflight += 1
                self.peak = max(self.peak, self.inflight)
            try:
                result = self.on_map(task_id, self) if self.on_map else classification(task_id)
                return model_response(result)
            finally:
                with self.lock:
                    self.inflight -= 1
                    self.map_finished.append(task_id)
                self.finished_events[task_id].set()
        with self.lock:
            assert self.inflight == 0, 'Global synthesis must wait for every map to finish'
            assert sorted(self.map_finished) == self.task_ids
            self.reduce_calls += 1
        return model_response(dict(objectives=[dict(type_id='path-handling',
            goal='Generate tasks requiring robust path normalization.',
            failure_hypothesis='Boundary cases may be under-tested.',
            evidence_task_ids=[self.task_ids[0]],
            example='Require handling a relative path containing an empty segment.')],
            limitations=['Validation outcomes do not establish a causal mechanism.']))


def assert_audits(root, receipt, expected_calls):
    assert receipt['request_count'] == expected_calls
    assert json.loads((root / 'completed.json').read_bytes()) == receipt
    stems = [f'call-{index:04d}' for index in range(1, expected_calls + 1)]
    for suffix in ('-request.json', '-response.raw', '-response.json'):
        expected = {stem + suffix for stem in stems}
        actual = {path.name for path in root.glob('call-*' + suffix)}
        assert actual == expected
        assert expected <= receipt['artifacts'].keys()
    for name, digest in receipt['artifacts'].items():
        assert sha256((root / name).read_bytes()) == digest
    for stem in stems:
        assert json.loads((root / (stem + '-response.raw')).read_bytes()) == json.loads(
            (root / (stem + '-response.json')).read_bytes())


def test_parallel_cap_overlap_rolling_window_frozen_taxonomy_and_audits(tmp_path, evidence):
    data = synthetic_evidence(evidence, 9)
    first_wave = set(sorted(data['expected_task_ids'])[:3])
    first_ready = threading.Event()
    next_started = threading.Event()

    def on_map(task_id, model):
        with model.lock:
            if first_wave <= set(model.map_started):
                first_ready.set()
        if task_id in first_wave:
            assert first_ready.wait(WAIT_SECONDS), 'Three classifiers never overlapped'
        if task_id == 'task-0000':
            # A fixed-size batch implementation would deadlock here: a rolling
            # window must replace a completed peer while this call is still live.
            assert next_started.wait(WAIT_SECONDS), 'Classification was batched, not rolling'
        elif task_id not in first_wave:
            next_started.set()
        return classification(task_id)

    model = ParallelModel(data, on_map=on_map)
    root = tmp_path / 'out'
    receipt = analyze(parallel_config(tmp_path, data, 3), root, transport=model)
    assert model.peak == 3
    assert model.inflight == 0
    assert model.reduce_calls == 1
    assert model.map_finished.index('task-0000') > 0
    assert len(model.inputs) == len(data['tasks']) + 2
    assert 'tasks' in model.inputs[0]
    assert 'task_types' in model.inputs[-1]
    maps = [item for item in model.inputs if 'task' in item]
    assert sorted(item['task']['task_id'] for item in maps) == sorted(data['expected_task_ids'])
    assert all(item['taxonomy'] == TAXONOMY for item in maps)
    assert json.loads((root / 'taxonomy.json').read_bytes()) == TAXONOMY
    started = json.loads((root / 'started.json').read_bytes())
    assert started['max_concurrency'] == receipt['max_concurrency'] == 3
    assert started['peak_inflight'] == 0
    assert receipt['peak_inflight'] == 3
    classifications = json.loads((root / 'classifications.json').read_bytes())
    assert [item['task_id'] for item in classifications] == sorted(data['expected_task_ids'])
    assert all(item['type_description'] == TAXONOMY[item['type_id']] for item in classifications)
    report = json.loads((root / 'report.json').read_bytes())
    assert report == deterministic_report(data, classifications)
    assert report['per_seed'][0]['pass_at_1'] == 1 / 3
    assert report['per_seed'][1]['pass_at_1'] == 1 / 2
    assert report['equal_seed_mean'] == (1 / 3 + 1 / 2) / 2
    context = load_context(receipt['context_ref'])
    assert context['task_types'] == [dict(type_id='path-handling',
        description=TAXONOMY['path-handling'], task_ids=sorted(data['expected_task_ids']))]
    assert_audits(root, receipt, len(data['tasks']) + 2)


def test_parallel_out_of_order_completion_keeps_metrics_context_and_reduce_deterministic(tmp_path, evidence):
    data = synthetic_evidence(evidence, 6)
    artifacts = []
    reduce_inputs = []
    completion_orders = []
    for reverse in (False, True):
        run_dir = tmp_path / ('reverse' if reverse else 'forward')
        run_dir.mkdir()
        ready = threading.Event()
        first_wave = {'task-0000', 'task-0001', 'task-0002'}

        def on_map(task_id, model):
            with model.lock:
                if first_wave <= set(model.map_started):
                    ready.set()
            if task_id in first_wave:
                assert ready.wait(WAIT_SECONDS)
            if reverse and task_id == 'task-0000':
                assert model.finished_events['task-0002'].wait(WAIT_SECONDS)
            elif not reverse and task_id == 'task-0002':
                assert model.finished_events['task-0000'].wait(WAIT_SECONDS)
            return classification(task_id)

        model = ParallelModel(data, on_map=on_map)
        root = run_dir / 'out'
        receipt = analyze(parallel_config(run_dir, data, 3), root, transport=model)
        artifacts.append(tuple((root / name).read_bytes() for name in
                               ('classifications.json', 'report.json', 'context.json', 'taxonomy.json')))
        reduce_inputs.append(model.inputs[-1])
        completion_orders.append(model.map_finished)
        assert receipt['peak_inflight'] == 3
    assert completion_orders[0].index('task-0000') < completion_orders[0].index('task-0002')
    assert completion_orders[1].index('task-0002') < completion_orders[1].index('task-0000')
    assert artifacts[0] == artifacts[1]
    assert reduce_inputs[0] == reduce_inputs[1]


def test_parallel_400_tasks_really_reach_400_inflight_without_sockets(tmp_path, evidence):
    data = synthetic_evidence(evidence, 400)
    all_started = threading.Event()

    def on_map(task_id, model):
        with model.lock:
            if model.inflight == 400:
                all_started.set()
        assert all_started.wait(20), 'Executor failed to reach 400 concurrent fake calls'
        return classification(task_id)

    model = ParallelModel(data, on_map=on_map)
    root = tmp_path / 'out'
    receipt = analyze(parallel_config(tmp_path, data, 400), root, transport=model)
    assert all_started.is_set()
    assert model.peak == receipt['peak_inflight'] == 400
    assert receipt['max_concurrency'] == 400
    assert len(model.map_started) == len(set(model.map_started)) == 400
    assert len(model.map_finished) == 400
    assert model.reduce_calls == 1
    assert_audits(root, receipt, 402)


@pytest.mark.parametrize('bad_taxonomy', [
    {},
    {'task_types': []},
    {'task_types': 'path-handling'},
    {'task_types': [{'type_id': 'path-handling'}]},
    {'task_types': [{'type_id': 'path-handling', 'description': ''}]},
    {'task_types': [{'type_id': 'path-handling', 'description': 'Paths', 'extra': True}]},
    {'task_types': TAXONOMY_RESPONSE['task_types'] * 2},
    {'task_types': [{'type_id': f'type-{index}', 'description': 'Paths'} for index in range(65)]},
    {**TAXONOMY_RESPONSE, 'unexpected': True},
])
def test_invalid_taxonomy_aborts_before_maps_and_reduce_no_retry(tmp_path, evidence, bad_taxonomy):
    model = ParallelModel(evidence, taxonomy_response=bad_taxonomy)
    config = parallel_config(tmp_path, evidence, 3)
    root = tmp_path / 'out'
    with pytest.raises(ContractError, match='no retry or resume'):
        analyze(config, root, transport=model)
    assert len(model.inputs) == 1
    assert model.map_started == []
    assert model.reduce_calls == 0
    failure = json.loads((root / 'failure.json').read_bytes())
    assert failure['request_count'] == 1
    assert failure['no_retry'] and failure['no_resume']
    assert not (root / 'completed.json').exists()
    assert not (root / 'context.json').exists()
    with pytest.raises(FileExistsError):
        analyze(config, root, transport=model)
    assert len(model.inputs) == 1


@pytest.mark.parametrize('failure_kind', ['unknown_type', 'transport_error'])
def test_parallel_failure_stops_admission_drains_started_calls_and_skips_reduce(tmp_path, evidence, failure_kind):
    data = synthetic_evidence(evidence, 12)
    first_ready = threading.Event()
    bad_returned = threading.Event()
    release_started = threading.Event()
    analysis_done = threading.Event()
    errors = []

    def on_map(task_id, model):
        with model.lock:
            if len(model.map_started) == 3:
                first_ready.set()
        assert first_ready.wait(WAIT_SECONDS)
        if task_id == 'task-0000':
            bad_returned.set()
            if failure_kind == 'transport_error':
                raise RuntimeError('fake transport failure; never retry')
            return dict(classification(task_id), type_id='invented-type')
        assert release_started.wait(WAIT_SECONDS), 'Started calls were not released for draining'
        return classification(task_id)

    model = ParallelModel(data, on_map=on_map)
    config = parallel_config(tmp_path, data, 3)
    root = tmp_path / 'out'

    def run_analysis():
        try:
            analyze(config, root, transport=model)
        except BaseException as exc:
            errors.append(exc)
        finally:
            analysis_done.set()

    thread = threading.Thread(target=run_analysis, daemon=True)
    thread.start()
    try:
        assert bad_returned.wait(WAIT_SECONDS), 'Failure call never started'
        assert not analysis_done.wait(0.1), 'Analysis returned before started calls drained'
    finally:
        release_started.set()
        thread.join(WAIT_SECONDS)
    assert not thread.is_alive(), 'Failure cleanup did not finish within the bounded wait'
    assert len(errors) == 1 and isinstance(errors[0], ContractError)
    assert 'no retry or resume' in str(errors[0])
    assert model.inflight == 0
    assert sorted(model.map_started) == ['task-0000', 'task-0001', 'task-0002']
    assert sorted(model.map_finished) == sorted(model.map_started)
    assert len(model.inputs) == 4  # One taxonomy plus three started maps, no global reduce.
    assert model.reduce_calls == 0
    failure = json.loads((root / 'failure.json').read_bytes())
    assert failure['request_count'] == 4
    assert not (root / 'context.json').exists()
    assert not (root / 'completed.json').exists()
    for name, digest in failure['artifacts'].items():
        assert sha256((root / name).read_bytes()) == digest
    with pytest.raises(FileExistsError):
        analyze(config, root, transport=model)
    assert len(model.inputs) == 4


@pytest.mark.parametrize('value', [0, 401, True, False, '3', 1.5])
def test_analysis_concurrency_config_rejects_invalid_values(tmp_path, evidence, value):
    import jsonschema

    path = parallel_config(tmp_path, evidence, value)
    data = json.loads(path.read_bytes())
    with pytest.raises(ContractError):
        load_config(path)
    with pytest.raises(ContractError):
        validate_document('analysis-config', data)
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.Draft202012Validator(schema_document('analysis-config')).validate(data)


@pytest.mark.parametrize('value', [1, 400])
def test_analysis_concurrency_config_accepts_inclusive_boundaries(tmp_path, evidence, value):
    import jsonschema

    path = parallel_config(tmp_path, evidence, value)
    data, _ = load_config(path)
    assert data['analyst']['max_concurrency'] == value
    validate_document('analysis-config', data)
    jsonschema.Draft202012Validator(schema_document('analysis-config')).validate(data)


@pytest.mark.parametrize('explicit', [False, True])
def test_omitted_or_one_concurrency_preserves_serial_request_protocol(tmp_path, evidence, explicit):
    path = parallel_config(tmp_path, evidence, 1) if explicit else config_for(tmp_path, evidence)
    model = FakeModel()
    root = tmp_path / 'out'
    receipt = analyze(path, root, transport=model)
    assert receipt['max_concurrency'] == receipt['peak_inflight'] == 1
    assert receipt['request_count'] == len(evidence['tasks']) + 1
    started = json.loads((root / 'started.json').read_bytes())
    assert started['max_concurrency'] == 1
    assert started['peak_inflight'] == 0
    assert [json.loads(payload['messages'][1]['content'])['task']['task_id']
            for payload in model.calls[:-1]] == sorted(evidence['expected_task_ids'])
    assert 'task_types' in json.loads(model.calls[-1]['messages'][1]['content'])
