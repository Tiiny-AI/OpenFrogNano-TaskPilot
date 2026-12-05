"""SWE boundary for a portable batch plan. Core planning never assumes repositories."""
from collections import Counter
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path

from taskpilot.contracts import ContractError
from taskpilot.contracts.bundle import read_json_file
from taskpilot.generation.environments import encoded, write
from taskpilot.generation import guidance
from taskpilot.planning import load_manifest
from taskpilot.planning_runtime import QuotaClosed, QuotaLedger


def policy(config):
    # Old JSON configurations retain the original reservation and v3 review.
    result = deepcopy(config.get('planning_policy', dict(candidate_multiplier=1, type_check_mode='primary_id')))
    if (not isinstance(result, dict) or set(result) != {'candidate_multiplier', 'type_check_mode'}
            or type(result['candidate_multiplier']) is not int or result['candidate_multiplier'] not in (1, 2)
            or result['type_check_mode'] not in ('primary_id', 'assigned_fit')):
        raise ContractError('Invalid planning policy')
    if 'planning_policy' in config and 'planning' not in config:
        raise ContractError('Planning policy requires a frozen plan')
    return result


def load(config):
    policy(config)
    ref = config.get('planning')
    if ref is None:
        return None
    if not config.get('quality', {}).get('enabled'):
        raise ContractError('Planned SWE rounds require pre-review quality checks')
    context_ref = config['generation'].get('proposer_context')
    if context_ref is None:
        raise ContractError('Planned SWE rounds require their bound proposer context')
    bundle = load_manifest(ref)
    manifest, profile = bundle['manifest'], bundle['profile']
    if manifest['schema_version'] == 2 and policy(config)['type_check_mode'] != 'assigned_fit':
        raise ContractError('V2 dual pools require current-revision assigned_fit')
    if profile['adapter_id'] != 'swe-taskpilot':
        raise ContractError('This runner only implements the swe-taskpilot execution adapter')
    if manifest['target_selected'] != config['admission']['target_task_count']:
        raise ContractError('Planning target differs from the run target')
    if manifest['bindings']['context_ref'] != {key: context_ref[key] for key in ('path', 'sha256')}:
        raise ContractError('Planning context differs from the proposer context')
    context = guidance.load(config['generation'], checkpoint=config['inputs']['checkpoint'])
    solver = context.get('solver') if context.get('format') == 'markdown' else context['binding']['solver']
    expected = dict(checkpoint=config['inputs']['checkpoint'], solver_revision=solver['revision'],
                    calibration=config['calibration'], admission=config['admission'],
                    environment_index=config['inputs']['environment_index'])
    if any(profile['settings'].get(key) != value for key, value in expected.items()):
        raise ContractError('Planning solver, calibration, admission or pool differs from the run')
    index_path = Path(config['inputs']['environment_index']['path'])
    index, _ = read_json_file(index_path)
    pool = {row['environment_id']: row for row in index['environments']}
    catalog = {row['environment_id']: row for row in bundle['catalog']['environments']}
    used = (set(bundle['pools']['eligible_environment_ids']) if 'pools' in bundle else
            {environment for row in bundle['plan']['directions'] for environment in row['environment_ids']})
    for environment_id in used:
        if environment_id not in pool:
            raise ContractError('Planned environment is absent from the run pool')
        actual = catalog[environment_id]['source_ref']
        expected_ref = dict(path=str((index_path.parent / pool[environment_id]['path']).resolve()),
                            sha256=pool[environment_id]['sha256'])
        if actual != expected_ref:
            raise ContractError('Planned environment metadata differs from its pool reference')
    return bundle


def prepare_inputs(run_config, targets_path, output, *, target_format='planning-targets', environment_ids=None,
                   planner_version=1, tokenizer_path=None, context_tokens=131072,
                   candidates_per_type=300, direction_concurrency=None, planner_max_tokens=None):
    """Build factual SWE planner inputs offline; capability labels remain hypotheses."""
    from taskpilot.config import check_run_inputs
    from taskpilot.contracts import validate_document
    from taskpilot.contracts.bundle import _artifact
    from taskpilot.planning import check_planning_document
    if planner_version not in (1, 2):
        raise ContractError('Unsupported planner version')
    if planner_version == 2 and (tokenizer_path is None or not Path(tokenizer_path).is_dir()):
        raise ContractError('Planner v2 preparation requires an existing local tokenizer directory')
    config, config_digest = read_json_file(Path(run_config))
    if 'planning' in config:
        raise ContractError('Prepare planning from an unplanned run configuration')
    validate_document('run-config', config)
    check_run_inputs(config)
    context_ref = config['generation'].get('proposer_context')
    if context_ref is None:
        raise ContractError('Planner preparation requires a bound proposer context')
    context = guidance.load(config['generation'], checkpoint=config['inputs']['checkpoint'])
    solver = context.get('solver') if context.get('format') == 'markdown' else context['binding']['solver']
    targets, target_digest = read_json_file(Path(targets_path))
    if target_format == 'validation-evidence':
        validate_document('validation-evidence', targets)
        if targets['solver'] != solver:
            raise ContractError('Planning target evidence differs from the diagnosed solver')
        targets = dict(schema_version=1, tasks=[dict(task_id=row['task_id'], statement=row['statement'],
            evidence=json.dumps([dict(seed=attempt['seed'], outcome=attempt['outcome'],
                end_reason=attempt['end_reason']) for attempt in row['attempts']], ensure_ascii=False))
            for row in targets['tasks']])
    elif target_format != 'planning-targets':
        raise ContractError('Unsupported planner target format')
    check_planning_document('planning-targets', targets)
    index_path = Path(config['inputs']['environment_index']['path'])
    index, _ = read_json_file(index_path)
    selected = set(environment_ids) if environment_ids is not None else None
    if selected is not None and not selected <= {row['environment_id'] for row in index['environments']}:
        raise ContractError('Requested planning environment is absent from the pool')
    environments = []
    for ref in index['environments']:
        if selected is not None and ref['environment_id'] not in selected:
            continue
        path = _artifact(index_path.parent, ref)
        environment, _ = read_json_file(path)
        validate_document('environment', environment)
        inventory_path = _artifact(index_path.parent, environment['existing_tests'])
        inventory, _ = read_json_file(inventory_path)
        validate_document('existing-tests', inventory)
        files = sorted({item.split('::', 1)[0] for item in inventory['tests']})
        environments.append(dict(environment_id=ref['environment_id'], adapter_id='swe-taskpilot',
            description=f"Repository {environment['repository']}; public test-file cues, not certified semantic capabilities",
            capabilities=['test_runner=' + environment['test_runner']['framework'],
                'existing_test_files=' + ', '.join(files[:8]),
                f'file_cues_shown={min(8, len(files))}; total_test_files={len(files)}'],
            readiness='unknown', source_ref=dict(path=str(path.resolve()), sha256=ref['sha256'])))
    if not environments:
        raise ContractError('No environments selected for planner input')
    profile = dict(schema_version=1, profile_id=config['run_id'] + '-planning', adapter_id='swe-taskpilot',
        solver_id=config['run_id'] + '-solver', settings=dict(checkpoint=config['inputs']['checkpoint'],
            solver_revision=solver['revision'], calibration=config['calibration'], admission=config['admission'],
            environment_index=config['inputs']['environment_index']))
    catalog = dict(schema_version=1, environments=environments)
    check_planning_document('planning-profile', profile)
    check_planning_document('planning-catalog', catalog)
    output = Path(output).absolute()
    output.mkdir(mode=0o700, exist_ok=False)
    os.chmod(output, 0o700)
    refs = {}
    for name, value in [('profile', profile), ('targets', targets), ('catalog', catalog)]:
        raw = encoded(value)
        path = output / (name + '.json')
        with path.open('xb') as stream:
            os.chmod(path, 0o600)
            stream.write(raw)
        refs[name + '_ref'] = dict(path=str(path), sha256=hashlib.sha256(raw).hexdigest())
    teacher = config['generation']
    planner = dict(endpoint=teacher['endpoint'], request_model=teacher['request_model'],
        credential_env=teacher.get('credential_env'), temperature=0,
        max_tokens=teacher.get('max_tokens') or 16384, timeout_seconds=teacher['timeout_seconds'])
    if planner_max_tokens is not None:
        planner['max_tokens'] = planner_max_tokens
    elif planner_version == 2:
        # A full 300-row assessment is substantially longer than an author turn.
        planner['max_tokens'] = 32768
    if teacher.get('reasoning'):
        planner['reasoning_effort'] = teacher['reasoning']['effort']
    planning_config = dict(schema_version=1, **refs,
        context_ref={key: context_ref[key] for key in ('path', 'sha256')},
        target_selected=config['admission']['target_task_count'], planner=planner)
    if planner_version == 2:
        from taskpilot.planning_pools import DEFAULT_SAMPLING
        planning_config.update(schema_version=2, candidates_per_type=candidates_per_type,
            sampling=deepcopy(DEFAULT_SAMPLING),
            token_budget=dict(tokenizer_path=str(Path(tokenizer_path).resolve()), context_tokens=context_tokens))
        if direction_concurrency is not None:
            planning_config['direction_concurrency'] = direction_concurrency
    check_planning_document('batch-planning-config', planning_config)
    write(output, 'planner-config.json', encoded(planning_config))
    write(output, 'preparation.json', encoded(dict(status='prepared_not_planned',
        run_config_ref=dict(path=str(Path(run_config).resolve()), sha256=config_digest),
        original_targets_ref=dict(path=str(Path(targets_path).resolve()), sha256=target_digest),
        target_format=target_format, environment_count=len(environments),
        capability_status='public test-file cues only; no model or execution qualification',
        model_calls=0, no_production_started=True)))
    return dict(config_path=str(output / 'planner-config.json'), environments=len(environments), model_calls=0)


class PlannedRound:
    def __init__(self, config, pool, output):
        self.bundle = load(config)
        self.ref = deepcopy(config['planning'])
        self.policy = policy(config)
        self.ledger = QuotaLedger(self.bundle['plan']['directions'],
                                  candidate_multiplier=self.policy['candidate_multiplier'])
        self.types = [{key: deepcopy(row[key]) for key in ('type_id', 'name', 'definition', 'includes', 'excludes')}
                      for row in self.bundle['taxonomy']['types']]
        self.records = {row['environment_ref']['environment_id']: row for row in pool['sampling_records']
                        if row['environment_ref'] is not None}
        self.blocked = set()
        self.pools = ({r['type_id']: r for r in self.bundle['pools']['directions']}
                      if 'pools' in self.bundle else None)
        self.draw_count = 0
        self.sampling_by_task = {}
        self.sampling_counts = Counter()
        self.sampling_outcomes = Counter()
        self.sampling_errors = Counter()
        self.sampling_fits = Counter()
        self.sampled_environments = {}
        self.accepted_environments = {}
        if self.pools is not None:
            if self.policy['type_check_mode'] != 'assigned_fit':
                raise ContractError('V2 dual pools require current-revision assigned_fit')
            if not set(self.bundle['pools']['eligible_environment_ids']) <= self.records.keys():
                raise ContractError('V2 catalog has environments absent from the sampling population')
        self.output = Path(output) / 'planning'
        snapshot = encoded(self.bundle)
        path = self.output / 'snapshot.json'
        if path.is_symlink() or (path.exists() and path.read_bytes() != snapshot):
            raise ContractError('Frozen batch planning changed; create a new run')
        if not path.exists():
            write(self.output, 'snapshot.json', snapshot)
        policy_path = self.output / 'policy.json'
        if policy_path.is_symlink() or (policy_path.exists() and policy_path.read_bytes() != encoded(self.policy)):
            raise ContractError('Frozen planning policy changed; create a new run')
        if not policy_path.exists():
            write(self.output, 'policy.json', encoded(self.policy))

    def ensure_open(self, task_id):
        direction_id = self.ledger.reserved[task_id]
        if self.ledger.final_remaining(direction_id) <= 0:
            raise QuotaClosed(direction_id)

    def prepare_commit(self, task_id):
        return self.ledger.prepare_commit(task_id)

    def effective_pools(self, type_id):
        pool = self.pools[type_id]
        return ([e for e in pool['priority'] if e not in self.blocked],
                [e for e in pool['exploration'] if e not in self.blocked])

    def choose(self, rng):
        from taskpilot.planning_pools import probabilities
        available = []
        for key, direction in self.ledger.directions.items():
            remaining = self.ledger.remaining(key)
            if self.pools is None:
                environments = [v for v in direction['environment_ids'] if v not in self.blocked]
            else:
                priority, exploration = self.effective_pools(direction['type_id'])
                environments = priority + exploration
            if remaining > 0 and environments:
                available.append((remaining / direction['quota'], direction, environments))
        if not available:
            return None
        maximum = max(row[0] for row in available)
        _, direction, environments = rng.choice([row for row in available if row[0] == maximum])
        if self.pools is None:
            return direction['direction_id'], self.records[rng.choice(environments)]
        priority, exploration = self.effective_pools(direction['type_id'])
        info = probabilities(len(priority), len(exploration), self.bundle['pools']['sampling'])
        source = 'priority' if rng.random() < info['priority_probability'] else 'exploration'
        environment_id = rng.choice(priority if source == 'priority' else exploration)
        self.draw_count += 1
        selection = dict(info, source_pool=source, draw_index=self.draw_count,
                         environment_probability=info[source + '_environment_probability'])
        return direction['direction_id'], self.records[environment_id], selection

    def reserve(self, task_id, direction_id, folder, environment_id, *, selection=None,
                kind=None, kind_instruction=None):
        self.ledger.reserve(task_id, direction_id)
        direction = self.ledger.directions[direction_id]
        task_type = next(row for row in self.types if row['type_id'] == direction['type_id'])
        assignment = dict(schema_version=1, task_id=task_id, plan_ref=self.ref,
                          direction_id=direction_id, type_id=direction['type_id'],
                          environment_id=environment_id)
        if selection is not None:
            assignment['sampling'] = deepcopy(selection)
        if kind is not None:
            assignment['kind'] = kind
            assignment['kind_instruction'] = kind_instruction or ''
        try:
            write(folder, 'assignment.json', encoded(assignment))
        except BaseException:
            self.ledger.finish(task_id)
            raise
        if selection is not None:
            key = (direction_id, selection['source_pool'])
            self.sampling_by_task[task_id] = key
            self.sampling_counts[key] += 1
            self.sampled_environments.setdefault(key, set()).add(environment_id)
        result = dict(plan_sha256=self.ref['sha256'], direction_id=direction_id,
                      task_type=deepcopy(task_type), environment_id=environment_id,
                      author_brief=direction['author_brief'])
        # The author prompt and the exporter read the returned assignment, not
        # the archived file; carry the host-assigned kind into both.
        if kind is not None:
            result['kind'] = kind
            result['kind_instruction'] = kind_instruction or ''
        return result

    def check_type(self, review, bundle, task_path, expected_type):
        from taskpilot.generation.quality import binding
        expected = binding(bundle, task_path)
        if any(review.get('binding', {}).get(key) != value for key, value in expected.items()):
            raise ContractError('Planned type review is not bound to the current task revision')
        if self.policy['type_check_mode'] == 'assigned_fit':
            fit = review.get('assigned_type_fit')
            if fit not in ('match', 'mismatch', 'uncertain'):
                raise ContractError('Planned review lacks an assigned-direction fit assessment')
            return dict(match=None, mismatch='assignment_mismatch', uncertain='assignment_uncertain')[fit]
        actual = review.get('task_type_id')
        if actual is None:
            return 'assignment_uncertain'
        return None if actual == expected_type else 'assignment_mismatch'

    def finish(self, task_id, outcome, *, accepted=False, environment_id=None):
        error = outcome.get('error') or {}
        code = error.get('code', '')
        if (code.startswith('source_') or error.get('phase') == 'source_check') and environment_id:
            self.blocked.add(environment_id)
        self.ledger.finish(task_id, accepted=accepted)
        key = self.sampling_by_task.pop(task_id, None)
        if key is not None:
            self.sampling_outcomes[(*key, 'selected' if accepted else outcome.get('state', 'unknown'))] += 1
            if error:
                self.sampling_errors[(*key, error.get('phase', 'unknown'),
                                      error.get('kind', 'unknown'), code)] += 1
            for revision in outcome.get('revisions', []):
                fit = (revision.get('pre_review') or {}).get('assigned_type_fit')
                if fit in ('match', 'mismatch', 'uncertain'):
                    self.sampling_fits[(*key, fit)] += 1
            if accepted and environment_id:
                self.accepted_environments.setdefault(key, set()).add(environment_id)

    def summary(self):
        summary = self.ledger.summary()
        summary.update(plan_ref=self.ref, policy=deepcopy(self.policy), blocked_environment_ids=sorted(self.blocked),
                       sampling='planned_direction_then_environment')
        if self.pools is not None:
            from taskpilot.planning_pools import probabilities, repository_key
            summary['sampling'] = 'planned_direction_then_bounded_dual_pool'
            summary['pool_policy'] = deepcopy(self.bundle['pools']['sampling'])
            envs = {e['environment_id']: e for e in self.bundle['catalog']['environments']}
            for row in summary['directions']:
                priority, exploration = self.effective_pools(row['type_id'])
                row['pool_probabilities'] = probabilities(len(priority), len(exploration), self.bundle['pools']['sampling'])
                row['excluded_count'] = len(self.pools[row['type_id']]['excluded'])
                row['pool_metrics'] = {}
                for source in ('priority', 'exploration'):
                    key = (row['direction_id'], source)
                    seen = self.sampled_environments.get(key, set())
                    accepted = self.accepted_environments.get(key, set())
                    row['pool_metrics'][source] = dict(draws=self.sampling_counts[key],
                        unique_environments=len(seen), selected_unique_environments=len(accepted),
                        unique_repositories=len({repository_key(envs[e]) for e in seen} - {None}),
                        selected_unique_repositories=len({repository_key(envs[e]) for e in accepted} - {None}),
                        outcomes={k[2]: v for k, v in self.sampling_outcomes.items() if k[:2] == key},
                        revision_fit_counts={k[2]: v for k, v in self.sampling_fits.items() if k[:2] == key},
                        terminal_errors=[dict(phase=k[2], kind=k[3], code=k[4], count=v)
                            for k, v in sorted(self.sampling_errors.items()) if k[:2] == key])
        return summary
