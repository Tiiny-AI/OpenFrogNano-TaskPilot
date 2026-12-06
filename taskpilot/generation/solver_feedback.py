"""Run-local empirical examples for initial authors; never an admission gate.

Reservoir sampling follows eligible completion order. Display rotation has an
independent clock, so a fast producer cannot flush an author's examples. All
mutations are serialized; snapshots are immutable and the current pointer is
replaced atomically. No pipeline resume or cross-run feedback import is provided.
"""

from collections import Counter
from copy import deepcopy
import hashlib
import json
import logging
import os
from pathlib import Path
import random
import threading
import time

from taskpilot.contracts import ContractError, load_task_package
from taskpilot.contracts.bundle import _artifact, read_json_file
from taskpilot.contracts.dataset import check_calibration_summary, load_calibration_context
from taskpilot.generation.environments import encoded, write
from taskpilot.lifecycle import (admission_success_counts, admission_target, attempt_counts, calibration_metric,
                                 required_final_successes)


BANDS = ('target', 'too_easy', 'too_hard')
DEFAULTS = dict(pool_per_band=50, display_per_band=3, refresh_seconds=300,
                max_replacements_per_band=1, token_budget=6000, seed=42)
AUTHOR_INSTRUCTION = """
Read /taskpilot-input/solver_feedback.json for examples calibrated against
the current solver. Use them to inform task selection toward the target
difficulty range, considering differences from the current repository.
These are reference examples, not templates to copy.
""".strip()
LOG = logging.getLogger(__name__)


def digest(value):
    # The CLI's in-memory dictionaries and a reloaded frozen run config may
    # have different insertion order. Identity must bind values, not key order.
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'),
                     allow_nan=False).encode('utf-8')
    return hashlib.sha256(raw).hexdigest()


def profile(config):
    """Fixed checkpoint/source identities, not a scan of model weight files."""
    admission = config['admission']
    return dict(checkpoint=config['inputs']['checkpoint'], source_ref=config.get('source_ref'),
        calibration=deepcopy(config['calibration']), runtime=deepcopy(config.get('runtime', {})),
        solver_endpoint=config['execution'].get('solver_endpoint'),
        hermes_endpoint=config['execution'].get('hermes_endpoint'),
        grading_endpoint=config['execution'].get('grading_endpoint'),
        solver_resources=deepcopy(config['execution'].get('resources', {})),
        validation=deepcopy(config['validation']),
        admission={key: deepcopy(admission[key]) for key in
            ('iteration', 'success_counts', 'min_final_successes', 'require_final_majority', 'success_metric')
            if key in admission},
        # Fixed, small protocol files only; never scan a checkout or checkpoint.
        protocol_sha256={name: hashlib.sha256((Path(__file__).parents[1]/name).read_bytes()).hexdigest()
            for name in ('lifecycle.py', 'adapters/molt_runtime.py', 'adapters/hermes_server.py',
                         'contracts/dataset.py')})


def difficulty_band(summary, config):
    """Keep holes in explicit success-count policies and final-minimum failures out."""
    if summary['valid_attempts'] != summary['N'] or summary['admission'] == 'incomplete':
        return None
    admission = config['admission']
    accepted = admission_success_counts(config['calibration']['N'],
        admission_target(admission['iteration'], admission.get('success_counts')))
    k = summary['successes']
    if k > max(accepted):
        return 'too_easy'
    if k < min(accepted):
        return 'too_hard'
    minimum = required_final_successes(k, admission.get('min_final_successes', 0),
                                       admission.get('require_final_majority', False))
    if k in accepted and summary['final_successes'] >= minimum:
        return 'target'
    return None


def quality_passed(record):
    pre = (record.get('pre_review') or {}).get('decision')
    post = (record.get('post_review') or {}).get('decision')
    return record.get('validation') is True and pre == 'clean' and post in {
        'clean', 'disabled', 'not_applicable'}


def teacher_counter(path):
    """Lazy CPU-only tokenizer; no network, model weights, or remote Python code."""
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    return lambda text: len(tokenizer.encode(text, add_special_tokens=False))


def create(config, root):
    if not config.get('solver_feedback', {}).get('enabled', False):
        return None
    try:
        return FeedbackPool(root, config)
    except Exception as exc:
        # Feedback must never change a task's quality/score or stop production.
        LOG.warning('solver_feedback disabled: initialization failed: %s', exc)
        try:
            write(Path(root).parent, 'solver-feedback-disabled.json',
                  encoded(dict(operation='initialize', error=str(exc))))
        except Exception:
            LOG.exception('Cannot archive solver_feedback initialization failure')
        return None


class FeedbackPool:
    def __init__(self, root, config, *, count_tokens=None, clock=time.monotonic):
        self.root = Path(root)
        self.config = deepcopy(config)
        self.settings = DEFAULTS | config.get('solver_feedback', {})
        self.budget_unit = 'token' if self.settings.get('tokenizer_path') else 'byte'
        self.profile = profile(config)
        self.profile_id = digest(self.profile)
        self.clock, self.count_tokens = clock, count_tokens
        self.lock = threading.RLock()
        self.rng = random.Random(self.settings['seed'])
        self.reservoir = {band: [] for band in BANDS}
        self.counts = dict.fromkeys(BANDS, 0)
        self.display = {band: [] for band in BANDS}
        self.last_rotation = dict.fromkeys(BANDS, None)
        self.seen, self.shown = set(), set()
        self.sequence, self.version = 0, 0
        self.current = None
        self.disabled = False
        self.root.mkdir(parents=True, exist_ok=False)
        write(self.root, 'profile.json', encoded(dict(profile_id=self.profile_id, profile=self.profile,
            settings=self.settings)))
        self._persist()

    def _audit(self, event, **values):
        try:
            with (self.root/'events.jsonl').open('ab') as stream:
                stream.write((json.dumps(dict(event=event, unix=time.time(), **values),
                    ensure_ascii=False, allow_nan=False) + '\n').encode())
        except Exception:
            LOG.exception('Cannot write solver_feedback audit: %s', event)

    def _failure(self, operation, exc):
        # Fail closed for this feedback module, open for the task pipeline.
        self.disabled = True
        self._audit('disabled', operation=operation, error=str(exc))
        LOG.warning('solver_feedback disabled after %s: %s', operation, exc)

    def _atomic(self, name, value):
        path = self.root/name
        temporary = path.with_suffix(path.suffix + '.tmp')
        raw = encoded(value)
        with temporary.open('wb') as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        if path.read_bytes() != raw:
            raise ContractError('Feedback atomic write readback mismatch')

    def _persist(self):
        self._atomic('state.json', dict(profile_id=self.profile_id, sequence=self.sequence,
            counts=self.counts, reservoir=self.reservoir, display=self.display,
            seen=sorted(self.seen), shown=sorted(self.shown), version=self.version,
            rng_state=self.rng.getstate()))

    def record(self, bundle, task_path, summary, quality_record, *, initial_calibration,
               statement_sha256):
        """Called once after existing quality decisions; reads native signed artifacts."""
        with self.lock:
            if self.disabled:
                return dict(status='disabled')
            tid = summary.get('task_id')
            if not initial_calibration or not quality_passed(quality_record):
                return dict(status='excluded', reason='not_first_calibration_or_quality')
            if tid in self.seen:
                return dict(status='excluded', reason='duplicate_task')
            try:
                bundle = Path(bundle)
                package = load_task_package(bundle, task_path)
                tid = package.task['task_id']
                rel = f'calibration/{tid}/summary.json'
                checked = check_calibration_summary(bundle, rel)
                if checked != summary:
                    raise ContractError('Feedback summary differs from native calibration')
                context = load_calibration_context(bundle, checked['context_ref'])
                if digest(profile(context.config)) != self.profile_id:
                    raise ContractError('Feedback solver profile mismatch')
                if context.config.get('run_id') != self.config.get('run_id'):
                    raise ContractError('Feedback must belong to the current run')
                statement = package.task['problem_statement']
                actual_sha = hashlib.sha256(statement.encode('utf-8')).hexdigest()
                if actual_sha != statement_sha256:
                    raise ContractError('Feedback statement differs from final rewritten issue')
                ends, finals = Counter(), 0
                for ref in checked['attempts']:
                    attempt = read_json_file(_artifact(bundle, ref))[0]
                    grade = (read_json_file(_artifact(bundle, attempt['grade_ref']))[0]
                             if attempt['grade_ref'] else None)
                    valid, _, final, _ = attempt_counts(attempt, grade)
                    known_invalid = (attempt.get('error') or {}).get('kind') in {'invalid_task', 'quality_rejection'}
                    if not valid or attempt['end_reason'] == 'infra_error' or known_invalid:
                        self._audit('excluded', task_id=tid, reason='invalid_attempt')
                        return dict(status='excluded', reason='invalid_attempt')
                    ends[attempt['end_reason']] += 1
                    finals += int(final)
                counts = checked | dict(final_successes=finals)
                band = difficulty_band(counts, self.config)
                if band is None:
                    self._audit('excluded', task_id=tid, reason='incomplete_or_outside_bands')
                    return dict(status='excluded', reason='incomplete_or_outside_bands')
                case_id = f'{tid}-r{package.task["revision"]}'
                card = dict(case_id=case_id, band=band, problem_statement=statement,
                    successes=checked['successes'], N=checked['N'], final_successes=finals,
                    end_reasons=dict(sorted(ends.items())))
                if 'success_metric' in checked:
                    card.update(success_metric=calibration_metric(self.config['admission']),
                        graded_successes=checked['graded_successes'],
                        truncated_successes=checked['truncated_successes'])
                private = dict(task_id=tid, repository=package.environment['repository'],
                    profile_id=self.profile_id, statement_sha256=actual_sha,
                    bundle_root=str(bundle.resolve()), task_path=task_path,
                    task_sha256=checked['task_sha256'], calibration_ref=dict(path=rel,
                        sha256=hashlib.sha256((bundle/rel).read_bytes()).hexdigest()),
                    quality=deepcopy(quality_record), recorded_unix=time.time())
                return self._accept(card, private)
            except Exception as exc:
                self._failure('record', exc)
                return dict(status='disabled', reason=str(exc))

    def _accept(self, card, private):
        """Internal reservoir update, after native artifact and profile checks."""
        tid, band = private['task_id'], card['band']
        if tid in self.seen:
            return dict(status='excluded', reason='duplicate_task')
        self.seen.add(tid)
        self.sequence += 1
        self.counts[band] += 1
        ref = write(self.root, f'cases/{card["case_id"]}.json', encoded(dict(public=card, private=private)))
        row = dict(case_id=card['case_id'], repository=private['repository'], ref=ref,
                   sequence=self.sequence)
        pool = self.reservoir[band]
        size = self.settings['pool_per_band']
        slot = len(pool) if len(pool) < size else self.rng.randrange(self.counts[band])
        if slot < size:
            if slot == len(pool):
                pool.append(row)
            else:
                pool[slot] = row
        self._persist()
        result = dict(status='eligible', case_id=card['case_id'], band=band,
                      reservoir_retained=slot < size)
        self._audit('record', **result)
        return result

    def _card(self, row):
        value = read_json_file(_artifact(self.root, row['ref']))[0]
        card, private = value['public'], value['private']
        if (private['profile_id'] != self.profile_id or card['case_id'] != row['case_id']
                or hashlib.sha256(card['problem_statement'].encode()).hexdigest() != private['statement_sha256']):
            raise ContractError('Feedback card identity mismatch')
        return card

    def _document(self, display):
        admission = self.config['admission']
        require_final_majority = admission.get('require_final_majority', False)
        note = ('Stratified examples, not population proportions. Counts are as of this snapshot. '
                'Budget-ended passes are reported separately from normal final successes. ')
        if require_final_majority:
            note += 'Target examples require a strict majority of patch passes to finish normally.'
        elif calibration_metric(admission) == 'non_truncated':
            note += 'Under non_truncated, successes count only passing normal finals; budget exits score zero.'
        return dict(schema_version=1, snapshot_version=self.version + 1, profile_id=self.profile_id,
            solver=dict(checkpoint_name=Path(self.config['inputs']['checkpoint']).name,
                budget=self.config['calibration']['budget'], sampling=self.config['calibration']['sampling'],
                N=self.config['calibration']['N'],
                accepted_success_counts=admission_success_counts(self.config['calibration']['N'],
                    admission_target(admission['iteration'], admission.get('success_counts'))),
                min_final_successes=admission.get('min_final_successes', 0),
                **({'success_metric': calibration_metric(admission)}
                   if 'success_metric' in admission or require_final_majority else {}),
                **({'require_final_majority': True} if require_final_majority else {})),
            cumulative_eligible_counts=dict(self.counts),
            note=note,
            cases=[self._card(row) for band in BANDS for row in display[band]])

    def _size(self, document):
        # Measure the same UTF-8 JSON bytes that are mounted in the author's container.
        raw = encoded(document)
        if self.budget_unit == 'byte':
            return len(raw)
        if self.count_tokens is None:
            self.count_tokens = teacher_counter(self.settings['tokenizer_path'])
        result = self.count_tokens(raw.decode('utf-8'))
        if type(result) is not int or result < 0:
            raise ContractError('Invalid teacher token count')
        return result

    def _fits(self, display):
        return self._size(self._document(display)) <= self.settings['token_budget']

    def _candidates(self, band, display):
        repos = Counter(row['repository'] for rows in display.values() for row in rows)
        return sorted((row for row in self.reservoir[band] if row['case_id'] not in self.shown
            and all(row['case_id'] != other['case_id'] for rows in display.values() for other in rows)),
            key=lambda row: (repos[row['repository']], row['sequence']))

    def snapshot(self, *, task_id=None):
        with self.lock:
            if self.disabled:
                self._audit('baseline', task_id=task_id, reason='feedback_disabled')
                return None
            try:
                self._refresh()
                if self.current is None:
                    self._audit('baseline', task_id=task_id, reason='no_displayable_examples')
                    return None
                document = read_json_file(_artifact(self.root, self.current))[0]
                if document['profile_id'] != self.profile_id or self._size(document) > self.settings['token_budget']:
                    raise ContractError('Feedback snapshot profile or size mismatch')
                self._audit('snapshot_used', task_id=task_id, version=document['snapshot_version'],
                    case_ids=[card['case_id'] for card in document['cases']], ref=self.current)
                return deepcopy(document)
            except Exception as exc:
                self._failure('snapshot', exc)
                return None

    def _refresh(self):
        now = self.clock()
        display = deepcopy(self.display)
        # Fill empty slots immediately, one per band at a time before seconds/thirds.
        for slot in range(self.settings['display_per_band']):
            for band in BANDS:
                if len(display[band]) > slot:
                    continue
                for row in self._candidates(band, display):
                    trial = deepcopy(display)
                    trial[band].append(row | dict(displayed_version=self.version + 1))
                    if self._fits(trial):
                        display = trial
                        break
                    self._audit(f'{self.budget_unit}_budget_exclusion', case_id=row['case_id'], operation='fill')
        for band in BANDS:
            last = self.last_rotation[band]
            # Cold fills never reset a band's established replacement cooldown.
            if last is None:
                if display[band]:
                    self.last_rotation[band] = now
                continue
            if now - last < self.settings['refresh_seconds']:
                continue
            replacements = 0
            # Only previously displayed rows may be replaced, never this tick's fills.
            oldest = sorted(self.display[band], key=lambda row: row['displayed_version'])
            for old in oldest:
                if replacements >= self.settings['max_replacements_per_band']:
                    break
                for row in self._candidates(band, display):
                    trial = deepcopy(display)
                    index = next(i for i, item in enumerate(trial[band]) if item['case_id'] == old['case_id'])
                    trial[band][index] = row | dict(displayed_version=self.version + 1)
                    if self._fits(trial):
                        display = trial
                        replacements += 1
                        break
                    self._audit(f'{self.budget_unit}_budget_exclusion', case_id=row['case_id'], operation='replace')
            # No catch-up burst after a long idle period.
            self.last_rotation[band] = now
        if display == self.display:
            return
        document = self._document(display)
        size = self._size(document)
        if size > self.settings['token_budget']:
            raise ContractError('Feedback snapshot exceeds configured size limit')
        ref = write(self.root, f'snapshots/v{self.version + 1:06d}.json', encoded(document))
        self._atomic('current.json', ref)
        self.version += 1
        self.current, self.display = ref, display
        self.shown.update(row['case_id'] for rows in display.values() for row in rows)
        self._persist()
        self._audit('published', version=self.version, **{self.budget_unit + 's': size},
                    case_ids=[case['case_id'] for case in document['cases']], ref=ref)
