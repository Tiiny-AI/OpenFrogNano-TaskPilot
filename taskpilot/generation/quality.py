"""Independent Hermes reviews and deterministic counterexample replay.

Reviews are bounded searches, not correctness certificates. Only an independent
execution receipt can make a gold/test finding eligible for a quality repair.
"""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re
import shlex

from taskpilot.async_io import run_blocking
from taskpilot.contracts import ContractError, load_task_package, validate_document
from taskpilot.contracts.bundle import _artifact, read_json_file
from taskpilot.generation.environments import encoded, write
from taskpilot.generation.exporter import decode
from taskpilot.generation import quality_review


SUBMISSION_INSTRUCTIONS = '''
NATIVE REVIEW SUBMISSION
Write review.json with verdict, requirements [{statement_id,explanation}],
findings [{kind,statement_id,explanation,expected,actual}],
and optional counterexample (boolean; required for non-clean; true requires counterexample.py). Use current C IDs
from statement-index.json; refinement checks may use its other indexed sources.
kind is gold_error, test_gap, contradiction or requirement_drift. Verdict is
clean, defect, or uncertain; uncertain remains incomplete, never clean.
Do not copy program-owned schema_version/binding/hashes. Only claim executable defects with the required witness; other
contradictions/drift cannot authorize a repair. Call submit_artifacts ALONE
with {} after all required artifacts are complete. Correct feedback within the
same episode and original budget; chat status/files alone are not submission.
'''


class InvalidReview(ContractError):
    """Reviewer protocol failure, not evidence that the task itself is invalid."""


def enabled(config):
    return config.get('quality', {}).get('enabled', False)


def max_resource_revisions(config):
    from taskpilot.config import refinement_round_limit
    settings = config.get('quality', {})
    repairs = (settings['max_repairs'] + (
        settings.get('max_post_review_repairs', 1) if settings.get('post_review_enabled', False) else 0)
        if enabled(config) else 0)
    return refinement_round_limit(config) + repairs


def first_success(bundle, task_path, seeds):
    """Choose once in frozen seed order, never completion order or patch quality."""
    from taskpilot.contracts.dataset import check_calibration_summary, load_calibration_context
    from taskpilot.lifecycle import attempt_counts, calibration_metric
    bundle = Path(bundle)
    package = load_task_package(bundle, task_path)
    summary = check_calibration_summary(bundle, f"calibration/{package.task['task_id']}/summary.json")
    metric = calibration_metric(load_calibration_context(bundle, summary['context_ref']).config['admission'])
    if summary['admission'] == 'incomplete':
        raise ContractError('Incomplete calibration cannot enter post review')
    attempts = {}
    for ref in summary['attempts']:
        attempt = read_json_file(_artifact(bundle, ref))[0]
        grade = read_json_file(_artifact(bundle, attempt['grade_ref']))[0] if attempt['grade_ref'] else None
        attempts[attempt['seed']] = (attempt, grade, ref)
    for seed in seeds:
        if seed not in attempts:
            raise ContractError('Complete calibration lacks a configured seed')
        attempt, grade, ref = attempts[seed]
        if all(attempt_counts(attempt, grade, metric=metric)[:2]):
            path = _artifact(bundle, attempt['patch_ref'])
            return dict(attempt=attempt, grade=grade, attempt_ref=ref,
                        patch_ref=dict(path=str(path), sha256=attempt['patch_ref']['sha256']))
    return None


def binding(bundle, task_path, selected=None):
    bundle = Path(bundle)
    package = load_task_package(bundle, task_path)
    return dict(task_id=package.task['task_id'], task_revision=package.task['revision'],
        task_sha256=read_json_file(bundle/task_path)[1],
        grading_sha256=read_json_file(bundle/package.task['grading_ref']['path'])[1],
        gold_patch_sha256=package.gold['patch']['sha256'],
        solver_patch_sha256=selected['patch_ref']['sha256'] if selected else None)


def snapshot(bundle, task_path, destination, original_statement, *, selected=None,
             parent_statement=None, stage='pre_review'):
    bundle, destination = Path(bundle), Path(destination)
    package = load_task_package(bundle, task_path)
    destination.mkdir(parents=True, exist_ok=False)
    paths = {task_path, package.task['environment_ref']['path'], package.environment['existing_tests']['path'],
             package.task['gold_patch_ref']['path'], package.gold['patch']['path'],
             package.task['grading_ref']['path'], package.grading['hidden_test_patch']['path'],
             package.task['provenance_ref']['path']}
    paths.update(ref['path'] for ref in package.provenance['records'])
    paths.add('generation/candidate.json')
    for name in ('validation/validation.json', 'validation/test-selection.json'):
        if (bundle/name).is_file():
            paths.add(name)
    for path in sorted(paths):
        # All reads are confined, regular-file reads; package references were SHA checked.
        from taskpilot.contracts.bundle import _file
        write(destination, 'parent/' + path, _file(bundle, path).read_bytes())
    write(destination, 'parent/task.json', encoded(package.task))
    write(destination, 'parent/problem_statement.md', package.task['problem_statement'].encode())
    write(destination, 'original-statement.md', original_statement.encode())
    if parent_statement is not None:
        write(destination, 'previous-statement.md', parent_statement.encode())
    write(destination, 'statement-index.json', encoded(quality_review.statement_index(
        package.task['problem_statement'], original_statement,
        parent_statement=parent_statement, stage=stage)))
    if selected:
        write(destination, 'solver.patch', _artifact(Path(selected['patch_ref']['path']).parent,
            dict(selected['patch_ref'], path=Path(selected['patch_ref']['path']).name)).read_bytes())
        write(destination, 'attempt.json', encoded(selected['attempt']))
        write(destination, 'grade.json', encoded(selected['grade']))
    identity = binding(bundle, task_path, selected)
    write(destination, 'binding.json', encoded(identity))
    manifest = {p.relative_to(destination).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in destination.rglob('*') if p.is_file()}
    ref = write(destination, 'input-manifest.json', encoded(dict(snapshot_version=1, files=manifest)))
    return dict(identity, input_manifest_sha256=ref['sha256']), ref


def render(prompt, package, identity, stage, *, parent_statement=None,
           counterexample_directory=None):
    if set(re.findall(r'{{([A-Z_]+)}}', prompt['user_template'])) != {'QUALITY_CONTEXT_JSON'}:
        raise ContractError('Unsupported quality prompt placeholders')
    # Bootstrap/environment manifests remain machine inputs, not prompt prose.
    context = dict(stage=stage,
        environment=dict(repo=package.environment['repository'],
                         base_commit=package.environment['base_commit'], cwd=package.environment['cwd']),
        task_path='/taskpilot-input/parent/task.json',
        statement_path='/taskpilot-input/parent/problem_statement.md',
        statement_index_path='/taskpilot-input/statement-index.json',
        gold_patch_path='/taskpilot-input/parent/' + package.gold['patch']['path'],
        hidden_patch_path='/taskpilot-input/parent/' + package.grading['hidden_test_patch']['path'],
        grading_path='/taskpilot-input/parent/' + package.task['grading_ref']['path'],
        output_directory='/taskpilot-output')
    if stage != 'repair':
        context['counterexample_test_file'] = quality_review.counterexample_file(identity, directory=counterexample_directory)
    if stage == 'refinement_check':
        context.update(
            revision_changes_path='/taskpilot-input/parent/refinement/changes.json',
            parent_gold_patch_path='/taskpilot-input/parent/refinement/parent-gold.patch',
            parent_hidden_patch_path='/taskpilot-input/parent/refinement/parent-hidden-tests.patch',
            parent_candidate_path='/taskpilot-input/parent/refinement/parent-candidate.json',
            calibration_feedback_path='/taskpilot-input/parent/refinement/feedback.json',
            original_statement_path='/taskpilot-input/original-statement.md')
    if stage == 'refinement_check' and parent_statement is not None:
        context['previous_statement_path'] = '/taskpilot-input/previous-statement.md'
    if identity['solver_patch_sha256']:
        context['solver_patch_path'] = '/taskpilot-input/solver.patch'
    return dict(prompt_version=prompt['prompt_version'], system=prompt['system'],
        user=prompt['user_template'].replace('{{QUALITY_CONTEXT_JSON}}', json.dumps(context, ensure_ascii=False, indent=2)))


def payload(config, package, rendered, inputs, manifest_ref, stage, *, artifact_submission):
    from taskpilot.adapters.teacher_hermes import payload as teacher_payload, export_request
    from taskpilot.generation import quality_exporter
    identity = f"{package.task['task_id']}-r{package.task['revision']}-{stage}"
    parameters = dict(cwd=package.environment['cwd'], base_commit=package.environment['base_commit'],
        artifact_directory='/taskpilot-output', input_directory='/taskpilot-input',
        input_manifest_sha256=manifest_ref['sha256'], require_readonly_mount=True,
        artifact_submission=artifact_submission)
    body = teacher_payload(config, package.environment, rendered, identity, artifact_submission=artifact_submission,
                           patch_export=export_request(parameters, source_path=quality_exporter.__file__))
    body['tasks'][0]['docker_volumes'] = [str(Path(inputs).resolve(strict=True)) + ':/taskpilot-input:ro']
    return body, identity


def parse_report(files, identity, statement, original_statement, *, parent_statement=None,
                 stage='pre_review',
                 counterexample_directory=None):
    report = decode(files['review.json'])
    report = quality_review.normalize(report, identity, quality_review.statement_index(
        statement, original_statement, parent_statement=parent_statement, stage=stage),
        counterexample_directory=counterexample_directory)
    pending = report['counterexample'] is not None
    if not pending:
        validate_document('quality-report', report)
    if report['binding'] != identity:
        raise ContractError('Review task/patch/grading/snapshot binding mismatch')
    # Markdown wraps statements at line boundaries. A reviewer that copies the
    # same words is still literal; compare whitespace-normalized text so line
    # wrapping/indentation cannot turn a faithful quote into a contract error.
    # Do not normalize case or punctuation: paraphrases must still fail.
    def anchor(text):
        return re.sub(r'\s+', ' ', text).strip()
    statements = [anchor(statement)]
    if stage == 'refinement_check':
        statements.append(anchor(original_statement))
        if parent_statement is not None:
            statements.append(anchor(parent_statement))
    for requirement in report['requirements']:
        quote = anchor(requirement['quote'])
        if not quote or not any(quote in text for text in statements):
            raise ContractError('Review requirement is not anchored in the task statement')
    for finding in report['findings']:
        quote = anchor(finding['requirement_quote'])
        if not quote or not any(quote in text for text in statements):
            raise ContractError('Finding introduces a requirement outside the statement')
    counter = report['counterexample']
    if counter is not None and 'counterexample.py' not in files:
        raise ContractError('Counterexample declaration/artifact mismatch')
    # A clean/contradiction report may leave an exploratory counterexample.py
    # behind. It is inside the exporter's allowed artifact set and is never
    # executed unless the report declares it, so ignore it rather than rejecting
    # a valid review on an unused file.
    if counter:
        path = counter['test_file']
        if (any(part in {'', '.', '..', '.git'} for part in path.split('/'))
                or any(t.split('::')[0] != path or '::' not in t for t in counter['test_ids'])):
            raise ContractError('Invalid counterexample file/test inventory')
        # Only text Python is a counterexample program; implementation patches remain byte artifacts.
        try:
            text = files['counterexample.py'].decode('utf-8')
            if not text.strip() or '\x00' in text:
                raise ContractError('Counterexample must be nonempty Python text')
            compile(text, path, 'exec')
        except (SyntaxError, UnicodeError) as exc:
            raise ContractError('Invalid counterexample Python source') from exc
    return report, files


def counterexample_patch(counter, source):
    """A program-built, addition-only patch, never a reviewer-supplied Git patch."""
    name = counter['test_file']
    lines = source.split(b'\n')
    if source.endswith(b'\n'):
        lines.pop()
    def quoted(path):
        # Git uses C-style byte quoting (octal UTF-8), not JSON Unicode escapes.
        escaped = ''.join('\\%03o' % byte if byte < 32 or byte >= 127 else
                          '\\' + chr(byte) if byte in (34, 92) else chr(byte)
                          for byte in path.encode('utf-8'))
        return '"' + escaped + '"'
    old, new = quoted('a/' + name), quoted('b/' + name)
    fragments = [(f'diff --git {old} {new}\nnew file mode 100644\n'
                  f'--- /dev/null\n+++ {new}\n@@ -0,0 +1,{len(lines)} @@\n').encode()]
    for index, line in enumerate(lines):
        fragments.extend((b'+', line, b'\n'))
        if index == len(lines) - 1 and not source.endswith(b'\n'):
            fragments.append(b'\\ No newline at end of file\n')
    return b''.join(fragments)


def audit_bundle(bundle, task_path, destination, counter, source, selected=None, *, regression=False):
    """New audit resources inside the already authorized revision bundle.

    The original grading manifest is never overwritten. Replay discovers and
    executes the complete proposed file plus original P2P, not the old hidden
    suite; historical calibration is untouched.
    """
    from taskpilot.contracts.shapes import QUALITY_TEST_FILE
    if re.fullmatch(QUALITY_TEST_FILE['pattern'], counter['test_file']) is None:
        raise ContractError('Counterexample path is incompatible with the grader')
    bundle, destination = Path(bundle).absolute(), Path(destination).absolute()
    package = load_task_package(bundle, task_path)
    if any(path.is_symlink() for path in [bundle, destination, *destination.parents]):
        raise ContractError('Symlink in audit destination')
    try:
        prefix = destination.relative_to(bundle).as_posix()
    except ValueError as exc:
        raise ContractError('Quality audit must remain inside its revision bundle') from exc
    if prefix == '.' or '..' in Path(prefix).parts:
        raise ContractError('Invalid audit destination')
    destination.mkdir(parents=True, exist_ok=False)
    inventory = read_json_file(_artifact(bundle, package.environment['existing_tests']))[0]
    original_files = set(package.grading.get('hidden_test_files', [])) | {t.split('::')[0] for t in inventory['tests']}
    if counter['test_file'] in original_files and not regression:
        raise ContractError('Counterexample must not overwrite an authoritative test')
    # Grader references are relative to the authorized *outer* revision bundle,
    # not the directory containing a nested manifest. Reuse immutable resources
    # there and prefix every new audit resource accordingly.
    task = deepcopy(package.task)
    grading = deepcopy(package.grading)
    # Use the grader's existing whole-file discovery mode: reported witness IDs
    # need not enumerate every collected test (e.g. parametrized/control cases).
    grading.pop('authored_tests', None)
    grading.update(resource_id=grading['resource_id'] + '.quality',
        hidden_test_patch=write(bundle, prefix + '/quality/counterexample.patch', counterexample_patch(counter, source)),
        f2p_tests=[], p2p_tests=inventory['tests'], hidden_test_files=[counter['test_file']])
    grading['commands'] = {kind: 'python -m pytest -rA --tb=short ' + ' '.join(shlex.quote(t) for t in tests)
        + ' --junitxml=/tmp/' + kind + '.xml'
        for kind, tests in [('f2p', [counter['test_file']]), ('p2p', inventory['tests'])]}
    # Distinct audits in one task revision must not reuse an immutable grader
    # identity. Hash the complete recipe (including artifact paths and hashes)
    # before adding the digest to its ID; all executions of this audit share it.
    grading['resource_id'] += '.' + hashlib.sha256(encoded(grading)).hexdigest()
    ref = write(bundle, prefix + '/quality/grading.json', encoded(grading))
    task['grading_ref'] = dict(resource_id=grading['resource_id'], revision=grading['revision'], path=ref['path'])
    audit_path = prefix + '/' + task_path
    write(bundle, audit_path, encoded(task))
    if selected:
        patch = _artifact(Path(selected['patch_ref']['path']).parent,
                          dict(selected['patch_ref'], path=Path(selected['patch_ref']['path']).name))
        write(destination, 'quality/solver.patch', patch.read_bytes())
    load_task_package(bundle, audit_path)
    return audit_path


def replay(bundle, task_path, report, source, destination, endpoint, execution, *, selected=None, client=None, regression=False):
    from swe_grader.client import GraderClient
    from taskpilot.adapters.http_grader import HTTPGrader
    root = Path(destination)
    audit_path = audit_bundle(bundle, task_path, root, report['counterexample'], source, selected, regression=regression)
    grader = HTTPGrader(bundle, audit_path, client or GraderClient(endpoint, wait_timeout_s=execution['timeout_s'] * 2 + 300),
                        root/'http', execution)
    modes = [('baseline', None), ('gold', grader.gold_artifact())]
    if selected:
        modes.append(('solver', dict(path=str(root/'quality/solver.patch'), sha256=selected['patch_ref']['sha256'])))
    jobs, observations, regressions = {}, {}, {}
    counter_tests = None
    for mode, patch in modes:
        job = grader.execute(f"{grader.package.task['task_id']}-r{grader.package.task['revision']}-quality-{mode}", patch)
        jobs[mode] = job
        write(root, 'receipts/' + mode + '.json', encoded(job))
        result = job.get('report') or {}
        if job['state'] == 'error' or result.get('outcome') != 'tests_complete':
            return dict(status='incomplete', decision='incomplete', jobs=jobs)
        tests = {t['test_id']: t['outcome'] for t in result['tests']}
        counter = report['counterexample']['test_ids']
        fixed = grader.package.grading['p2p_tests']
        collected = sorted(set(tests) - set(fixed))
        if counter_tests is None:
            counter_tests = collected
        if (len(tests) != len(result['tests']) or not set(fixed) <= set(tests)
                or not collected or any('::' not in t or t.split('::')[0] != report['counterexample']['test_file'] for t in collected)
                or not set(counter) <= set(collected) or collected != counter_tests
                or any(value not in {'pass', 'fail'} for value in tests.values())
                or any(tests.get(t) != 'pass' for t in fixed) and mode == 'baseline'):
            return dict(status='incomplete', decision='incomplete', jobs=jobs)
        observations[mode] = [tests[t] for t in counter_tests]
        regressions[mode] = [t for t in fixed if tests[t] == 'fail']
    # A gold-induced ordinary P2P assertion failure is an executable author
    # defect, not an infrastructure failure; the base must still pass all P2P.
    gold_failed = 'fail' in observations['gold'] or bool(regressions['gold'])
    solver_failed = selected is not None and ('fail' in observations['solver'] or bool(regressions['solver']))
    supported_gap = not gold_failed and 'fail' in observations['baseline']
    # An unsupported defect is not silently promoted to a clean review.
    supported_defect = gold_failed or (solver_failed if selected else supported_gap)
    decision = 'repairable' if supported_defect else 'rejected'
    return dict(status='complete', decision=decision, gold_failed=gold_failed, solver_failed=solver_failed,
                supported_test_gap=supported_gap, counterexample_tests=counter_tests,
                observations=observations, p2p_regressions=regressions, jobs=jobs)


class QualityGate:
    def __init__(self, config, author, teacher, transport, measure):
        self.config, self.author = config, author
        self.teacher, self.transport, self.measure = teacher, transport, measure
        from taskpilot.config import quality_reviewer, refinement_enabled
        self.reviewer = deepcopy(author)
        self.reviewer['generation'].update(quality_reviewer(config))
        self.prompts = {}
        for key, ref in config['quality']['prompts'].items():
            if key == 'post_review' and not config['quality'].get('post_review_enabled', False):
                continue
            if key == 'refinement_check' and not (refinement_enabled(config)
                    and config['quality'].get('refinement_check_enabled', False)):
                continue
            prompt, digest = read_json_file(Path(ref['path']))
            if digest != ref['sha256']:
                raise ContractError('Quality prompt differs from frozen configuration: ' + key)
            self.prompts[key] = prompt

    async def review(self, folder, task_path, stage, original_statement, *, selected=None, parent_statement=None):
        from taskpilot.config import refinement_enabled
        if stage == 'refinement_check' and not (refinement_enabled(self.config)
                and self.config['quality'].get('refinement_check_enabled', False)):
            raise ContractError('refinement-check is disabled')
        if stage == 'post_review' and not self.config['quality'].get('post_review_enabled', False):
            raise ContractError('post-review is disabled by quality.post_review_enabled')
        from taskpilot.generation.final import exported_result
        folder = Path(folder)
        package = load_task_package(folder/'bundle', task_path)
        root = folder/'quality'/stage
        identity, ref = await run_blocking(snapshot, folder/'bundle', task_path, root/'input', original_statement,
            selected=selected, parent_statement=parent_statement, stage=stage)
        counterexample_directory = None
        # Finalized P2P may include newly authored controls; only the fixed
        # original inventory identifies the repository's collection layout.
        public_tests = read_json_file(_artifact(folder/'bundle', package.environment['existing_tests']))[0]['tests']
        counterexample_directory = str(Path(public_tests[0].split('::')[0]).parent) if public_tests else '.'
        prompt = render(self.prompts[stage], package, identity, stage,
            parent_statement=parent_statement,
            counterexample_directory=counterexample_directory)
        from taskpilot.generation.data_pipeline import submission_spec
        role = stage if stage in {'post_review', 'refinement_check'} else 'quality'
        spec = submission_spec(role, dict(binding=identity,
            statement_index=read_json_file(root/'input/statement-index.json')[0]), input_manifest_sha256=ref['sha256'])
        if stage == 'refinement_check':
            spec['context']['current_statement_ids'] = [row['statement_id']
                for source in spec['context']['statement_index']['statements'] for row in source['paragraphs']]
        prompt = dict(prompt, system=prompt['system'] + SUBMISSION_INSTRUCTIONS)
        body, episode = payload(self.reviewer, package, prompt, root/'input', ref, stage,
            artifact_submission=spec)
        write(root, 'request.json', encoded(body))
        response = await self.teacher.run(stage, package.task['task_id'], package.task['revision'],
            lambda: self.measure(stage, package.task['task_id'], package.task['revision'],
                                 lambda: self.transport(self.reviewer, body, episode)))
        write(root, 'trace.json', encoded(response))
        try:
            results = response.get('results', [])
            if len(results) != 1 or results[0].get('task_id') != episode:
                raise ContractError('Hermes response task identity mismatch')
            from taskpilot.generation.data_pipeline import archive_submission, exported_files
            archive_submission(root, results[0].get('metadata') or {}, spec)
            result = exported_result(response, episode, submission=spec)
            files = exported_files(result.get('metadata') or {}, stage, submission=spec)
            # Never use candidate-controlled file names as archive paths.
            for name, raw in files.items():
                write(root, 'export/' + name, raw)
            if decode(files['review.json'])['verdict'] == 'uncertain':
                record = dict(stage=stage, binding=identity, verdict='uncertain', decision='incomplete',
                    report=None, replay=None, canonical_report_status='uncertain')
                write(root, 'result.json', encoded(record))
                return record, files
            report, files = parse_report(files, identity, package.task['problem_statement'], original_statement,
                                         parent_statement=parent_statement, stage=stage,
                                         counterexample_directory=counterexample_directory)
        except (ContractError, ValueError, TypeError, KeyError, AttributeError) as exc:
            error = dict(kind='invalid_review', phase=stage, message=f'{type(exc).__name__}: {exc}')
            write(root, 'result.json', encoded(dict(stage=stage, binding=identity, verdict=None,
                decision='incomplete', report=None, replay=None, error=error)))
            raise InvalidReview(error['message']) from exc
        verdict = report['verdict']
        decision = 'clean' if verdict == 'clean' else 'rejected'
        receipt = None
        pending = report['counterexample'] is not None and not report['counterexample']['test_ids']
        canonical_status = 'complete'
        if verdict == 'defect' and report['counterexample'] and stage != 'refinement_check':
            receipt = await self.replay(folder, task_path, report, files['counterexample.py'], stage, selected=selected)
            # Contradictions and drift are never repaired by changing the oracle.
            if all(f['kind'] in {'gold_error', 'test_gap'} for f in report['findings']):
                decision = receipt['decision']
            if receipt['status'] == 'incomplete':
                decision = 'incomplete'
            if pending and receipt['status'] == 'complete':
                report['counterexample']['test_ids'] = receipt['counterexample_tests']
                pending = False
        if pending:
            # A provisional empty inventory is not a canonical v1 report and
            # cannot reach repair. Refinement checks intentionally do not replay.
            report = None
            canonical_status = 'not_replayed' if stage == 'refinement_check' else 'incomplete'
        else:
            validate_document('quality-report', report)
            write(root, 'canonical-review.json', encoded(report))
            files = dict(files, **{'review.json': encoded(report)})
        record = dict(stage=stage, binding=identity, verdict=verdict, decision=decision,
                      report=report, replay=receipt, canonical_report_status=canonical_status)
        write(root, 'result.json', encoded(record))
        return record, files

    async def replay(self, folder, task_path, report, source, name, *, selected=None, regression=False):
        execution = dict(timeout_s=self.config['validation']['timeout_seconds'],
            cpus=self.author['author_environment']['cpus'], memory_mb=self.author['author_environment']['memory_mib'])
        result = await run_blocking(replay, Path(folder)/'bundle', task_path, report, source,
            Path(folder)/'bundle/quality-audits'/name, self.config['execution']['grading_endpoint'], execution, selected=selected, regression=regression)
        result['binding'] = binding(Path(folder)/'bundle', task_path, selected)
        result['counterexample_sha256'] = hashlib.sha256(source).hexdigest()
        write(Path(folder)/'quality', name + '-replay.json', encoded(result))
        return result
