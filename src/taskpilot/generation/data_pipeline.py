"""Issue-first composition: freeze public input before independent writers.

Semantic assessments are bounded model judgments. File identity, isolation,
submission, execution and admission remain host-controlled.
"""

import asyncio
from copy import deepcopy
import hashlib
import json
from pathlib import Path

from taskpilot.adapters.teacher_hermes import author_parameters, export_request, payload
from taskpilot.async_io import run_blocking
from taskpilot.contracts import ContractError, load_task_package
from taskpilot.contracts.bundle import _artifact, read_json_file
from taskpilot.generation import exporter, issue_rewrite
from taskpilot.generation.bundle import decode_export
from taskpilot.generation.environments import encoded, write


class StageFailure(Exception):
    def __init__(self, phase, message, *, kind='invalid_review', state='incomplete', record=None):
        super().__init__(message)
        self.phase, self.kind, self.state, self.record = phase, kind, state, record


def enabled(config):
    return config.get('data_pipeline', {}).get('mode') == 'issue_first'


def submission_spec(role, context, *, input_manifest_sha256=None):
    context = deepcopy(context)
    digest = input_manifest_sha256 or hashlib.sha256(encoded(dict(role=role, context=context))).hexdigest()
    return dict(version=2, role=role, input_digest=digest, context=context)


def snapshot(destination, documents):
    destination = Path(destination)
    if any(p.is_symlink() for p in (destination, *destination.parents)):
        raise ContractError('Symlink in role snapshot path')
    destination.mkdir(parents=True, exist_ok=False)
    refs = [write(destination, name, value if isinstance(value, bytes) else encoded(value))
            for name, value in documents.items()]
    return write(destination, 'input-manifest.json', encoded(dict(snapshot_version=1,
        files={ref['path']: ref['sha256'] for ref in refs})))


def exported_files(metadata, kind=None, *, submission):
    from taskpilot.generation.next_protocol import validate_export
    checked = validate_export(metadata.get('patch_export') or {}, submission)
    if not checked.get('accepted'):
        raise ContractError('Invalid normalized artifact export: ' + str(checked.get('error')))
    envelope = exporter.decode(metadata['patch_export']['output'])
    return decode_export(metadata, expected={row['name'] for row in envelope['files']})


def archive_submission(root, metadata, spec):
    """Keep real captures, including failed submissions, without unsafe paths."""
    from taskpilot.generation.next_protocol import ROLE_FILES
    output = (metadata.get('patch_export') or {}).get('output')
    if not isinstance(output, str):
        return
    root = Path(root)/'submission'
    write(root, 'export-envelope.json', output.encode('utf-8'))
    try:
        envelope = exporter.decode(output)
        allowed = ROLE_FILES[spec['role']][1]
        captures = {}
        for key, prefix in [('raw_files', 'raw'), ('files', 'canonical'), ('diagnostic_files', 'diagnostic')]:
            rows = envelope.get(key)
            if rows is None:
                continue
            names = {row.get('name') for row in rows}
            if not names <= allowed:
                raise ContractError('Unexpected submission artifact name')
            captures[prefix] = decode_export({'patch_export': dict(passed=True, output=json.dumps(dict(
                export_version=1, status='exported', files=rows)))}, expected=names)
    except (ContractError, ValueError, KeyError, TypeError, AttributeError) as exc:
        write(root, 'archive-error.json', encoded(dict(error=str(exc))))
        return
    for prefix, files in captures.items():
        for name, raw in files.items():
            write(root, prefix + '/' + name, raw)
    if 'normalization_audit' in envelope:
        write(root, 'normalization_audit.json', encoded(envelope['normalization_audit']))


def fingerprint(bundle, task_path):
    package = load_task_package(bundle, task_path)
    return package.environment['repository'], package.environment['base_commit'], package.gold['patch']['sha256']


class NextPipeline:
    def __init__(self, config, author, teacher, transport, measure, *, rewrite_transport=None):
        from taskpilot.config import load_data_pipeline_prompts, load_refinement_prompt, validate_execution_mode
        validate_execution_mode(config)
        self.config, self.author = config, author
        self.teacher, self.transport, self.measure = teacher, transport, measure
        self.prompts = load_data_pipeline_prompts(config['data_pipeline'])
        self.refinement_prompt = load_refinement_prompt(config)
        self.rewrite_transport = rewrite_transport or issue_rewrite.send

    async def rewrite_statement(self, folder, tid, revision, statement):
        root = Path(folder)/'data-pipeline/rewrite'
        settings = issue_rewrite.settings(self.config['generation'], {})
        prompt = self.prompts['rewrite']
        snapshot(root/'input', {'problem_statement.md': statement})
        body = issue_rewrite.request(settings, prompt, statement.decode('utf-8'))
        request_ref = write(root, 'request.json', encoded(body))
        prompt_ref = write(root, 'prompt.json', encoded(prompt))
        episode = f'{tid}-r{revision}-rewrite'
        record = dict(task_id=tid, revision=revision, request_id=episode, status='failed',
            source_statement_sha256=hashlib.sha256(statement).hexdigest(),
            prompt_sha256=prompt_ref['sha256'], request_sha256=request_ref['sha256'], settings=settings)
        async def execute():
            try:
                response = await self.teacher.run('rewrite', tid, revision,
                    lambda: self.measure('rewrite', tid, revision,
                        lambda: self.rewrite_transport(settings, body, episode)))
                write(root, 'response.json', encoded(response))
                final = issue_rewrite.statement_from(response, settings['api_mode']).encode('utf-8')
                write(root, 'problem_statement.md', final)
                record.update(status='success', statement_sha256=hashlib.sha256(final).hexdigest(),
                    original_word_count=len(statement.decode('utf-8').split()),
                    word_count=len(final.decode('utf-8').split()), usage=response.get('usage'))
                write(root, 'result.json', encoded(record))
                return final
            except (OSError, RuntimeError) as exc:
                record.update(status='failed' if (root/'response.json').exists() else 'remote_state_unknown', error=str(exc))
                write(root, 'result.json', encoded(record))
                raise StageFailure('rewrite', str(exc), kind='infra_error', record=record) from exc
            except (ContractError, ValueError, TypeError, KeyError, AttributeError) as exc:
                if isinstance(exc, issue_rewrite.ResponseError):
                    write(root, 'response.json', encoded(exc.response))
                record.update(error=str(exc))
                write(root, 'result.json', encoded(record))
                raise StageFailure('rewrite', str(exc),
                    kind='infra_error' if isinstance(exc, issue_rewrite.ResponseError) else 'invalid_task', record=record) from exc
        # Do not release the chain or G while an already dispatched text request
        # is still running, even if the caller is cancelled.
        task = asyncio.create_task(execute())
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            await asyncio.gather(task, return_exceptions=True)
            raise

    def base(self, environment, inventory, *, include_existing_tests=False):
        document = dict(repository=environment['repository'], base_commit=environment['base_commit'],
            cwd=environment['cwd'], test_runner=environment['test_runner'],
            allowed_categories=list(self.author['author_environment']['allowed_categories']),
            allowed_new_hidden_test_pattern=Path(self.author['author_environment']['allowed_new_hidden_test_pattern']).name)
        # The original task's selected regressions must not steer issue selection.
        # Writers and the private submission/validation context still retain them.
        if include_existing_tests:
            document['existing_test_ids'] = list(inventory['tests'])
        return document

    async def episode(self, folder, role, environment, inventory, tid, revision, documents, *, binding=None):
        from taskpilot.generation.final import exported_result
        # Keep the issue submission protocol and artifact layout. Only the editor
        # prompt changes; initial authoring remains independently configurable.
        editing = role == 'issue' and 'parent-issue.md' in documents
        if editing:
            from taskpilot.config import refinement_enabled
            if not refinement_enabled(self.config):
                raise ContractError('refinement is disabled')
        root = Path(folder)/'data-pipeline'/role
        ref = await run_blocking(snapshot, root/'input', documents)
        prompt = (self.refinement_prompt or self.prompts['issue']) if editing else self.prompts[role]
        visible = dict(role=role, input_directory='/taskpilot-input', output_directory='/taskpilot-output',
            input_files=sorted(documents), base_commit=environment['base_commit'])
        rendered = dict(prompt_version=prompt['prompt_version'], system=prompt['system'],
            user=prompt['user_template'].replace('{{PIPELINE_CONTEXT_JSON}}', json.dumps(visible)))
        if role == 'issue' and not editing and 'solver_feedback.json' in documents:
            from taskpilot.generation.solver_feedback import AUTHOR_INSTRUCTION
            rendered['system'] += '\n\n' + AUTHOR_INSTRUCTION
        episode = f'{tid}-r{revision}-{role}'
        context = dict(existing_test_ids=list(inventory['tests']), collect_all_hidden_tests=True,
            allowed_categories=self.author['author_environment']['allowed_categories'])
        if binding is not None:
            context.update(binding=binding, problem_statement=documents['problem_statement.md'].decode('utf-8'),
                statement_sha256=binding['statement_sha256'])
        if role == 'tests' and 'counterexample.py' in documents:
            context.update(counterexample_file=documents['counterexample.json']['test_file'],
                counterexample_sha256=hashlib.sha256(documents['counterexample.py']).hexdigest())
        spec = submission_spec(role, context, input_manifest_sha256=ref['sha256'])
        body = payload(self.author, environment, inventory, rendered, episode, artifact_submission=spec)
        parameters = author_parameters(environment, inventory, self.author['author_environment'], artifact_submission=spec)
        parameters.update(input_directory='/taskpilot-input', input_manifest_sha256=ref['sha256'], require_readonly_mount=True)
        body['tasks'][0].update(docker_volumes=[str((root/'input').resolve(strict=True)) + ':/taskpilot-input:ro'],
            patch_export=export_request(parameters))
        if 'previous.patch' in documents:
            # Only this writer's old artifact is applied; never a parent bundle.
            body['tasks'][0]['docker_init_command'] += '\ngit apply --binary /taskpilot-input/previous.patch\n'
        write(root, 'prompt.json', encoded(rendered))
        write(root, 'request.json', encoded(body))
        admission_stage = ('initial' if revision == 1 else 'refinement') if role == 'issue' else role
        try:
            response = await self.teacher.run(admission_stage, tid, revision,
                lambda: self.measure(role, tid, revision, lambda: self.transport(self.author, body, episode)))
            write(root, 'trace.json', encoded(response))
            results = response.get('results', [])
            if len(results) == 1 and results[0].get('task_id') == episode:
                archive_submission(root, results[0].get('metadata') or {}, spec)
            result = exported_result(response, episode, submission=spec)
            files = exported_files(result.get('metadata') or {}, submission=spec)
            for name, raw in files.items():
                write(root, 'export/' + name, raw)
            write(root, 'receipt.json', encoded(result['metadata']['artifact_submission']))
            return files
        except (ContractError, ValueError, TypeError, KeyError, UnicodeError) as exc:
            raise StageFailure(role, str(exc)) from exc
        except (RuntimeError, TimeoutError, ConnectionError) as exc:
            raise StageFailure(role, str(exc), kind='infra_error') from exc

    async def compose(self, folder, environment, inventory, tid, revision, *, assignment=None,
                      proposer_context=None, seed=None, parent_statement=None, feedback=None,
                      solver_feedback=None):
        from taskpilot.config import refinement_enabled
        if parent_statement is not None and not refinement_enabled(self.config):
            raise ContractError('refinement is disabled')
        documents = {'base.json': self.base(environment, inventory)}
        if solver_feedback is not None and parent_statement is None and revision == 1:
            documents['solver_feedback.json'] = deepcopy(solver_feedback)
        if assignment is not None:
            documents['assignment.json'] = assignment
        if proposer_context is not None:
            documents['proposer-context.json'] = proposer_context
        if seed is not None:
            # Seed gold/tests are answer material, not an issue-author input.
            documents['seed.json'] = {key: seed[key] for key in (
                'seed_id', 'source', 'environment_id', 'seed_class', 'problem_statement') if key in seed}
        if parent_statement is not None:
            documents['parent-issue.md'] = parent_statement.encode('utf-8')
        if feedback is not None:
            documents['feedback.json'] = feedback
        issue_files = await self.episode(folder, 'issue', environment, inventory, tid, revision, documents)
        issue = exporter.decode(issue_files['issue.json'])
        statement = await self.rewrite_statement(folder, tid, revision, issue_files['problem_statement.md'])
        return await self.writers(folder, environment, inventory, tid, revision,
            statement, issue)

    async def writers(self, folder, environment, inventory, tid, revision, statement, issue,
                      *, previous=None, counterexample=None, repair_requirements=None, retain_gold=None):
        binding = dict(task_id=tid, revision=revision, base_commit=environment['base_commit'],
            statement_sha256=hashlib.sha256(statement).hexdigest())
        frozen = {'problem_statement.md': statement, 'issue.json': binding,
                  'base.json': self.base(environment, inventory, include_existing_tests=True)}
        frozen_root = Path(folder)/'data-pipeline/frozen-issue'
        frozen_ref = await run_blocking(snapshot, frozen_root, frozen)
        roles = ['tests'] if retain_gold is not None else ['tests', 'gold']
        async def writer(role):
            documents = dict(frozen)
            if previous and role in previous:
                documents.update({'previous.patch': previous[role]['patch'],
                                  'previous.json': previous[role]['metadata']})
            if repair_requirements:
                documents['repair-requirements.json'] = repair_requirements
            if counterexample is not None and role == 'tests':
                documents.update({'counterexample.py': counterexample['source'],
                    'counterexample.json': dict(test_file=counterexample['test_file'])})
            return await self.episode(folder, role, environment, inventory, tid, revision, documents, binding=binding)
        # run_blocking shields dispatched work; always drain both children before
        # releasing the chain's image, including during cancellation.
        tasks = [asyncio.create_task(writer(role)) for role in roles]
        all_done = asyncio.gather(*tasks, return_exceptions=True)
        try:
            results = await asyncio.shield(all_done)
        except asyncio.CancelledError:
            await all_done
            raise
        for value in results:
            if isinstance(value, BaseException):
                raise value
        manifest = read_json_file(_artifact(frozen_root, frozen_ref))[0]
        for name, sha in manifest['files'].items():
            _artifact(frozen_root, dict(path=name, sha256=sha))
        if (frozen_root/'problem_statement.md').read_bytes() != statement:
            raise ContractError('Frozen issue changed during independent generation')
        outputs = dict(zip(roles, results))
        test_meta = exporter.decode(outputs['tests']['tests.json'])
        assessment = test_meta['issue_assessment']
        if assessment['decision'] != 'accept':
            raise StageFailure('issue_assessment', assessment['reason'], kind='issue_assessment',
                state='incomplete' if assessment['decision'] == 'uncertain' else 'discarded', record=assessment)
        gold = retain_gold or outputs['gold']
        gold_meta = exporter.decode(gold['gold.json'])
        if set(test_meta['hidden_test_files']) & set(gold_meta['implementation_files']):
            raise ContractError('Independent writer changes overlap')
        if issue['category'] not in self.author['author_environment']['allowed_categories']:
            raise ContractError('Issue category differs from the assigned task kind')
        candidate = dict(draft_version=1, problem_statement_file='problem_statement.md',
            category=issue['category'], rationale=issue['rationale'],
            implementation_files=gold_meta['implementation_files'], hidden_test_files=test_meta['hidden_test_files'],
            requirements_coverage=test_meta['requirements_coverage'], p2p_tests=list(inventory['tests']))
        files = {'problem_statement.md': statement, 'candidate.json': encoded(candidate),
            'implementation.patch': gold['implementation.patch'], 'hidden-tests.patch': outputs['tests']['hidden-tests.patch']}
        receipts = {role: read_json_file(Path(folder)/'data-pipeline'/role/'receipt.json')[0] for role in roles}
        issue_receipt = Path(folder)/'data-pipeline/issue/receipt.json'
        if issue_receipt.exists():
            receipts['issue'] = read_json_file(issue_receipt)[0]
        composition = dict(schema_version=1, binding=binding,
            submissions=receipts, assessment=assessment, gold_retained=retain_gold is not None)
        rewrite_result = Path(folder)/'data-pipeline/rewrite/result.json'
        if rewrite_result.exists():
            composition['rewrite'] = read_json_file(rewrite_result)[0]
            if composition['rewrite'].get('statement_sha256') != binding['statement_sha256']:
                raise ContractError('Rewrite output differs from frozen public issue')
        records = {'issue-first.json': encoded(composition)}
        write(Path(folder)/'data-pipeline', 'composition.json', records['issue-first.json'])
        for name, raw in files.items():
            write(Path(folder), 'export/' + name, raw)
        return files, records

    async def repair(self, folder, task_path, destination, review, files):
        from taskpilot.generation import quality_repair
        folder, destination = Path(folder), Path(destination)
        package = load_task_package(folder/'bundle', task_path)
        candidate = read_json_file(folder/'bundle/generation/candidate.json')[0]
        inventory = read_json_file(_artifact(folder/'bundle', package.environment['existing_tests']))[0]
        previous = {'tests': dict(patch=_artifact(folder/'bundle', package.grading['hidden_test_patch']).read_bytes(),
            metadata={key: candidate[key] for key in ('hidden_test_files', 'requirements_coverage')})}
        old_gold = {'implementation.patch': _artifact(folder/'bundle', package.gold['patch']).read_bytes(),
                    'gold.json': encoded(dict(implementation_files=candidate['implementation_files']))}
        gold_error = any(row['kind'] == 'gold_error' for row in review['report']['findings'])
        if gold_error:
            previous['gold'] = dict(patch=old_gold['implementation.patch'],
                metadata=dict(implementation_files=candidate['implementation_files']))
        # Only literal public requirements cross to the gold writer. Full
        # findings, hidden node IDs and counterexample source remain private.
        requirements = dict(requirements=sorted({row['requirement_quote'] for row in review['report']['findings']}),
            instruction='Recheck these public requirements; preserve the frozen issue and existing behavior.')
        counterexample = dict(test_file=review['report']['counterexample']['test_file'], source=files['counterexample.py'])
        revision = package.task['revision'] + 1
        repaired, records = await self.measure('quality_repair', package.task['task_id'], revision,
            lambda: self.writers(destination, package.environment, inventory, package.task['task_id'], revision,
                package.task['problem_statement'].encode('utf-8'),
                {key: candidate[key] for key in ('category', 'rationale')}, previous=previous,
                counterexample=counterexample, repair_requirements=requirements,
                retain_gold=None if gold_error else old_gold))
        # The immutable revision builder requires a real primary prompt record.
        # Tests always run for a repair; preserve that exact submitted prompt,
        # rather than inventing a combined writer prompt or asking the model.
        records.update({'config.json': encoded(self.author),
            'prompt.json': (destination/'data-pipeline/tests/prompt.json').read_bytes(),
            'review.json': files['review.json'],
            'counterexample.py': files['counterexample.py'], 'replay.json': encoded(review['replay']),
            'input-manifest.json': (destination/'data-pipeline/frozen-issue/input-manifest.json').read_bytes()})
        if gold_error:
            records['gold-prompt.json'] = (destination/'data-pipeline/gold/prompt.json').read_bytes()
        generator = dict(model_name=self.config['generation']['model_name'],
            deployment_version=self.config['generation']['deployment_version'],
            request_model=self.config['generation']['request_model'], config_ref='quality-repair/config.json')
        return await run_blocking(quality_repair.build_revision, folder/'bundle', task_path,
            destination/'bundle', repaired, records, generator, self.config['run_id'])

