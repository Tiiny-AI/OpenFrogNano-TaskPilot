"""Offline controller doubles for testing round state transitions."""
from copy import deepcopy
import json

import pytest

from taskpilot import PROMPT_ROOT
from taskpilot.contracts import load_task_package
from taskpilot.generation import data_pipeline as dp, quality
from taskpilot.generation.bundle import decode_export
from taskpilot.generation.environments import encoded, write
from taskpilot.generation.task_revision import build_revision
from taskpilot.runner import artifact
from round_inputs import issue_pipeline
from test_quality import configure_round, execute_round


@pytest.fixture
def controller_round(round_setup, monkeypatch, tmp_path, offline_only):
    x = round_setup
    config = configure_round(x)
    config['data_pipeline'] = issue_pipeline(tmp_path)
    config['quality']['prompts'] = {stage: artifact(PROMPT_ROOT / name) for stage, name in {
        'pre_review': 'issue-first-quality-pre-review.json',
        'post_review': 'issue-first-quality-post-review.json',
        'refinement_check': 'issue-first-quality-refinement-check.json'}.items()}
    config['quality'].update(post_review_enabled=True, refinement_check_enabled=False,
                             max_repairs=1, max_post_review_repairs=1)
    config['admission']['success_counts'] = [3, 4]
    config['refinement']['max_revisions'] = 3
    views, repairs, compositions, outcomes = [], [], [], {}
    failure = {}

    class Pipeline:
        def __init__(self, config, author, teacher, transport, measure):
            self.author, self.teacher, self.measure = author, teacher, measure
        async def compose(self, folder, environment, inventory, tid, revision, **kwargs):
            if failure:
                raise dp.StageFailure(failure['phase'], 'Stage failed', kind=failure['kind'],
                                      state=failure['state'], record={'preserved': True})
            compositions.append(dict(revision=revision, **deepcopy(kwargs)))
            async def composed():
                # Deliberately reuse only the existing controller fixture export.
                # This is not a replacement for real collector/grader E2E coverage.
                files = decode_export(dict(patch_export=dict(passed=True, status='passed', output=json.dumps(x['exported']))))
                if revision > 1:
                    files['problem_statement.md'] = b'Expose value two with precise public behavior.\n'
                write(folder/'data-pipeline/issue', 'prompt.json', encoded(dict(
                    prompt_version='controller-fixture', system='fixture', user='fixture')))
                write(folder/'data-pipeline/issue/input', 'input-manifest.json', encoded(dict(snapshot_version=1, files={})))
                return files, {}
            return await self.teacher.run('initial' if revision == 1 else 'refinement', tid, revision,
                lambda: self.measure('issue', tid, revision, composed))

        async def repair(self, folder, task_path, destination, *args):
            package = load_task_package(folder/'bundle', task_path)
            tid, revision = package.task['task_id'], package.task['revision']
            async def repaired():
                repairs.append(revision)
                files = {'problem_statement.md': package.task['problem_statement'].encode(),
                    'candidate.json': (folder/'bundle/generation/candidate.json').read_bytes(),
                    'implementation.patch': (folder/'bundle'/package.gold['patch']['path']).read_bytes(),
                    'hidden-tests.patch': (folder/'bundle'/package.grading['hidden_test_patch']['path']).read_bytes()}
                records = {'config.json': encoded(self.author), 'prompt.json': encoded({'prompt_version': 'fixture'})}
                return build_revision(folder/'bundle', task_path, destination/'bundle', files, records,
                    package.provenance['generator'], config['run_id'], kind_prefix='quality-repair-r' + str(revision + 1))
            return await self.teacher.run('quality_repair', tid, revision + 1,
                lambda: self.measure('quality_repair', tid, revision + 1, repaired))

    class Gate:
        def __init__(self, config, author, teacher, transport, measure, **kwargs):
            self.author, self.teacher, self.measure = author, teacher, measure
        async def review(self, folder, task_path, stage, *args, **kwargs):
            package = load_task_package(folder/'bundle', task_path)
            revision = package.task['revision']
            async def reviewed():
                views.append((stage, revision))
                outcome = outcomes.get((stage, revision), 'clean')
                decision = outcome if isinstance(outcome, dict) else dict(decision=outcome)
                return dict(stage=stage, report={'counterexample': {'test_file':
                    'test_taskpilot_quality_fixture.py', 'test_ids': ['fixture']}}, **decision), {
                    'counterexample.py': b'def test_fixture(): pass\n'}
            return await self.teacher.run(stage, package.task['task_id'], revision,
                lambda: self.measure(stage, package.task['task_id'], revision, reviewed))
        async def replay(self, *args, **kwargs):
            return dict(status='complete', gold_failed=False)
    monkeypatch.setattr(dp, 'IssueFirstPipeline', Pipeline)
    monkeypatch.setattr(quality, 'QualityGate', Gate)
    async def transport(author_config, body, episode):
        return await x['transport'](author_config, body, episode)
    transport.capabilities = {'artifact_submission_protocols': [2], 'generation_workflows': {'issue_first': 1}}

    def run(successes, *, decisions=None, q=1, r=1, execute=execute_round):
        config['quality'].update(max_repairs=q, max_post_review_repairs=r)
        generation = json.loads(x['gen_path'].read_text())
        generation['generation']['prompt_ref'] = config['data_pipeline']['prompts']['issue']
        x['gen_path'].write_bytes(encoded(generation))
        x['controls']['successes'] = successes
        outcomes.update(decisions or {})
        x['run_path'].write_bytes(encoded(config))
        return execute(x, transport)
    return dict(run=run, config=config, x=x, transport=transport,
                views=views, repairs=repairs, compositions=compositions, failure=failure)
