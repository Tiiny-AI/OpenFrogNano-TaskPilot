"""Common arguments for offline TaskPilot round tests."""


def cli_args(example, root):
    return ['--run.dir', str(root), '--inputs.checkpoint', str(example / 'model'),
        '--inputs.environment_index', str(example / 'dataset/environment-index.json'),
        '--teacher.endpoint', 'http://teacher.test/v1', '--teacher.request_model', 'fixture',
        '--services.generator_url', 'http://generator.test:8000',
        '--services.grader_url', 'http://grader.test:8001',
        '--services.solver_url', 'http://solver.test:8002',
        '--ray.router_url', 'http://127.0.0.1:8003', '--pipeline.selection_seed', '123']


def submitted(identity, spec, files):
    import base64
    from hashlib import sha256
    import json
    from taskpilot.generation import next_protocol
    raw = next_protocol.normalize_export(dict(export_version=1, status='exported', files=[
        dict(name=name, content_b64=base64.b64encode(data).decode(), sha256=sha256(data).hexdigest())
        for name, data in files.items()]), spec)
    payload = json.dumps(raw)
    export = dict(passed=True, status='passed', exit_code=0, output=payload)
    verdict = next_protocol.validate_export(export, spec)
    assert verdict['accepted'], verdict
    receipt = dict(version=2, status='accepted', episode_id=identity, role=spec['role'],
        input_digest=spec['input_digest'], artifact_digests=verdict['artifact_digests'],
        export_sha256=sha256(payload.encode()).hexdigest())
    return dict(results=[dict(task_id=identity, success=True, completed=True, partial=False,
        metadata=dict(patch_export=export, artifact_submission=receipt,
            last_model_response=dict(finish_reason='tool_calls', tool_calls=[dict(name='submit_artifacts', arguments={})])))])


def fixture_export(params):
    """Build a bundle fixture from known file lists without simulating a teacher."""
    import base64
    from hashlib import sha256
    import json
    import os
    from pathlib import Path
    import subprocess
    from taskpilot.generation.exporter import native_patch
    from taskpilot.generation.environments import encoded
    root = Path(params['cwd'])
    output = Path(params['artifact_directory'])
    candidate = json.loads((output/'candidate.json').read_bytes())
    candidate['p2p_tests'] = params['existing_test_ids']
    if params.get('collect_all_hidden_tests'):
        candidate.pop('f2p_tests', None)
    def git(*args, **kwargs):
        return subprocess.check_output(['git', *args], cwd=root, **kwargs)
    files = {'problem_statement.md': (output/'problem_statement.md').read_bytes(),
             'candidate.json': encoded(candidate)}
    for name, key in [('implementation.patch','implementation_files'),('hidden-tests.patch','hidden_test_files')]:
        files[name] = native_patch(root, params['base_commit'], candidate[key], git, os.environ.copy())
    return dict(export_version=1, status='exported', warnings=[], files=[
        dict(name=name, content_b64=base64.b64encode(raw).decode(), sha256=sha256(raw).hexdigest())
        for name,raw in files.items()])

def teacher_body(config, environment):
    from taskpilot.adapters.teacher_hermes import payload
    from taskpilot.generation.data_pipeline import submission_spec
    return payload(config, environment, dict(system='Fixture', user='Fixture'), 'teacher',
                   artifact_submission=submission_spec('issue', {}), patch_export={'command': 'true'})


def issue_pipeline(tmp_path):
    import json
    from taskpilot.runner import artifact

    refs = {}
    for role in ('issue', 'rewrite', 'tests', 'gold'):
        path = tmp_path / (role + '.json')
        path.write_text(json.dumps(dict(prompt_version=f'issue-first-{role}-v1', system='Use trusted role context.',
                                       user_template='{{PROBLEM_STATEMENT}}' if role == 'rewrite' else '{{PIPELINE_CONTEXT_JSON}}')))
        refs[role] = artifact(path)
    return dict(schema_version=1, mode='issue_first', prompts=refs)
