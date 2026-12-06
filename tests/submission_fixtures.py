"""Build trusted submission specs and exercise the embedded role collector."""
import base64
from copy import deepcopy
import json
import os
import shlex
import subprocess

CID = 'C' + 'a' * 12 + '-001'
CONTEXT = dict(binding=dict(task_id='one', revision=1, input_manifest_sha256='a' * 64),
               current_statement_ids=[CID], problem_statement='Return one, preserving Unicode é.\r\n')


def spec(role, context=None, digest='a' * 64):
    return dict(version=2, role=role, input_digest=digest, context=deepcopy(CONTEXT if context is None else context))

def unpack(result):
    return {row['name']: base64.b64decode(row['content_b64'], validate=True) for row in result['files']}

def invoke(request, cwd):
    process = subprocess.run(shlex.split(request['command']), input=request['stdin_data'].encode(),
        cwd=cwd, env={**os.environ, 'PYTHONPATH': '', 'CUDA_VISIBLE_DEVICES': '', 'RAY_ENABLE_AUTO_CONNECT': '0'},
        capture_output=True, timeout=30)
    assert process.returncode == 0, process.stderr
    return json.loads(process.stdout)
