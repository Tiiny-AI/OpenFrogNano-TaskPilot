"""Run-scoped, single-flight source checks before the first teacher call."""

import asyncio
from collections import Counter
import hashlib
import json
from pathlib import Path
import urllib.request

from taskpilot.async_io import run_blocking
from taskpilot.contracts import validate_document
from taskpilot.generation.source_probe import PROBE_SHA256


def encoded(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, indent=2) + '\n').encode()


def signature(environment, inventory, execution):
    material = dict(check_version=1, probe_sha256=PROBE_SHA256,
        environment={k: environment[k] for k in ('image_ref', 'base_commit', 'cwd', 'initialization', 'test_runner')},
        tests=inventory['tests'], execution=execution)
    return hashlib.sha256(encoded(material)).hexdigest()


def unsupported_tests(tests):
    return [t for t in tests if '::' not in t or not t.split('::', 1)[0].endswith('.py')
            or t.startswith('/') or '\\' in t.split('::', 1)[0]
            or any(p in ('', '.', '..', '.git') for p in t.split('::', 1)[0].split('/'))]


def validate_response(body, response):
    if (response.get('check_version') != 1 or response.get('key') != body['key']
            or response.get('status') not in ('passed', 'rejected', 'incomplete')):
        raise ValueError('Invalid source-check response binding/status')
    if response['status'] == 'passed':
        expected = set(body['inventory']['tests'])
        collect, run = response['collect'], response['run']
        preparation = response['preparation']
        ids = collect['ids']
        counts = Counter(ids)
        passed = {r['nodeid'] for r in run['reports'] if r['when'] == 'call'
                  and r['outcome'] == 'passed' and not r['xfail']}
        bad = {r['nodeid'] for r in run['reports'] if r['outcome'] != 'passed' or r['xfail']}
        if (preparation['status'] != 'complete' or preparation['after']['head'] != body['environment']['base_commit']
                or collect.get('error') or collect['collection_errors'] or collect['exit_code'] != 0
                or any(counts[t] != 1 for t in expected)
                or run.get('error') or run['collection_errors'] or run['exit_code'] not in (0, 1)
                or not expected <= passed - bad):
            raise ValueError('Source-check pass lacks complete P2P/preparation evidence')


async def check_remote(endpoint, body):
    def post():
        request = urllib.request.Request(endpoint.rstrip('/') + '/v1/source-environment-checks',
            data=encoded(body), headers={'Content-Type': 'application/json', 'X-Request-ID': body['key']})
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(request, timeout=body['execution']['timeout_s'] + 300) as response:
            return json.loads(response.read())
    return await run_blocking(post)


class SourceCheckFailure(RuntimeError):
    def __init__(self, record, ref):
        self.error = dict(kind='invalid_task' if record['status'] == 'rejected' else 'infra_error',
            code=record.get('code') or 'source_check_incomplete',
            message='Source P2P check did not pass before generation', source_check_ref=ref)
        super().__init__(self.error['message'])


class SourceChecks:
    def __init__(self, root, endpoint, execution, *, transport=None):
        self.root, self.endpoint = Path(root), endpoint.rstrip('/')
        self.execution = dict(execution)
        self.transport = transport or check_remote
        self.root.mkdir(parents=True, exist_ok=True)
        context = dict(check_version=1, endpoint=self.endpoint, probe_sha256=PROBE_SHA256,
                       execution=self.execution)
        path = self.root / 'context.json'
        if path.exists() and json.loads(path.read_text()) != context:
            raise ValueError('Source-check cache context changed')
        if not path.exists():
            self.save(path, context)
        self.pending, self.records = {}, {}
        self.remote_calls = self.cache_hits = 0

    @staticmethod
    def save(path, value):
        raw = encoded(value)
        temporary = path.with_suffix('.tmp')
        temporary.write_bytes(raw)
        temporary.replace(path)
        if path.read_bytes() != raw:
            raise OSError('Source-check evidence publication failed')

    def ref(self, key):
        path = self.root / key / 'record.json'
        return dict(path=str(path.resolve()), sha256=hashlib.sha256(path.read_bytes()).hexdigest())

    async def ensure(self, environment, inventory):
        validate_document('environment', environment)
        validate_document('existing-tests', inventory)
        key = signature(environment, inventory, self.execution)
        if key in self.pending:
            self.cache_hits += 1
        else:
            self.pending[key] = asyncio.create_task(self.check(key, environment, inventory))
        record = await asyncio.shield(self.pending[key])
        ref = self.ref(key)
        if record['status'] != 'passed':
            raise SourceCheckFailure(record, ref)
        return ref

    async def check(self, key, environment, inventory):
        folder = self.root / key
        folder.mkdir(exist_ok=True)
        path = folder / 'record.json'
        body = dict(check_version=1, key=key, environment=environment, inventory=inventory,
                    execution=self.execution)
        if path.exists():
            self.cache_hits += 1
            record = json.loads(path.read_text())
            response = folder / 'response.json'
            if (record['key'] != key or record['status'] not in ('passed', 'rejected', 'incomplete')
                    or hashlib.sha256(response.read_bytes()).hexdigest() != record['response_sha256']):
                raise ValueError('Source-check cache evidence differs from its binding')
            evidence = json.loads(response.read_text())
            validate_response(body, evidence)
            if record['status'] != evidence['status'] or record['code'] != evidence.get('code'):
                raise ValueError('Source-check record disagrees with its evidence')
            self.records[key] = record
            return record
        invalid = unsupported_tests(inventory['tests'])
        if (folder / 'request.json').exists():
            response = dict(check_version=1, key=key, status='incomplete', code='source_check_interrupted')
        elif invalid:
            response = dict(check_version=1, key=key, status='rejected', code='source_p2p_unsupported_ids',
                            unsupported_ids=invalid)
        else:
            self.save(folder / 'request.json', body)
            self.remote_calls += 1
            try:
                response = await self.transport(self.endpoint, body)
                validate_response(body, response)
            except Exception as exc:
                response = dict(check_version=1, key=key, status='incomplete', code='source_check_transport_error',
                                error=f'{type(exc).__name__}: {exc}')
        self.save(folder / 'response.json', response)
        record = dict(check_version=1, key=key, status=response['status'], code=response.get('code'),
            source_instance_id=environment['provenance']['source_instance_id'],
            response_sha256=hashlib.sha256((folder / 'response.json').read_bytes()).hexdigest())
        self.save(path, record)
        self.records[key] = record
        return record

    def summary(self):
        return dict(remote_calls=self.remote_calls, cache_hits=self.cache_hits, checked=len(self.records),
                    counts=dict(Counter(r['status'] for r in self.records.values())), cache_root=str(self.root.resolve()))
