"""Real HTTP timeout/release ordering, with no Docker or model calls."""
import asyncio
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
from types import SimpleNamespace
import urllib.error
import urllib.request

import pytest

from taskpilot.adapters.task_images import TaskImages, ImageTasks, ImageError, install
from test_task_images import A, B, Docker


@pytest.fixture
def service():
    entered, proceed, finished = threading.Event(), threading.Event(), threading.Event()
    docker = Docker()
    store = TaskImages(docker=docker, prefix='registry.test/swe/', floor=100, free=lambda:1000)
    def rollout(body):
        entered.set()
        assert proceed.wait(5)
        return {'success': True}
    hermes = SimpleNamespace(_run_rollouts=rollout)
    class Handler(BaseHTTPRequestHandler):
        def _authorized(self):return True
        def _read_payload(self):return json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        def _send_json(self, code, value):
            raw=json.dumps(value).encode()
            self.send_response(code);self.send_header('Content-Length',str(len(raw)));self.end_headers()
            try:self.wfile.write(raw)
            except (BrokenPipeError,ConnectionResetError):pass
        def do_POST(self):
            try:self._send_json(200,hermes._run_rollouts(self._read_payload()))
            finally:finished.set()
        def log_message(self,*args):pass
    hermes._TrajectoryRequestHandler=Handler
    install(hermes,store)
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
    server.daemon_threads=True
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    base=f'http://127.0.0.1:{server.server_port}'
    try:yield SimpleNamespace(base=base,store=store,docker=docker,hermes=hermes,entered=entered,proceed=proceed,finished=finished)
    finally:
        proceed.set();server.shutdown();server.server_close();thread.join(5)


def test_http_timeout_keeps_original_error_and_hands_cleanup_to_backend(service):
    x=service
    images=ImageTasks([x.base])
    entry=None
    async def run():
        nonlocal entry
        async with images.scope('timed-out',A):
            entry=x.store.entries[A]
            request=urllib.request.Request(x.base+'/v1/trajectory_rollouts',
                data=json.dumps({'tasks':[{'docker_image':A}]}).encode(),headers={'Content-Type':'application/json'})
            opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open(request,timeout=.1) as response:response.read()
    with pytest.raises(TimeoutError):asyncio.run(run())
    assert x.entered.is_set() and not x.finished.is_set()
    assert x.store.status()[A]['pending_release']==['timed-out']
    assert not x.docker.removed
    # The same driver can immediately continue another task while A is busy.
    async def next_task():
        async with images.scope('next',B):pass
    asyncio.run(next_task())
    assert x.docker.removed==[B]
    x.proceed.set();assert x.finished.wait(5)
    entry.deleting.result(5)
    assert x.store.status()=={} and x.docker.removed==[B,A]


def test_http_delete_failure_is_nonfatal_and_preserves_image(service):
    x=service;images=ImageTasks([x.base])
    images.request(x.base,'retain',A,'task');x.docker.containers.add(A)
    result=images.request(x.base,'release',A,'task')
    assert result['deferred'] and 'Image still has containers' in result['cleanup_error']
    assert 'containers' in x.store.status()[A]['cleanup_error']
    x.docker.containers.clear()
    assert images.request(x.base,'release',A,'task')['deferred']
    async def next_task():
        async with images.scope('next',B):pass
    asyncio.run(next_task())
    assert x.docker.removed==[B] and A in x.docker.images


def test_legacy_backend_release_409_does_not_escape_client_or_retry(service,monkeypatch,caplog):
    x=service;handler=x.hermes._TrajectoryRequestHandler;original=handler.do_POST;calls=[]
    def legacy(self):
        if self.headers.get('X-Request-ID')=='legacy-release':
            calls.append(self._read_payload())
            return self._send_json(409,dict(error='Image still has containers'))
        return original(self)
    monkeypatch.setattr(handler,'do_POST',legacy)
    images=ImageTasks([x.base])
    async def run():
        async with images.scope('legacy',A):pass
        async with images.scope('next',B):pass
    asyncio.run(run())
    assert len(calls)==1 and calls[0]['action']=='release'
    assert '409' in caplog.text and 'Image still has containers' in caplog.text
    assert x.docker.removed==[B] and A in x.docker.images
