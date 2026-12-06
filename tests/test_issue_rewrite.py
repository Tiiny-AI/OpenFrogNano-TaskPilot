"""HTTP and output contracts for the issue-first rewrite stage."""
import asyncio
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading

import pytest

from taskpilot.generation import issue_rewrite as rewrite


def rewritten(text='# Observable problem\n\nInput produces an unexpected result.'):
    return dict(choices=[dict(finish_reason='stop', message=dict(role='assistant', content=text))],
                usage=dict(prompt_tokens=50, completion_tokens=20))


@pytest.mark.parametrize('kind', ['empty', 'truncated', 'tool', 'refusal', 'reasoning_only'])
def test_rewrite_rejects_nonfinal_or_nonpublic_outputs(kind):
    response = rewritten()
    message = response['choices'][0]['message']
    if kind == 'empty':
        message['content'] = '  '
    elif kind == 'truncated':
        response['choices'][0]['finish_reason'] = 'length'
    elif kind == 'tool':
        message['tool_calls'] = [{'name': 'terminal'}]
    elif kind == 'refusal':
        message['refusal'] = 'Cannot comply'
    else:
        message['content'] = None
        message['reasoning_content'] = 'private thoughts'
    with pytest.raises(ValueError):
        rewrite.statement_from(response, 'chat_completions')


@pytest.mark.parametrize('mode', ['chat_completions', 'responses'])
def test_rewrite_http_transport_and_output_parsing(mode, monkeypatch):
    received = []
    monkeypatch.setenv('REWRITE_TEST_TOKEN', 'fixture-key')
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass
        def do_POST(self):
            received.append((self.path, self.headers['Authorization'],
                json.loads(self.rfile.read(int(self.headers['Content-Length'])))))
            payload = rewritten() if mode == 'chat_completions' else dict(status='completed', output=[
                dict(type='reasoning', summary=[]), dict(type='message', content=[dict(type='output_text', text='# Rewritten')])])
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            self.wfile.write(json.dumps(payload).encode())
    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        settings = rewrite.settings(dict(endpoint=f'http://127.0.0.1:{server.server_port}/v1',
            request_model='fixture', api_mode=mode, timeout_seconds=10), dict(credential_env='REWRITE_TEST_TOKEN'))
        body = rewrite.request(settings, dict(system='Rewrite only.', user_template='{{PROBLEM_STATEMENT}}'), 'Raw draft')
        assert 'fixture-key' not in json.dumps(body)
        response = asyncio.run(rewrite.send(settings, body, 'fixture-rewrite'))
        assert rewrite.statement_from(response, mode).startswith('# ')
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
    assert len(received) == 1
    path, token, payload = received[0]
    assert path == ('/v1/chat/completions' if mode == 'chat_completions' else '/v1/responses')
    assert token == 'Bearer fixture-key'
    assert 'tools' not in payload


def test_rewrite_responses_incomplete_and_unexpected_tool_rejected():
    with pytest.raises(ValueError, match='did not complete'):
        rewrite.statement_from(dict(status='incomplete', output=[]), 'responses')
    with pytest.raises(ValueError, match='tool call'):
        rewrite.statement_from(dict(status='completed', output=[dict(type='function_call')]), 'responses')
