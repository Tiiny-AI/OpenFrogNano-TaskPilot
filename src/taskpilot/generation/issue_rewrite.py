"""One fresh, tool-free text request; no author context, retries or repository access."""
import json
import os
import urllib.request
from urllib.error import HTTPError

from taskpilot.async_io import run_blocking
from taskpilot.model_config import base_url, normalize, validate


FIELDS = {'endpoint', 'request_model', 'api_mode', 'credential_env', 'reasoning',
          'sampling', 'thinking', 'max_tokens', 'timeout_seconds'}


class ResponseError(ValueError):
    """A response was received, but it cannot be used as a completed rewrite."""
    def __init__(self, message, response):
        super().__init__(message)
        self.response = response


def settings(generation, overrides):
    if not isinstance(overrides, dict) or set(overrides) - FIELDS:
        raise ValueError('Unknown rewrite model settings')
    result = {k: v for k, v in generation.items() if k in FIELDS}
    result.update(overrides)
    if result.get('max_tokens') is None:
        result['max_tokens'] = 65536
    result = normalize(result)
    if result['api_mode'] not in {'chat_completions', 'responses'}:
        raise ValueError('Unsupported rewrite api_mode')
    for key in ('max_tokens', 'timeout_seconds'):
        if type(result.get(key)) is not int or result[key] <= 0:
            raise ValueError('rewrite.' + key + ' must be a positive integer')
    validate(result)
    return result


def request(settings, prompt, statement):
    # The only dynamic model-visible input is the raw public statement.
    user = prompt['user_template'].replace('{{PROBLEM_STATEMENT}}', statement)
    messages = [dict(role='system', content=prompt['system']), dict(role='user', content=user)]
    body = dict(model=settings['request_model'])
    reasoning = settings.get('reasoning')
    if settings['api_mode'] == 'responses':
        body.update(input=messages, max_output_tokens=settings['max_tokens'], store=False)
        if reasoning:
            body['reasoning'] = {k: v for k, v in reasoning.items() if v is not None}
    else:
        body.update(messages=messages, max_tokens=settings['max_tokens'])
        if reasoning:
            body['reasoning_effort'] = reasoning['effort']
        if settings.get('thinking') is not None:
            body['chat_template_kwargs'] = dict(enable_thinking=settings['thinking'])
    for key, value in (settings.get('sampling') or {}).items():
        if value is not None:
            body[key] = -1 if key == 'top_k' and value == 0 else value
    return body


def statement_from(response, api_mode):
    if api_mode == 'responses':
        if response.get('status') != 'completed':
            raise ValueError('Rewrite response did not complete')
        output = response.get('output') or []
        if any(item.get('type') not in {'message', 'reasoning'} for item in output):
            raise ValueError('Rewrite returned an unexpected tool call')
        parts = []
        for item in output:
            if item.get('type') == 'message':
                for part in item.get('content', []):
                    if part.get('type') != 'output_text':
                        raise ValueError('Rewrite returned a refusal or non-text content')
                    parts.append(part['text'])
        text = '\n'.join(parts)
    else:
        choices = response.get('choices') or []
        if len(choices) != 1 or choices[0].get('finish_reason') != 'stop':
            raise ValueError('Rewrite did not finish normally (possibly truncated)')
        message = choices[0]['message']
        if message.get('tool_calls') or message.get('function_call') or message.get('refusal'):
            raise ValueError('Rewrite returned a tool call or refusal')
        text = message.get('content')
    if not isinstance(text, str) or not text.strip():
        raise ValueError('Rewrite returned an empty statement')
    return text


async def send(settings, body, request_id):
    def post():
        suffix = '/responses' if settings['api_mode'] == 'responses' else '/chat/completions'
        endpoint = base_url(settings['endpoint'], settings['api_mode']) + suffix
        headers = {'Content-Type': 'application/json', 'X-Request-ID': request_id}
        credential = settings.get('credential_env')
        if credential:
            headers['Authorization'] = 'Bearer ' + os.environ[credential]
        req = urllib.request.Request(endpoint, data=json.dumps(body).encode(), headers=headers)
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            with opener.open(req, timeout=settings['timeout_seconds']) as response:
                raw = response.read()
        except HTTPError as exc:
            raise ResponseError('Rewrite HTTP response: ' + str(exc.code),
                dict(http_status=exc.code, error=str(exc))) from exc
        try:
            return json.loads(raw)
        except (ValueError, UnicodeError) as exc:
            raise ResponseError('Rewrite response is not JSON',
                dict(error='invalid_json', raw_response=raw.decode('utf-8', errors='replace'))) from exc
    return await run_blocking(post)
