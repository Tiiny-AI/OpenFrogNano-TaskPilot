"""Provider-neutral teacher settings; offline checks never read secrets."""
from copy import deepcopy
from urllib.parse import urlsplit, urlunsplit

from taskpilot.contracts.shapes import ContractError

TEACHER_FIELDS = ('model_name', 'deployment_version', 'endpoint', 'request_model',
                  'api_mode', 'credential_env', 'reasoning', 'sampling', 'max_tokens',
                  'max_context_tokens', 'timeout_seconds', 'thinking', 'proposer_context')


def normalize(settings):
    result = deepcopy(settings)
    for key, value in (('deployment_version', None), ('api_mode', 'chat_completions'),
                       ('credential_env', None), ('reasoning', None), ('sampling', None),
                       ('max_tokens', None), ('max_context_tokens', None)):
        result.setdefault(key, value)
    if isinstance(result['sampling'], dict):
        for key in ('temperature', 'top_p', 'top_k'):
            result['sampling'].setdefault(key, None)
    if isinstance(result['reasoning'], dict):
        result['reasoning'].setdefault('summary', None)
    return result


def base_url(endpoint, api_mode):
    """Accept an SDK base URL or the full, matching API endpoint."""
    if not isinstance(endpoint, str) or any(c.isspace() or ord(c) < 32 for c in endpoint):
        raise ContractError('generation.endpoint must be an HTTP(S) URL without whitespace')
    try:
        parsed = urlsplit(endpoint)
        port = parsed.port
    except ValueError as exc:
        raise ContractError('Invalid generation.endpoint URL') from exc
    if (parsed.scheme not in {'http', 'https'} or not parsed.hostname
            or parsed.username is not None or parsed.password is not None
            or parsed.query or parsed.fragment or (port is not None and port <= 0)):
        raise ContractError('generation.endpoint must not contain credentials, query parameters or fragments')
    path = parsed.path.rstrip('/')
    suffix = '/responses' if api_mode == 'responses' else '/chat/completions'
    other = '/chat/completions' if api_mode == 'responses' else '/responses'
    if path.endswith(other):
        raise ContractError('generation.endpoint conflicts with api_mode')
    if path.endswith(suffix):
        path = path[:-len(suffix)]
    return urlunsplit((parsed.scheme, parsed.netloc, path, '', ''))


def validate(settings):
    settings = normalize(settings)
    mode = settings['api_mode']
    base_url(settings['endpoint'], mode)
    thinking = settings.get('thinking')
    if thinking is not None:
        if type(thinking) is not bool or mode != 'chat_completions':
            raise ContractError('thinking requires a boolean and api_mode=chat_completions')
        if thinking and (settings.get('reasoning') or {}).get('effort') == 'none':
            raise ContractError('thinking=true conflicts with reasoning.effort=none')
    context = settings.get('max_context_tokens')
    if context is not None:
        if type(context) is not int or context <= 0:
            raise ContractError('generation.max_context_tokens must be a positive integer')
        completion = settings.get('max_tokens')
        if type(completion) is int and context <= completion:
            raise ContractError('generation.max_context_tokens must exceed max_tokens')
        if mode != 'chat_completions':
            raise ContractError('Teacher context compression requires api_mode=chat_completions')
    reasoning = settings['reasoning']
    sampling = settings['sampling'] or {}
    if mode == 'responses':
        if sampling.get('top_k') is not None:
            raise ContractError('Responses does not support sampling.top_k; omit sampling for reasoning models')
        if any(v is not None for v in sampling.values()) and (reasoning is None or reasoning['effort'] != 'none'):
            raise ContractError('Responses reasoning requires sampling=null (or effort=none on a compatible model)')
    elif reasoning and reasoning.get('summary') is not None:
        raise ContractError('reasoning.summary requires api_mode=responses')
    if settings['request_model'] == 'gpt-6.1-sol':
        if mode != 'responses':
            raise ContractError('gpt-6.1-sol tool calling requires api_mode=responses')
        if reasoning and reasoning['effort'] in {'none', 'minimal'}:
            raise ContractError('gpt-6.1-sol does not support none/minimal reasoning')


def matching_teacher(left, right):
    left, right = normalize(left), normalize(right)
    for field in TEACHER_FIELDS:
        if left.get(field) != right.get(field):
            raise ContractError('Conflicting generation setting: ' + field)
