"""Exercise solver history and budget exits without Hermes, models or Docker."""

from copy import deepcopy
from types import SimpleNamespace as NS

import pytest

from taskpilot.adapters.hermes_server import episode


def solver(responses, tool_outputs):
    requests, cleaned = [], []
    replies = iter(responses)
    outputs = iter(tool_outputs)

    def create(**kwargs):
        requests.append(deepcopy(kwargs))
        return next(replies)

    def execute(calls, **kwargs):
        output = next(outputs)
        messages = [dict(role='tool', content=output, tool_call_id=calls[0]['id'])]
        return [output], messages, None

    client = NS(chat=NS(completions=NS(create=create)), close=lambda: None)
    hermes = NS(
        sample_toolsets_from_distribution=lambda distribution: ['terminal'],
        get_tool_definitions=lambda **kwargs: [dict(type='function', function=dict(name='terminal'))],
        _merge_prompts=lambda a, b: a + ('\n' + b if b else ''),
        _merge_preloaded_skills_into_system_prompt=lambda system, *args: system,
        _trajectory_protocol_message=lambda: 'protocol',
        _build_prompt_metadata=lambda *args: {},
        _new_policy_usage=lambda: {},
        _openai_client=lambda config: client,
        _register_task_environment=lambda *args: None,
        _record_policy_usage=lambda *args: None,
        _render_assistant_message_text=lambda message: (message.content, message.content, None),
        _normalize_openai_tool_calls=lambda calls: calls or [],
        _serialize_openai_tool_calls=lambda calls: calls,
        _parse_tool_calls=lambda text: [dict(id=text)] if text.startswith('xml-call-') else [],
        _execute_tool_calls=execute,
        _run_patch_export=lambda *args, **kwargs: dict(passed=True),
        _cleanup_task_environment=lambda identity: cleaned.append(identity),
        _rollout_result=lambda **kwargs: kwargs,
    )
    return hermes, requests, cleaned


def response(text, calls=None, *, finish='stop', total_tokens=None):
    return NS(choices=[NS(message=NS(content=text, tool_calls=calls), finish_reason=finish)],
              usage=NS(total_tokens=total_tokens) if total_tokens is not None else None)


def config():
    return dict(distribution='terminal_only', model='solver', max_turns=8,
                max_tokens=128, max_context_tokens=1024, max_time_seconds=60,
                request_timeout=60, command_timeout=30, temperature=1, top_p=1)


@pytest.mark.parametrize('native', [False, True], ids=['xml', 'native'])
def test_solver_preserves_long_prompt_and_all_prior_tool_turns(native):
    prompt = 'Full task requirement. ' * 2000
    outputs = [f'tool-{index}\n' + 'result ' * 4000 for index in range(6)]
    replies = []
    for index in range(6):
        calls = [dict(id=f'call-{index}', type='function',
                      function=dict(name='terminal', arguments='{}'))] if native else None
        replies.append(response(f'xml-call-{index}', calls))
    replies.append(response('done'))
    hermes, requests, cleaned = solver(replies, outputs)
    task = dict(task_id='attempt', prompt=prompt, cwd='/testbed', patch_export={})

    result = episode(hermes, 0, task, config())

    assert result['end_reason'] == 'final' and result['completed']
    assert cleaned == ['attempt'] and len(requests) == 7
    for index, request in enumerate(requests):
        messages = request['messages']
        assert len(messages) == 2 + index * 2
        assert messages[1] == dict(role='user', content=prompt)
        for previous in range(index):
            assert messages[2 + previous * 2]['content'] == f'xml-call-{previous}'
            assert messages[3 + previous * 2]['content'] == outputs[previous]
        assert request['max_tokens'] == 128
    assert result['metadata']['messages'][1]['content'] == prompt


@pytest.mark.parametrize('tokens,reason', [(None, 'max_tokens'), (1024, 'max_context')])
def test_solver_retains_length_budget_termination(tokens, reason):
    hermes, requests, cleaned = solver([response('partial', finish='length', total_tokens=tokens)], [])
    task = dict(task_id='attempt', prompt='long task ' * 2000, cwd='/testbed', patch_export={})

    result = episode(hermes, 0, task, config())

    assert result['end_reason'] == reason and result['partial']
    assert result['metadata']['patch_export']['passed']
    assert requests[0]['messages'][1]['content'] == task['prompt']
    assert cleaned == ['attempt']
