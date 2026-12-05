"""Hermes integration tests; run through its scripts/run_tests.sh wrapper."""

from pathlib import Path
import sys
from types import SimpleNamespace as NS

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
hermes = pytest.importorskip("trajectory_server")
from taskpilot.adapters.hermes_server import episode


@pytest.mark.parametrize("responses,expected,commands", [
    (["finished"], "final", []),
    ([""], "final", []),
    (["<tool_call>broken</tool_call>"], "protocol_failure", []),
    (["<tool_call>unterminated"], "protocol_failure", []),
    (["<tool_call>{\"name\":\"terminal\",\"arguments\":{\"command\":\"one\"}}</tool_call>\n"
      "<tool_call>{\"name\":\"terminal\",\"arguments\":{\"command\":\"two\"}}</tool_call>", "done"], "final", ["one", "two"]),
])
def test_fixed_termination_and_order(monkeypatch, responses, expected, commands):
    executed, api, cleaned = [], [], []
    replies = iter(responses)

    def create(**kwargs):
        api.append(kwargs)
        return NS(choices=[NS(message=NS(content=next(replies), tool_calls=None), finish_reason="stop")], usage=None)

    client = NS(chat=NS(completions=NS(create=create)), close=lambda: None)
    monkeypatch.setattr(hermes, "_openai_client", lambda config: client)
    monkeypatch.setattr(hermes, "_register_task_environment", lambda *args: None)
    monkeypatch.setattr(hermes, "_cleanup_task_environment", lambda identity: cleaned.append(identity))
    monkeypatch.setattr(hermes, "_record_policy_usage", lambda *args: None)
    monkeypatch.setattr(hermes, "_run_patch_export", lambda *args, **kwargs: dict(passed=True, status="pass", output="{}"))
    monkeypatch.setattr(hermes, "get_tool_definitions", lambda **kwargs: [dict(type="function", function=dict(name="terminal", parameters=dict(type="object")))])

    def handle(name, arguments, **kwargs):
        executed.append(arguments["command"])
        return '{"success":true,"output":"ok"}'
    monkeypatch.setattr(hermes, "handle_function_call", handle)
    config = hermes._build_config(dict(model="policy", distribution="terminal_only", reward_mode="none", max_turns=4,
                                     max_tokens=128, temperature=1, top_p=1, request_timeout=60, command_timeout=30))
    config.update(max_time_seconds=60, max_context_tokens=1024)
    task = dict(task_id="attempt-test", prompt="manual task", cwd="/testbed", patch_export=dict(command="export"))
    result = episode(hermes, 0, task, config)
    assert result["end_reason"] == expected
    assert executed == commands
    assert cleaned == ["attempt-test"]
    assert all(r["tool_choice"] == "auto" for r in api)
    # No fabricated repair/user message is injected into the conversation.
    assert len([r for r in result["conversations"] if r["from"] == "human"]) == 1
    assert result["metadata"]["patch_export"]["passed"]


def test_solver_entry_sets_native_idle_lifetime_before_server_start(monkeypatch):
    import os
    import sys
    from types import ModuleType
    from taskpilot.adapters.hermes_server import serve

    monkeypatch.setattr(os, 'environ', os.environ.copy())
    monkeypatch.delenv('TERMINAL_LIFETIME_SECONDS', raising=False)
    server = ModuleType('trajectory_server')
    server._build_config = lambda payload: payload
    seen = []
    server.main = lambda: seen.append(os.environ['TERMINAL_LIFETIME_SECONDS'])
    monkeypatch.setitem(sys.modules, 'trajectory_server', server)
    serve()
    assert seen == ['7200']
