"""Fixed TaskPilot episode loop, hosted by the existing Hermes HTTP server.

Hermes owns tool schemas, parsing, execution, containers and export/cleanup.
Only the already-approved termination/budget semantics are supplied here.
Run against an isolated Hermes source snapshot, never monkeypatch a live server.
"""

import os
import time


def episode(hermes, prompt_index, task, config):
    h = hermes
    task_id = task["task_id"]
    environment_id = task.get("rollout_id", task_id)
    toolsets = h.sample_toolsets_from_distribution(config["distribution"])
    tools = h.get_tool_definitions(enabled_toolsets=toolsets, quiet_mode=True)
    names = [t["function"]["name"] for t in tools]
    system = h._merge_prompts(config.get("system_prompt") or "You are Hermes Agent.", config.get("ephemeral_system_prompt"))
    system = h._merge_preloaded_skills_into_system_prompt(system, config, task_id)
    system = h._merge_prompts(system, h._trajectory_protocol_message())
    messages = [{"role": "system", "content": system}, {"role": "user", "content": task["prompt"]}]
    trajectory = [{"from": "system", "value": system}, {"from": "human", "value": task["prompt"]}]
    metadata = h._build_prompt_metadata(task, prompt_index, config["model"])
    metadata.update(environment_task_id=environment_id, reward_mode="none", tools=tools)
    usage = h._new_policy_usage()
    metadata["policy_usage"] = usage
    stats, calls, completed, reason, error = {}, 0, False, "max_turns", None
    deadline = time.monotonic() + config["max_time_seconds"]
    client = h._openai_client(config)
    client.max_retries = 0
    h._register_task_environment(task, environment_id)
    try:
        for _ in range(config["max_turns"]):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                reason = "max_time"
                break
            args = dict(model=config["model"], messages=messages, tools=tools, tool_choice="auto",
                        max_tokens=config["max_tokens"], temperature=config["temperature"], top_p=config["top_p"],
                        timeout=min(config["request_timeout"], remaining))
            started = time.monotonic()
            response = client.chat.completions.create(**args) # Request the next model response.
            calls += 1
            h._record_policy_usage(usage, response, time.monotonic()-started)
            choice = response.choices[0]
            text, raw, reasoning = h._render_assistant_message_text(choice.message)
            native = h._normalize_openai_tool_calls(getattr(choice.message, "tool_calls", None))
            parsed = native or h._parse_tool_calls(text)
            trajectory.append({"from": "gpt", "value": text})
            payload = dict(role="assistant", content=text)
            if native:
                payload["tool_calls"] = h._serialize_openai_tool_calls(native)
            messages.append(payload)
            metadata["last_model_response"] = dict(content=raw, reasoning_content=reasoning,
                                                   rendered_content=text, finish_reason=choice.finish_reason)
            if time.monotonic() >= deadline:
                reason = "max_time"
                break
            if choice.finish_reason == "length":
                # The molt session clamps generation to the remaining context.
                tokens = getattr(response, "usage", None)
                reason = "max_context" if tokens and tokens.total_tokens >= config["max_context_tokens"] else "max_tokens"
                break
            malformed = any(c.get("parse_error") or c.get("name") == "__invalid_tool_call__" for c in parsed)
            if not parsed and ("<tool_call" in text.lower() or "<function=" in text.lower()):
                malformed = True
            if malformed:
                reason, error = "protocol_failure", "malformed_tool_call"
                break
            if not parsed:
                reason, completed = "final", True
                break
            responses, tool_messages, _ = h._execute_tool_calls(
                parsed, enabled_tool_names=names, task_id=environment_id, tool_stats=stats,
                max_tool_response_length=config.get("max_tool_response_length"),
                tool_response_truncate_side=config.get("tool_response_truncate_side", "middle"))
            tool_text = "\n".join(responses)
            trajectory.append({"from": "tool", "value": tool_text})
            if native:
                messages.extend(tool_messages)
            else:
                messages.append({"role": "user", "content": tool_text})
    except Exception as exc:
        # An API timeout is a known episode budget exit only once its deadline passed.
        reason = "max_time" if time.monotonic() >= deadline else "infra_error"
        error = f"{type(exc).__name__}: {exc}"
    finally:
        try:
            metadata["patch_export"] = h._run_patch_export(task["patch_export"], environment_id,
                                                         config["command_timeout"], cwd=task["cwd"])
        except Exception as exc:
            metadata["patch_export"] = dict(status="infra_error", error=str(exc))
        finally:
            h._cleanup_task_environment(environment_id)
            client.close()
    metadata["end_reason"] = reason
    metadata["messages"] = messages
    return h._rollout_result(success=reason != "infra_error", end_reason=reason, prompt_index=prompt_index,
                            task_id=task_id, trajectory=trajectory, completed=completed, partial=not completed,
                            api_calls=calls, toolsets_used=toolsets, tool_stats=stats, metadata=metadata,
                            runner="xml_tool_call", reward=None, score=None, error=error)


def install(hermes):
    """Install once in a dedicated process; expose no termination-policy switches."""
    original = hermes._build_config

    def resolve(payload):
        config = original(payload)
        for name in ("max_time_seconds", "max_context_tokens"):
            value = payload.get(name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be an explicit positive integer")
            config[name] = value
        if config["runner"] != "xml_tool_call" or config["reward_mode"] != "none":
            raise ValueError("TaskPilot uses the fixed xml_tool_call loop and external grading")
        return config

    hermes._build_config = resolve
    hermes._run_xml_tool_rollout = lambda index, task, config: episode(hermes, index, task, config)
    from taskpilot.adapters.task_images import install as install_images
    install_images(hermes)


def serve():
    # The native Hermes reaper uses this env override. Set it before importing
    # Hermes and loading tools; model API waits do not refresh tool activity.
    os.environ.setdefault("TERMINAL_LIFETIME_SECONDS", "7200")
    import trajectory_server
    install(trajectory_server)
    trajectory_server.main()


if __name__ == "__main__":
    serve()
