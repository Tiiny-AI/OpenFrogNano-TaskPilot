"""One provider-neutral Hermes author episode, shared by initial/refine."""

from taskpilot.async_io import run_blocking
import base64
import json
from pathlib import Path
import shlex
import urllib.request

from taskpilot.generation import exporter


def author_parameters(environment, inventory, author, *, artifact_submission):
    parameters = dict(cwd=environment["cwd"], base_commit=environment["base_commit"],
        artifact_directory="/taskpilot-output", existing_test_ids=inventory["tests"],
        collect_all_hidden_tests=True,
        **{k: author[k] for k in ("allowed_implementation_roots", "allowed_new_hidden_test_pattern",
                                  "allowed_categories")})
    parameters['artifact_submission'] = artifact_submission
    return parameters


def export_request(parameters, *, source_path=None):
    """Keep code and inventories out of argv, including Docker's bash wrapper."""
    source = Path(source_path or exporter.__file__).read_bytes()
    from taskpilot.generation import next_protocol
    next_protocol._spec(parameters['artifact_submission'])
    parameters = dict(parameters, next_protocol_source=Path(next_protocol.__file__).read_text())
    program = ("import base64,json,sys; p=json.load(sys.stdin); "
               "sys.argv=['taskpilot-exporter',json.dumps(p['parameters'])]; "
               "exec(compile(base64.b64decode(p['source_b64'],validate=True),"
               "'<taskpilot-exporter>','exec'),{'__name__':'__main__'})")
    # Infrastructure collection must not inherit a project's Python 2 alias.
    return dict(command='python3 -I -c ' + shlex.quote(program), stdin_data=json.dumps(dict(
        source_b64=base64.b64encode(source).decode("ascii"), parameters=parameters), allow_nan=False))


def payload(config, environment, prompt, task_id, *, artifact_submission, patch_export):
    gen, author = config["generation"], config["author_environment"]
    from taskpilot.model_config import normalize, validate, base_url
    gen = normalize(gen)
    validate(gen)
    init = "\n".join(s["command"] for s in environment["initialization"])
    # Track the whitelist of issue/answer remnants removed during environment setup.
    bootstrap = "set -e\ncd -- " + shlex.quote(environment["cwd"]) + "\ngit reset --hard " + environment["base_commit"] + "\ngit clean -fd\n"
    # Some benchmark images also put the original issue at the filesystem root.
    bootstrap += "rm -f -- /issue.md issue.md solution.patch gold.patch test.patch\nmkdir -p /taskpilot-output\n" + init
    task = dict(task_id=task_id, rollout_id=task_id, environment_id=environment["environment_id"],
        docker_image=environment["image_ref"], base_commit=environment["base_commit"], cwd=environment["cwd"],
        docker_init_command=bootstrap, prompt=prompt["user"], preserve_image_home=True,
        container_cpu=author["cpus"], container_memory=author["memory_mib"],
        patch_export=patch_export)
    body = dict(runner="openai_tool_call", task_contract="on_policy", reward_mode="none", distribution="terminal_only",
        terminal_env="docker", model=gen["request_model"], api_mode=gen['api_mode'],
        model_base_url=base_url(gen['endpoint'], gen['api_mode']),
        model_trust_env=False, system_prompt=prompt["system"], visible_reasoning=False,
        max_turns=gen["max_turns"], max_tokens=gen["max_tokens"], max_total_tokens=gen["max_total_tokens"],
        max_context_tokens=gen.get("max_context_tokens"),
        max_time_seconds=gen["max_time_seconds"], request_timeout=gen["timeout_seconds"],
        command_timeout=author["command_timeout_seconds"], tool_call_timeout=author["tool_timeout_seconds"],
        num_workers=1, tasks=[task])
    body['artifact_submission'] = artifact_submission
    if gen['credential_env']:
        body['model_api_key_env'] = gen['credential_env']
    else:
        body['model_api_key'] = 'EMPTY'
    if gen['reasoning']:
        body['reasoning_effort'] = gen['reasoning']['effort']
        if gen['reasoning'].get('summary') is not None:
            body['reasoning_summary'] = gen['reasoning']['summary']
    if gen.get('thinking') is not None:
        body['thinking'] = gen['thinking']
    for key, value in (gen['sampling'] or {}).items():
        if value is not None:
            body[key] = -1 if key == 'top_k' and value == 0 else value
    return body


async def send(config, body, request_id):
    def post():
        url = config["generation"]["hermes_endpoint"].rstrip("/") + "/v1/trajectory_rollouts"
        request = urllib.request.Request(url, data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json", "X-Request-ID": request_id})
        # A client timeout discards this call; no subsequent status probe or resend.
        timeout = config["generation"]["max_time_seconds"] + config["author_environment"]["tool_timeout_seconds"] + 300
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(request, timeout=timeout) as response:
            raw = response.read()
        return json.loads(raw)
    return await run_blocking(post)
