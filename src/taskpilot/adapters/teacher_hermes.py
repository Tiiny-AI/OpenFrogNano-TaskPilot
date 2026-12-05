"""One provider-neutral Hermes author episode, shared by initial/refine."""

from taskpilot.async_io import run_blocking
import base64
import hashlib
import json
from pathlib import Path
import re
import shlex
import urllib.request

from taskpilot.contracts import ContractError
from taskpilot.generation import exporter


def author_parameters(environment, inventory, author, *, artifact_submission=None):
    parameters = dict(cwd=environment["cwd"], base_commit=environment["base_commit"],
        artifact_directory="/taskpilot-output", existing_test_ids=inventory["tests"],
        collect_all_hidden_tests=True,
        **{k: author[k] for k in ("allowed_implementation_roots", "allowed_new_hidden_test_pattern",
                                  "allowed_categories")})
    if artifact_submission is not None:
        parameters['artifact_submission'] = artifact_submission
    return parameters


def export_request(parameters, *, source_path=None):
    """Keep code and inventories out of argv, including Docker's bash wrapper."""
    source = Path(source_path or exporter.__file__).read_bytes()
    if parameters.get('artifact_submission') is not None:
        from taskpilot.generation import next_protocol
        next_protocol._spec(parameters['artifact_submission'])
        parameters = dict(parameters, next_protocol_source=Path(next_protocol.__file__).read_text())
    program = ("import base64,json,sys; p=json.load(sys.stdin); "
               "sys.argv=['taskpilot-exporter',json.dumps(p['parameters'])]; "
               "exec(compile(base64.b64decode(p['source_b64'],validate=True),"
               "'<taskpilot-exporter>','exec'),{'__name__':'__main__'})")
    # Infrastructure collection must not inherit a project's Python 2 alias.
    interpreter = 'python3 -I -c ' if parameters.get('artifact_submission') is not None else 'python -c '
    return dict(command=interpreter + shlex.quote(program), stdin_data=json.dumps(dict(
        source_b64=base64.b64encode(source).decode("ascii"), parameters=parameters), allow_nan=False))


def render_prompt(prompt, environment, inventory, author, seed=None, *, proposer_context=None, assignment=None):
    visible = dict(repository=environment["repository"], base_commit=environment["base_commit"], cwd=environment["cwd"],
        initialization=environment["initialization"], test_runner=environment["test_runner"], existing_test_ids=inventory["tests"],
        allowed_implementation_roots=author["allowed_implementation_roots"],
        allowed_new_hidden_test_pattern=Path(author["allowed_new_hidden_test_pattern"]).name,
        artifact_directory="/taskpilot-output", allowed_categories=author["allowed_categories"])
    request = ("Create one original, useful task in an allowed category. Choose the behavior after inspecting the repository. "
               "Keep temporary diagnostic files outside the repository. Hidden tests must collect successfully on the original "
               "snapshot: import existing modules, and access newly added symbols inside test functions. Do not encode baseline "
               "failure as an import/collection error. The caller automatically selects every registered P2P test. "
               "Do not include f2p_tests or p2p_tests in candidate.json or remove or weaken existing tests. "
               "Every test in every hidden file is collected and graded. Independent validation runs baseline and gold to classify "
               "new failing tests as F2P and baseline-passing tests as additional P2P regressions; gold must pass all tests. "
               "New hidden tests may follow the project's repository-relative test layout; "
               "the supplied hidden-test pattern applies only to filenames, not directories.")
    values = {"ENVIRONMENT_JSON": json.dumps(visible, ensure_ascii=False, indent=2), "CREATION_REQUEST": request}
    expected = set(re.findall(r"{{([A-Z_]+)}}", prompt["user_template"]))
    if expected != set(values):
        raise ContractError("Unsupported initial prompt placeholders")
    user = prompt["user_template"]
    for name, value in values.items():
        user = user.replace("{{" + name + "}}", value)
    if re.search(r"{{[A-Z_]+}}", user):
        raise ContractError("Unresolved prompt placeholder")
    if seed is not None:
        from taskpilot.generation import seeds
        user += "\n\nSEED_TASK_JSON\n" + json.dumps(seeds.prompt_context(seed), ensure_ascii=False, indent=2)
    # Apply the executable output contract even when a run selects an older
    # authoring-style prompt. Test IDs are derived, never model-selected.
    system = re.sub(r'(?m)^- f2p_tests:.*\n', '', prompt['system'])
    system += ('\nPROGRAM-SELECTED TESTS\n'
               'Do not put f2p_tests or p2p_tests in candidate.json. Supply hidden_test_files and '
               'requirements_coverage with real test IDs. Every collected test from every hidden file participates. '
               'Independent validation executes baseline/gold: fail/pass becomes F2P, pass/pass becomes additional P2P. '
               'At least one F2P is required; all gold tests must explicitly pass. No skipped, xfailed, '
               'deselected, missing or uncollectable tests are accepted. Existing P2P is preserved.\n')
    if seed is not None:
        system += seeds.SEED_SYSTEM
    if proposer_context is not None:
        from taskpilot.generation.guidance import SYSTEM
        system += SYSTEM
        if proposer_context.get('format') == 'markdown':
            user += '\n\nPROPOSER_CONTEXT_METADATA_JSON\n' + json.dumps(
                {key: proposer_context[key] for key in ('sha256', 'solver')},
                ensure_ascii=False, indent=2, allow_nan=False)
            user += '\n\nPROPOSER_CONTEXT_MARKDOWN\n' + proposer_context['text']
        else:
            user += '\n\nPROPOSER_CONTEXT_JSON\n' + json.dumps(
                proposer_context, ensure_ascii=False, indent=2, allow_nan=False)
    if assignment is not None:
        from taskpilot.planning_runtime import AUTHOR_SYSTEM
        system += AUTHOR_SYSTEM
        user += '\n\nAUTHOR_ASSIGNMENT_JSON\n' + json.dumps(assignment, ensure_ascii=False, indent=2)
        kind = assignment.get('kind')
        if kind:
            instruction = (assignment.get('kind_instruction') or '').strip()
            system += ('\n\nTASK KIND\nThis task must be authored as category ' + json.dumps(kind) +
                       '. The candidate category must equal that value; do not choose another category.' +
                       (' ' + instruction if instruction else '') + '\n')
    return dict(prompt_version=prompt["prompt_version"], system=system, user=user)


def payload(config, environment, inventory, prompt, task_id, *, artifact_submission=None):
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
        patch_export=export_request(author_parameters(environment, inventory, author,
                                                    artifact_submission=artifact_submission)))
    body = dict(runner="openai_tool_call", task_contract="on_policy", reward_mode="none", distribution="terminal_only",
        terminal_env="docker", model=gen["request_model"], api_mode=gen['api_mode'],
        model_base_url=base_url(gen['endpoint'], gen['api_mode']),
        model_trust_env=False, system_prompt=prompt["system"], visible_reasoning=False,
        max_turns=gen["max_turns"], max_tokens=gen["max_tokens"], max_total_tokens=gen["max_total_tokens"],
        max_context_tokens=gen.get("max_context_tokens"),
        max_time_seconds=gen["max_time_seconds"], request_timeout=gen["timeout_seconds"],
        command_timeout=author["command_timeout_seconds"], tool_call_timeout=author["tool_timeout_seconds"],
        num_workers=1, tasks=[task])
    if artifact_submission is not None:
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
