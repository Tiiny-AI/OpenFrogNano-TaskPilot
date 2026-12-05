"""End-to-end generation/validation inflight window. No failed-call recovery."""

import asyncio
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

from taskpilot.adapters.teacher_hermes import payload, render_prompt, send
from taskpilot.async_io import run_blocking
from taskpilot.contracts import ContractError
from taskpilot.generation.bundle import build_bundle, decode_export
from taskpilot.generation.config import load_config
from taskpilot.generation import guidance
from taskpilot.generation.source_check import SourceChecks, SourceCheckFailure
from taskpilot.generation.environments import encoded, write
from taskpilot.generation.final import exported_result
from taskpilot.adapters.task_images import ImageTasks, release_task_images
from taskpilot.generation.layout import candidate as next_candidate, grader_scope
from taskpilot.config import teacher_episode_limit
from taskpilot.generation.admission import TeacherAdmission


def prepare(config_path, output):
    config, environment, inventory, prompt = load_config(config_path)
    if environment is None:
        raise ContractError('独立生成入口需要 environment_ref；环境池配置请使用完整管线入口')
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    write(output, "effective-config.json", encoded(config))
    write(output, "environment.json", encoded(environment))
    write(output, "inventory.json", encoded(inventory))
    write(output, "initial-prompt.json", encoded(prompt))
    guidance.freeze(config['generation'], output)
    prepared = dict(prepared_version=2, config_sha256=hashlib.sha256(encoded(config)).hexdigest(),
                    grader_resource_scopes=[grader_scope(output, config['run_id'], 'taskpilot_generation')])
    write(output, "prepared.json", encoded(prepared))
    return prepared


async def run(config_path, output, *, transport=send, validator=None, policy=None, target_task_count=None, images=None,
              stop_event=None):
    config, environment, inventory, prompt = load_config(config_path)
    if environment is None:
        raise ContractError('独立生成入口需要 environment_ref；环境池配置请使用完整管线入口')
    images = images if images is not None else ImageTasks([config['generation']['hermes_endpoint']])
    output = Path(output).resolve(strict=True)
    prepared = json.loads((output / "prepared.json").read_text())
    if prepared.get('prepared_version') != 2 or prepared["config_sha256"] != hashlib.sha256(encoded(config)).hexdigest():
        raise ContractError("Prepared run configuration changed")
    # A started run cannot be dispatched again, including after uncertain failure.
    write(output, "started.json", encoded(dict(started_unix=time.time())))
    if validator is None:
        from swe_grader.client import GraderClient
        from taskpilot.adapters.http_grader import HTTPGrader
        from taskpilot.validation.executable import ExecutableValidator

        async def validator(folder, task_path):
            v = config["validation"]
            client = GraderClient(v["endpoint"], wait_timeout_s=v["timeout_seconds"] * 2 + 300)
            grader = HTTPGrader(folder / "bundle", task_path, client, folder / "http",
                dict(timeout_s=v["timeout_seconds"], cpus=v["cpus"], memory_mb=v["memory_mb"]))
            return await run_blocking(ExecutableValidator(grader).validate_sync)

    proposer_context = await run_blocking(guidance.freeze, config['generation'], output)
    rendered = render_prompt(prompt, environment, inventory, config["author_environment"],
        proposer_context=proposer_context)
    validated, selected, outcomes, used = [], [], [], 0
    teacher_calls = 0
    started = time.monotonic()
    window = config["execution"]["max_inflight_tasks"]
    target = target_task_count if policy is not None else config["target_validated_tasks"]
    active, window_events = {}, []
    teacher_events = []
    teacher = TeacherAdmission(teacher_episode_limit(config['execution']), teacher_events, started=started)
    activities, peaks = Counter(), Counter()
    window_peak = 0
    source_checks = SourceChecks(output / 'source-checks', config['generation']['hermes_endpoint'],
        dict(timeout_s=config['validation']['timeout_seconds'], cpus=config['author_environment']['cpus'],
             memory_mb=config['author_environment']['memory_mib']))

    def enter(stage):
        activities[stage] += 1
        peaks[stage] = max(peaks[stage], activities[stage])

    async def chain(item):
        nonlocal teacher_calls
        # One future holds the same entry place through generation, validation,
        # and result persistence. Stage transitions never release it.
        folder = Path(item["folder"])
        timings, candidate = {}, None
        state, error = "discarded", None
        stage = "source_check"
        begin = time.monotonic()
        enter(stage)
        try:
            await images.retain(item['task_id'], environment['image_ref'])
            check_ref = await source_checks.ensure(environment, inventory)
            write(folder, 'source-check.json', encoded(check_ref))
            timings['source_check_seconds'] = time.monotonic() - begin
            activities[stage] -= 1
            stage, begin = 'teacher_queue', time.monotonic()
            enter(stage)
            body = payload(config, environment, inventory, rendered, item["task_id"])
            write(folder, "request.json", encoded(body))
            async def generate():
                nonlocal teacher_calls, call_started, stage, begin
                timings['teacher_queue_seconds'] = time.monotonic() - begin
                activities[stage] -= 1
                stage, begin = 'generation', time.monotonic()
                enter(stage)
                call_started = time.time()
                teacher_calls += 1
                return await transport(config, body, item["task_id"])
            call_started = None
            response = await teacher.run('initial', item['task_id'], 1, generate)
            write(folder, "trace.json", encoded(response))
            result = exported_result(response, item['task_id'])
            files = decode_export(result.get("metadata", {}))
            for name, raw in files.items():
                write(folder, "export/" + name, raw)
            call = dict(request_id=item["task_id"], started_unix=call_started, completed_unix=time.time(),
                        weave=result.get("metadata", {}).get("weave"))
            task_path = build_bundle(folder / "bundle", item["task_id"], environment, inventory, config, rendered, files, call)
            timings["generation_seconds"] = time.monotonic() - begin
            activities[stage] -= 1
            stage = "validation"
            begin = time.monotonic()
            enter(stage)
            # No intermediate queue, worker count or grading semaphore.
            timings["queue_wait_seconds"] = 0.0
            record, detail = await validator(folder, task_path)
            write(folder / "bundle", "validation/validation.json", encoded(record))
            write(folder, "validation-executions.json", encoded(detail))
            if record["valid"]:
                state = "validated"
                candidate = dict(task_id=folder.name, bundle_root=str(folder / "bundle"), task_path=task_path,
                                 manual_review_required=detail.get("manual_review_required", []))
                if policy is not None:
                    timings["validation_seconds"] = time.monotonic() - begin
                    activities[stage] -= 1
                    stage, begin = "policy", time.monotonic()
                    enter(stage)
                    decision = await policy(folder, task_path)
                    candidate["policy_check"] = decision
                    # This is a difficulty check, not dataset admission.
                    state = "policy_target_met" if decision["admission"] == "admitted" else decision["admission"]
            else:
                error = record["error"] or dict(kind="invalid_task", message="Task validation failed")
        except SourceCheckFailure as exc:
            error = exc.error
        except (ContractError, ValueError, UnicodeError) as exc:
            state = "discarded"
            error = dict(kind='budget_exhausted' if isinstance(exc, ContractError)
                         and str(exc) == 'Incomplete generator episode' else 'invalid_task', message=str(exc))
        except Exception as exc:
            state = "discarded"
            error = dict(kind="infra_error", message=f"{type(exc).__name__}: {exc}")
        finally:
            timings[stage + "_seconds"] = time.monotonic() - begin
            activities[stage] -= 1
            cleanup = await release_task_images(images, item['task_id'])
        outcome = dict(task_id=folder.name, state=state, timings=timings, error=error)
        if cleanup:
            outcome['image_cleanup'] = cleanup
        # A failed terminal write is fatal to admission, not a successful chain.
        # Persist before returning; only the coordinator commits global results.
        write(folder, "result.json", encoded(outcome))
        return outcome, candidate

    def event(action, task_id):
        window_events.append(dict(action=action, task_id=task_id, inflight=len(active),
                                  elapsed_seconds=time.monotonic() - started))

    fatal = []
    while True:
        while (not fatal and len(active) < window and len(selected) < target
               and not (stop_event is not None and stop_event.is_set())):
            used += 1
            item = next_candidate(output, config['run_id'], used)
            # Acquire the place BEFORE creating a chain; no waiting futures.
            active[item["task_id"]] = asyncio.create_task(chain(item))
            window_peak = max(window_peak, len(active))
            event("acquired", item["task_id"])
        if not active:
            break
        done, _ = await asyncio.wait(active.values(), return_when=asyncio.FIRST_COMPLETED)
        for task_id, future in list(active.items()):
            if future not in done:
                continue
            try:
                outcome, candidate = future.result()
                outcomes.append(outcome)
                if candidate is not None:
                    validated.append(candidate)
                    if policy is None or outcome["state"] == "policy_target_met":
                        selected.append(candidate)
            except Exception as exc:
                # Do not admit more chains after a terminal persistence failure.
                # Already admitted chains still drain; never redo external work.
                fatal.append(f"{task_id}: {type(exc).__name__}: {exc}")
            del active[task_id]
            event("released", task_id)
    write(output, "window-events.json", encoded(window_events))
    write(output, 'teacher-admission-events.json', encoded(teacher_events))
    elapsed = time.monotonic() - started
    reason = "terminal_persistence_failure" if fatal else "target_reached" if len(selected) >= target else "operator_stopped"
    summary = dict(run_id=config["run_id"], scope="stage3_validated_candidates_only" if policy is None else "stage3_policy_target_check_only", generation_calls=teacher_calls,
        target_validated_tasks=config["target_validated_tasks"], validated=validated[:target] if policy is None else validated,
        surplus=selected[target:], target_met=len(selected) >= target and not fatal, results=outcomes, elapsed_seconds=elapsed,
        window=dict(max_inflight_tasks=window, peak=window_peak, final_inflight=len(active)),
        stop_reason=reason, terminal_persistence_failures=fatal,
        concurrency_peaks=dict(peaks), validated_per_hour=len(validated) * 3600 / max(elapsed, .001),
        source_preflight=source_checks.summary(),
        teacher_admission=teacher.summary(),
        error_counts=dict(Counter(r["error"]["kind"] for r in outcomes if r["error"])),
        automatic_retries=0, automatic_fault_investigations=0, published=False)
    if policy is not None:
        summary.update(target_task_count=target, meets_target=selected[:target], admitted=False, refinement_calls=0)
    write(output, "summary.json", encoded(summary))
    if fatal:
        raise ContractError("终态证据保存失败；已关闭入口并排空，不重发：" + "; ".join(fatal))
    return summary
