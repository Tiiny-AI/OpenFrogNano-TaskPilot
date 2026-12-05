"""Offline A / concurrent direction B / global C planner, with immutable v2 graphs."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import threading
import time

from taskpilot import planning as core
from taskpilot.analysis.context import artifact_bytes, json_bytes, strict_json
from taskpilot.contracts.shapes import ContractError, _shape
from taskpilot.planning_contracts import DOCUMENTS
from taskpilot.planning_pools import build_pools, environment_summary
from taskpilot.planning_retrieval import retrieve_candidates

IMPLEMENTATION = 'offline-planner-v2'
A_INSTRUCTION = (
    'Stage A: infer reusable capability types from targets, profile and context, not environment '
    'convenience or outcome alone. Define includes/excludes and cite assigned target evidence. '
    'Account for each target exactly once in task_assignments or unknown_task_ids; unknowns block '
    'planning. Disclose sample limitations. Do not invent certainty or use one type per task.')
B_INSTRUCTION = (
    'Stage B: assess ONLY the supplied type against each supplied candidate environment. Return '
    'every environment_id exactly once. recommended means positive evidence of a suitable authoring '
    'surface; uncertain means insufficient or ambiguous metadata; incompatible requires explicit '
    'evidence of incompatibility with THIS type and permanently excludes it for this frozen plan. '
    'Missing keywords alone are NOT incompatibility. Lexical scores are hypotheses, not proof. '
    'Unknown readiness is not execution certification. Give concise evidence-based reasons. '
    'Do not output quotas, author briefs, new types, or new environments. No fixed recommendation count.')
C_INSTRUCTION = (
    'Stage C: allocate positive integer quotas summing exactly to target_selected and write an '
    'author_brief and rationale for every supplied type, exactly one direction per type. Preserve '
    'all types. Balance target distribution, current solver evidence, uncertainty and diversity; '
    'do not allocate simply in proportion to recommended environment counts. Zero recommendations '
    'is not a capability gap when exploration environments remain. Do not select or reclassify '
    'environments. coverage_gaps are advisory coverage risks, never a veto over the supplied pools. '
    'Report thin recommendations, repository concentration and unverified exploration as risks only. '
    'The host blocks a direction only if both pools are empty; do not demand certification of exploration. '
    'Keep author briefs adaptable to actual repository affordances; do not turn coverage risks into '
    'mandatory capabilities for every environment. Author briefs describe public observable '
    'behavior, not required tool calls, file counts, private modules or solver procedure. Keep '
    'requirements feasible across the direction; examples are optional. No human approval stage.')


def now():
    return datetime.now(timezone.utc).isoformat()


def check_reuse(config, inputs):
    reuse = config.get('taxonomy_reuse')
    if reuse is None:
        return None
    taxonomy, _ = core._read_ref(reuse['taxonomy_ref'], 'batch-taxonomy')
    previous, _ = core._read_ref(reuse['targets_ref'], 'planning-targets')
    def statements(targets):
        return {r['task_id']: r['statement'] for r in targets['tasks']}
    if statements(previous) != statements(inputs['targets']):
        raise ContractError('Taxonomy reuse requires identical public target identities and statements')
    core._taxonomy_links(taxonomy, previous)
    core._taxonomy_links(taxonomy, inputs['targets'])
    return taxonomy


def local_counter(config):
    """Lazy CPU-only local tokenizer; no model weights or network downloads."""
    path = config['token_budget']['tokenizer_path']
    if not Path(path).is_dir():
        raise ContractError('Local planner tokenizer directory is missing')
    try:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    except (ImportError, OSError, ValueError):
        raise ContractError('Cannot load local planner tokenizer; install planner extra and check tokenizer files') from None
    if not tokenizer.chat_template:
        raise ContractError('Planner tokenizer requires a chat template')
    lock = threading.Lock()
    def count(payload):
        # Serialize template/tokenizer access, while HTTP calls remain concurrent.
        with lock:
            kwargs = {}
            if 'reasoning_effort' in payload:
                kwargs['reasoning_effort'] = payload['reasoning_effort']
            return len(tokenizer.apply_chat_template(payload['messages'], tokenize=True,
                       add_generation_prompt=True, return_dict=False, **kwargs))
    return count


def decode_response(raw, root, stage, credential, kind):
    """Never persist unparseable wire bytes or transport exception strings."""
    if not isinstance(raw, bytes) or len(raw) > core.RESPONSE_BYTES:
        core._save(root, stage + '-response.raw', b'[INVALID OR OVERSIZE RESPONSE OMITTED]\n', raw=True)
        raise ContractError('Invalid planner response bytes')
    try:
        response = strict_json(raw, core.RESPONSE_BYTES)
        if not isinstance(response, dict):
            raise ContractError('Expected response object')
        safe = core._redact(response, credential)
        for choice in safe.get('choices', []):
            content = choice.get('message', {}).get('content')
            if isinstance(content, str):
                try:
                    inner = strict_json(content.encode(), core.DOCUMENT_BYTES)
                except ContractError:
                    if credential:
                        choice['message']['content'] = '[UNPARSEABLE CONTENT OMITTED]'
                else:
                    choice['message']['content'] = json_bytes(core._redact(inner, credential)).decode()
        core._save(root, stage + '-response.json', safe)
        choices = safe['choices']
        if not isinstance(choices, list) or len(choices) != 1:
            raise ContractError('Expected one choice')
        choice, message = choices[0], choices[0]['message']
        if (choice['finish_reason'] != 'stop' or message['role'] != 'assistant'
                or message.get('refusal') or not isinstance(message['content'], str)
                or any(k in message for k in ('tool_calls', 'function_call', 'function_calls', 'tools'))):
            raise ContractError('Tools, refusal or incomplete response')
        value = strict_json(message['content'].encode(), core.DOCUMENT_BYTES)
        if kind == 'direction-environment-review':
            # Raw lists may exceed 300 through repetition; validate every row,
            # then enforce the canonical bound after normalization.
            raw_schema = deepcopy(DOCUMENTS[kind])
            raw_schema['properties']['assessments'].pop('maxItems')
            _shape(value, raw_schema, kind + '-raw')
        else:
            core.check_planning_document(kind, value)
        usage = safe.get('usage', {})
        return value, usage if isinstance(usage, dict) else {}
    except (ContractError, KeyError, TypeError, ValueError, AttributeError):
        if not (root / (stage + '-response.json')).exists():
            core._save(root, stage + '-response.raw', b'[UNPARSEABLE RESPONSE OMITTED]\n', raw=True)
        raise ContractError('Invalid planner response, schema, tools or finish (no retry)') from None


def normalize_review(value, type_id, candidate_ids):
    """Normalize valid raw rows; preserve the wire response and all source reasons."""
    if value['type_id'] != type_id:
        raise ContractError('Stage B returned the wrong direction')
    allowed = set(candidate_ids)
    groups, dropped = {}, []
    for index, row in enumerate(value['assessments']):
        item = dict(index=index, assessment=deepcopy(row))
        if row['environment_id'] not in allowed:
            dropped.append(item)
        else:
            groups.setdefault(row['environment_id'], []).append(item)
    missing = sorted(allowed - groups.keys())
    normalized, duplicates, conflicts = [], [], []
    for env in sorted(allowed):
        rows = groups.get(env, [])
        decisions = {r['assessment']['decision'] for r in rows}
        if len(rows) > 1:
            duplicates.append(dict(environment_id=env, source_rows=rows,
                                   resolution='consistent_merge' if len(decisions) == 1 else 'exploration_only'))
        if not rows or len(decisions) > 1:
            if rows:
                conflicts.append(env)
            normalized.append(dict(environment_id=env, decision='uncertain',
                reason='Host fallback: ' + ('conflicting duplicate judgments' if rows else 'omitted by Stage B') +
                       '; retain in exploration, no recommendation or exclusion inferred.'))
        else:
            normalized.append(deepcopy(rows[0]['assessment']))
    audit = dict(type_id=type_id, raw_count=len(value['assessments']), normalized_count=len(normalized),
                 missing_environment_ids=missing, conflicting_environment_ids=conflicts,
                 duplicate_groups=duplicates, dropped_out_of_candidate_rows=dropped)
    value['assessments'] = normalized
    if missing or duplicates or dropped:
        note = (f'Host fallback: {len(missing)} omitted and {len(conflicts)} conflicting candidates retained in exploration; '
                f'{len(duplicates)-len(conflicts)} consistent duplicate groups merged; {len(dropped)} out-of-candidate rows discarded. '
                'Original model response and all duplicate reasons retained in normalization.json/model-response.json.')
        if len(value['limitations']) < 64:
            value['limitations'].append(note)
        else:
            value['limitations'][-1] += '\n' + note
    core.check_planning_document('direction-environment-review', value)
    return audit


def load_graph(manifest, *, include_observability=True):
    """Recompute pool membership from bound reviews; never trust stored pool lists alone."""
    inputs, _, _ = core._inputs(manifest['bindings'])
    config, _ = core._read_ref(manifest['config_ref'], 'batch-planning-config-v2')
    if ({k: config[k] for k in manifest['bindings']} != manifest['bindings']
            or config['target_selected'] != manifest['target_selected']):
        raise ContractError('Manifest config bindings differ')
    taxonomy, _ = core._read_ref(manifest['taxonomy_ref'], 'batch-taxonomy')
    core._taxonomy_links(taxonomy, inputs['targets'])
    reused = check_reuse(config, inputs)
    if reused is not None and reused != taxonomy:
        raise ContractError('Reused taxonomy changed')
    retrieval = strict_json(artifact_bytes(manifest['retrieval_ref'], core.DOCUMENT_BYTES), core.DOCUMENT_BYTES)
    expected = retrieve_candidates(taxonomy, inputs['profile'], inputs['catalog'],
                                   per_type=config.get('candidates_per_type', 300))
    if retrieval != expected:
        raise ContractError('Candidate retrieval differs from frozen inputs')
    reviews, _ = core._read_ref(manifest['reviews_ref'], 'batch-environment-reviews')
    pools, _ = core._read_ref(manifest['pools_ref'], 'batch-environment-pools')
    expected_pools = build_pools(inputs['profile'], inputs['catalog'], taxonomy, retrieval,
                                 reviews, config.get('sampling'))
    if pools != expected_pools:
        raise ContractError('Pool membership or probabilities differ from frozen reviews')
    plan, _ = core._read_ref(manifest['plan_ref'], 'batch-plan-v2')
    core._plan_links(plan, taxonomy, inputs['profile'], inputs['catalog'], manifest['target_selected'])
    summary = strict_json(artifact_bytes(manifest['summary_ref'], core.DOCUMENT_BYTES), core.DOCUMENT_BYTES)
    if summary != environment_summary(inputs['catalog'], taxonomy, reviews, pools):
        raise ContractError('Environment summary differs from frozen graph')
    if include_observability:
        for key in ('metrics_ref', 'report_ref'):
            artifact_bytes(manifest[key], core.DOCUMENT_BYTES)
    return dict(manifest=manifest, **inputs, taxonomy=taxonomy, plan=plan, pools=pools,
                reviews=reviews, environment_summary=summary)


def report(inputs, taxonomy, plan, reviews, summary, metrics):
    def cell(value):
        return str(value).replace('|', '\\|').replace('\n', ' ')
    types = {t['type_id']: t for t in taxonomy['types']}
    summaries = {r['type_id']: r for r in summary['directions']}
    assessed = {r['type_id']: r for r in reviews['reviews']}
    total = sum(d['quota'] for d in plan['directions'])
    lines = ['# 离线 Planner 结果', '', '**状态：程序校验通过；无需人工确认。TaskPilot 尚未启动。**', '',
        f"Checkpoint：{inputs['profile']['settings'].get('checkpoint', inputs['profile']['solver_id'])}", '',
        f"目标题 {len(inputs['targets']['tasks'])}；计划录取 {total} 题；{len(types)} 个方向；环境全集 {summary['catalog_size']}，兼容 {summary['eligible_count']}；"
        f"已识别独立仓库 {summary['repository_count']}（其他adapter未知不虚构）。", '',
        f"规划墙钟 {metrics['elapsed_seconds']:.3f} 秒；模型请求 {metrics['request_count']}；"
        f"B并发配置 {metrics['direction_concurrency']}，实际请求峰值 {metrics['peak_requests']}。", '',
        '| 方向 / ID | 目标样本 | 配额 | 占比 | 检索 | 推荐 | 探索 | 排除 | 优先池仓库 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for d in plan['directions']:
        t, r = types[d['type_id']], summaries[d['type_id']]
        lines.append(f"| {cell(t['name'])} / {cell(d['type_id'])} | {r['target_count']} | {d['quota']} | "
            f"{d['quota']/total:.1%} | {r['retrieved_count']} | {r['recommended_count']} | "
            f"{r['exploration_count']} | {r['excluded_count']} | {r['priority_repository_count']} |")
    lines += ['', '## 覆盖风险（模型告警，不阻断计划）', '',
              '以下为模型提出的风险，不等于该方向不可执行；双池均空及配额/引用错误仍由程序阻断。', '']
    lines += [f"- {cell(g['type_id'])}: {g['reason']}" for g in plan['coverage_gaps']] or ['- 模型未报告覆盖风险。']
    lines += ['', '## 初始条件抽样概率', '', '以下概率以已选定方向为条件；运行时blocked会触发重算。', '',
        '| 方向 | 单优先环境 | 优先池总量 | 探索池总量 | 单探索环境 | 上下界 / 降级 |',
        '|---|---:|---:|---:|---:|---|']
    for d in plan['directions']:
        p = summaries[d['type_id']]['probabilities']
        lines.append(f"| {cell(d['type_id'])} | {p['priority_environment_probability']:.4%} | "
            f"{p['priority_probability']:.2%} | {p['exploration_probability']:.2%} | "
            f"{p['exploration_environment_probability']:.4%} | {p['bound'] or p['fallback'] or '正常'} |")
    lines += ['', '## 配额分布', '', '```text']
    for d in plan['directions']:
        lines.append(f"{d['type_id']}: {'#' * max(1, round(40*d['quota']/total))} {d['quota']}")
    lines += ['```', '', '## 调用与耗时', '', '| 阶段 | 状态 | 秒 | 输入tokens（本地） | 服务usage |',
              '|---|---|---:|---:|---|']
    for stage, r in sorted(metrics['stages'].items()):
        lines.append(f"| {stage} | {r['status']} | {r['elapsed_seconds']:.3f} | {r.get('input_tokens', 0)} | "
                     f"{cell(json.dumps(r.get('usage', {}), ensure_ascii=False))} |")
    for d in plan['directions']:
        r = summaries[d['type_id']]
        lines += ['', f"## {types[d['type_id']]['name']} / {d['type_id']}", '',
                  '### 作者指令（原文）', '', d['author_brief'], '', '### 配额理由（原文）', '', d['rationale'], '',
                  '### 环境与限制', '', f"优先池仓库分布：{json.dumps(r['priority_repository_counts'], ensure_ascii=False)}", '',
                  *['- ' + x for x in r['limitations']]]
        for decision in ('recommended', 'incompatible'):
            examples = [a for a in assessed[d['type_id']]['assessments'] if a['decision'] == decision][:3]
            lines += ['', f'代表项：{decision}', '']
            lines += [f"- {a['environment_id']}: {a['reason']}" for a in examples] or ['- 无']
    lines += ['', '## 完整结果与局限', '',
        '[全部环境审阅及排除理由](environment-reviews.json) · [双池成员](environment-pools.json) · '
        '[机器计划](plan.json) · [指标](metrics.json)', '',
        '推荐不是环境执行认证；模型语义判断不是正确性证明；实际任务仍需验证、assigned-fit和校准。', '',
        *['- ' + x for x in taxonomy['limitations'] + plan['limitations']], '']
    return '\n'.join(lines).encode()


def run(config, config_raw, output, *, transport=None, token_counter=None):
    started, wall = now(), time.monotonic()
    bindings = {k: deepcopy(config[k]) for k in ('profile_ref', 'targets_ref', 'catalog_ref', 'context_ref')}
    inputs, raws, sources = core._inputs(bindings)
    taxonomy = check_reuse(config, inputs)
    credential = None
    env = config['planner']['credential_env']
    if env is not None:
        credential = os.environ.get(env)
        if not credential or any(ord(c) < 32 or ord(c) == 127 for c in credential):
            raise ContractError('Planner credential environment missing or invalid')
        if (any(credential.encode() in r for r in [config_raw, *raws.values(), *sources.values()])
                or any(core._redact(x, credential) != x for x in (config, inputs, taxonomy))):
            raise ContractError('Credential found in planner inputs; refusing persistence')
    tokenizer_started = time.monotonic()
    counter = token_counter or local_counter(config)
    tokenizer_seconds = time.monotonic() - tokenizer_started
    root = Path(output).absolute()
    root.mkdir(mode=0o700, exist_ok=False)
    artifacts, stages = {}, {}
    lock, stop = threading.Lock(), threading.Event()
    counts = dict(requests=0, active=0, peak=0)
    concurrency = 0

    def call(stage, instruction, data, kind, validate=None):
        if stop.is_set():
            raise ContractError('Planner stopped before dispatch')
        folder = root / stage
        folder.mkdir(mode=0o700, parents=True, exist_ok=False)
        begin, stamp = time.monotonic(), now()
        row = dict(started_at=stamp, status='failed', request_sent=False)
        active = False
        try:
            payload = core._request(config['planner'], instruction, data, kind)
            tokens = counter(payload)
            if type(tokens) is not int or tokens < 1:
                raise ContractError('Invalid tokenizer input count')
            row.update(input_tokens=tokens, output_budget=config['planner']['max_tokens'],
                       context_tokens=config['token_budget']['context_tokens'])
            core._save(folder, 'request.json', core._redact(payload, credential))
            if tokens + config['planner']['max_tokens'] > config['token_budget']['context_tokens']:
                raise ContractError('Planner request exceeds token context budget; no truncation')
            with lock:
                if stop.is_set():
                    raise ContractError('Planner stopped before dispatch')
                counts['requests'] += 1
                counts['active'] += 1
                counts['peak'] = max(counts['peak'], counts['active'])
                active = True
            row['request_sent'] = True
            try:
                raw = (transport or core.http_transport)(deepcopy(payload), deepcopy(config['planner']), credential)
            except Exception:
                raise ContractError('Planner transport failed (no retry)') from None
            finally:
                with lock:
                    counts['active'] -= 1
                    active = False
            value, usage = decode_response(raw, folder, 'model', credential, kind)
            if validate is not None:
                validate(value)
            core._save(folder, 'result.json', value)
            row.update(status='completed', usage=usage)
            return value
        except BaseException as exc:
            row['error'] = core._redact(str(exc) if isinstance(exc, ContractError) else type(exc).__name__, credential)
            stop.set()
            raise
        finally:
            row.update(finished_at=now(), elapsed_seconds=time.monotonic()-begin)
            with lock:
                if active:
                    counts['active'] -= 1
                stages[stage] = row
            core._save(folder, 'timing.json', row)

    def metrics():
        return dict(schema_version=1, started_at=started, finished_at=now(),
            elapsed_seconds=time.monotonic()-wall, tokenizer_load_seconds=tokenizer_seconds,
            request_count=counts['requests'],
            direction_concurrency=concurrency, peak_requests=counts['peak'],
            token_budget_verified=bool(stages) and all(
                r['status'] == 'skipped_no_candidates' or (r.get('input_tokens', 0) > 0
                    and r['input_tokens'] + config['planner']['max_tokens'] <= config['token_budget']['context_tokens'])
                for r in stages.values()),
            tokenizer_path=config['token_budget']['tokenizer_path'],
            stages=dict(sorted(stages.items())))

    try:
        artifacts['config_ref'] = core._save(root, 'config.json', config_raw, raw=True)
        for name, raw in raws.items():
            core._save(root, 'input-' + name + ('.txt' if name == 'context' else '.json'), raw, raw=True)
        for index, raw in enumerate(sources.values()):
            core._save(root, f'input-source-{index:04d}.bin', raw, raw=True)
        core._save(root, 'started.json', dict(started_at=started, bindings=bindings, no_retry=True, no_resume=True))
        if taxonomy is None:
            taxonomy = call('stage-a', A_INSTRUCTION,
                dict(profile=inputs['profile'], targets=inputs['targets'], context_text=inputs['context_text']), 'batch-taxonomy',
                validate=lambda value: core._taxonomy_links(value, inputs['targets']))
        else:
            core._save(root, 'taxonomy-reuse.json', dict(**config['taxonomy_reuse'], model_calls=0,
                current_targets_ref=bindings['targets_ref'], statements_verified_equal=True))
        core._taxonomy_links(taxonomy, inputs['targets'])
        if len(taxonomy['types']) > config['target_selected']:
            raise ContractError('Target cannot give every type a positive quota')
        artifacts['taxonomy_ref'] = core._save(root, 'taxonomy.json', taxonomy)
        retrieval = retrieve_candidates(taxonomy, inputs['profile'], inputs['catalog'],
                                        per_type=config.get('candidates_per_type', 300))
        artifacts['retrieval_ref'] = core._save(root, 'candidate-retrieval.json', retrieval)
        types = sorted(taxonomy['types'], key=lambda t: t['type_id'])
        candidates = {r['type_id']: [c['environment_id'] for c in r['candidates']] for r in retrieval['by_type']}
        catalog = {e['environment_id']: e for e in inputs['catalog']['environments']}
        concurrency = config.get('direction_concurrency', len(types))
        results = {}
        def review(t):
            ids = candidates[t['type_id']]
            if not ids:
                stage = 'stage-b/' + t['type_id']
                folder = root / stage
                folder.mkdir(mode=0o700, parents=True, exist_ok=False)
                value = dict(schema_version=1, type_id=t['type_id'], assessments=[], capability_summary=[],
                             limitations=['No positive lexical candidates; Stage B skipped, exploration remains available.'])
                stamp = now()
                row = dict(started_at=stamp, finished_at=stamp, elapsed_seconds=0.0,
                           status='skipped_no_candidates', request_sent=False)
                core._save(folder, 'result.json', value)
                core._save(folder, 'timing.json', row)
                with lock:
                    stages[stage] = row
                return value
            def validate(value):
                audit = normalize_review(value, t['type_id'], ids)
                folder = root / 'stage-b' / t['type_id']
                core._save(folder, 'normalization.json', audit)
                if audit['missing_environment_ids']:
                    core._save(folder, 'missing-assessments.json',
                        dict(type_id=t['type_id'], missing_environment_ids=audit['missing_environment_ids'],
                             policy='exploration_only', model_assessed_count=audit['raw_count']))
            value = call('stage-b/' + t['type_id'], B_INSTRUCTION,
                dict(task_type={k: v for k, v in t.items() if k != 'evidence_task_ids'},
                     candidates=[{k: v for k, v in catalog[e].items() if k != 'source_ref'} for e in ids]),
                'direction-environment-review', validate=validate)
            return value
        # Wait for already dispatched calls to retain evidence; cancel only queued work.
        with ThreadPoolExecutor(max_workers=concurrency) as executor:
            futures = {executor.submit(review, t): t['type_id'] for t in types}
            try:
                for future in as_completed(futures):
                    results[futures[future]] = future.result()
            except BaseException:
                stop.set()
                for future in futures:
                    future.cancel()
                raise
        reviews = dict(schema_version=1, reviews=[results[t['type_id']] for t in types])
        artifacts['reviews_ref'] = core._save(root, 'environment-reviews.json', reviews)
        pools = build_pools(inputs['profile'], inputs['catalog'], taxonomy, retrieval, reviews, config.get('sampling'))
        artifacts['pools_ref'] = core._save(root, 'environment-pools.json', pools)
        summary = environment_summary(inputs['catalog'], taxonomy, reviews, pools)
        artifacts['summary_ref'] = core._save(root, 'environment-review-summary.json', summary)
        plan = call('stage-c', C_INSTRUCTION, dict(profile=inputs['profile'],
            taxonomy_summary=dict(types=[{k: v for k, v in t.items() if k != 'evidence_task_ids'} for t in types],
                                  limitations=taxonomy['limitations']),
            target_count_by_type=dict(sorted(Counter(a['type_id'] for a in taxonomy['task_assignments']).items())),
            context_text=inputs['context_text'], environment_summary=summary,
            target_selected=config['target_selected']), 'batch-plan-v2',
            validate=lambda value: core._plan_links(value, taxonomy, inputs['profile'],
                                                     inputs['catalog'], config['target_selected']))
        plan['directions'].sort(key=lambda d: d['type_id'])
        artifacts['plan_ref'] = core._save(root, 'plan.json', plan)
        manifest = dict(schema_version=2, implementation=IMPLEMENTATION, bindings=bindings,
                        target_selected=config['target_selected'], **artifacts)
        # Include complete graph revalidation and tokenizer startup in the reported wall time.
        load_graph(manifest, include_observability=False)
        measure = metrics()
        artifacts['metrics_ref'] = core._save(root, 'metrics.json', measure)
        artifacts['report_ref'] = core._save(root, 'plan.md', report(inputs, taxonomy, plan, reviews, summary, measure), raw=True)
        manifest.update(artifacts)
        core.check_planning_document('batch-plan-manifest', manifest)
        for key in ('metrics_ref', 'report_ref'):
            artifact_bytes(manifest[key], core.DOCUMENT_BYTES)
        ref = core._save(root, 'manifest.json', manifest)
        return dict(status='completed', request_count=counts['requests'], no_retry=True, no_resume=True,
            token_budget_verified=True, manifest_ref=ref, report_path=artifacts['report_ref']['path'],
            target_selected=config['target_selected'], directions=len(types), elapsed_seconds=metrics()['elapsed_seconds'])
    except BaseException as exc:
        stop.set()
        if not (root / 'metrics.json').exists():
            core._save(root, 'metrics.json', metrics())
        # Only our bounded ContractError text is safe; arbitrary transport exceptions are sanitized above.
        reason = str(exc) if isinstance(exc, ContractError) else type(exc).__name__
        core._save(root, 'failure.json', dict(status='failed', reason=core._redact(reason, credential),
            request_count=counts['requests'], no_retry=True, no_resume=True, artifacts=artifacts))
        if (root / 'plan.md').exists():
            (root / 'plan.md').rename(root / 'uncommitted-plan.md')
        if not (root / 'plan.md').exists():
            core._save(root, 'plan.md', ('# Planner 未完成\n\n未生成正式manifest；请查看 failure.json 和各阶段记录。\n\n'
                                       + core._redact(reason, credential) + '\n').encode(), raw=True)
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise
        raise ContractError('Offline planner failed; inspect failure.json; no retry or resume') from None
