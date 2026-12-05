"""Offline HTML and machine-readable paired test-prompt comparisons."""
from collections import Counter
from html import escape
import json
from pathlib import Path

from . import test_evaluation as evaluation
from .resources import save
from .test_suite import read


def optional(path, default=None):
    return read(path) if path.exists() else default


def render(root):
    cfg = read(root / 'config.json')
    suite = read(root / 'suite.json')
    cases = []
    for sample in cfg['samples']:
        folder = root / 'samples' / sample['sample_id']
        gen = optional(folder / 'result.json', dict(status='pending'))
        rows = [read(p) for p in sorted((root / 'evaluations' / sample['sample_id']).glob('*/result.json'))]
        inventory = read(root / 'environments' / sample['environment_id'] / 'existing-tests.json')['tests']
        meta = optional(folder / 'tests.json', {})
        assessment = evaluation.analyze(inventory, meta.get('hidden_test_files', []), rows)
        cases.append(dict(sample, generation=gen, assessment=assessment))
    prompt_ids = [p['id'] for p in cfg['prompts']]
    valid_sets = {pid: {(c['environment_id'], c['repeat']) for c in cases
        if c['prompt_id'] == pid and c['assessment']['valid']} for pid in prompt_ids}
    common = set.intersection(*valid_sets.values()) if valid_sets else set()
    summaries = {}
    for pid in prompt_ids:
        selected = [c for c in cases if c['prompt_id'] == pid]
        candidates = [p for c in selected for p in c['assessment']['candidates']]
        bad = [p for p in candidates if p['comparable'] and p['label'] == 'known_bad']
        good = [p for p in candidates if p['comparable'] and p['label'] == 'known_good']
        summaries[pid] = dict(samples=len(selected),
            generation=dict(Counter(c['generation']['status'] for c in selected)),
            validation=dict(Counter(c['assessment']['validation'] for c in selected)),
            valid=len(valid_sets[pid]), f2p=sum(len(c['assessment']['f2p']) for c in selected),
            new_p2p=sum(len(c['assessment']['new_p2p']) for c in selected),
            known_bad_comparable=len(bad), known_bad_original_pass=sum(not p['fixed_failures'] for p in bad),
            incremental_detections=sum(p['incremental_detection'] for p in bad),
            known_good_comparable=len(good), known_good_original_pass=sum(not p['fixed_failures'] for p in good),
            false_rejections=sum(p['false_rejection'] for p in good),
            generation_seconds=sum(c['generation'].get('elapsed_seconds', 0) for c in selected))
    # Pair only identical task/repeat/candidate triples available in every variant.
    maps = {pid: {(c['environment_id'], c['repeat'], p['id']): p for c in cases if c['prompt_id'] == pid
        for p in c['assessment']['candidates'] if p['comparable']} for pid in prompt_ids}
    paired_keys = set.intersection(*(set(m) for m in maps.values())) if maps else set()
    paired = {pid: dict(candidates=len(paired_keys),
        known_bad_original_pass=sum(m[k]['label'] == 'known_bad' and not m[k]['fixed_failures'] for k in paired_keys),
        incremental_detections=sum(m[k]['incremental_detection'] for k in paired_keys),
        known_good_original_pass=sum(m[k]['label'] == 'known_good' and not m[k]['fixed_failures'] for k in paired_keys),
        false_rejections=sum(m[k]['false_rejection'] for k in paired_keys)) for pid, m in maps.items()}
    summary = dict(status=read(root / 'lifecycle.json')['status'], prompts=summaries,
        common_valid_task_repeats=len(common), paired_candidates=paired, cases=cases)
    save(root / 'summary.json', summary)
    esc = lambda x: escape(str(x), quote=True)
    parts = ['<!doctype html><meta charset="utf-8"><title>Tests prompt comparison</title>',
        '<style>body{font:15px system-ui;margin:24px}table{border-collapse:collapse;width:100%}'
        'td,th{border:1px solid #ddd;padding:10px;vertical-align:top}pre{white-space:pre-wrap;overflow-wrap:anywhere;'
        'max-height:600px;overflow:auto}td{min-width:280px}summary{cursor:pointer}a{margin-right:12px}</style>',
        '<h1>写测试 prompt 对照</h1><p>状态：' + esc(summary['status']) +
        '。共同 BASE/gold 合格题目×重复：' + str(len(common)) + '</p>',
        '<p>gold 不一致需要复核；无已审查候选补丁时，不能据此判断回归检出能力。'
        '新增检出仅统计 BASE/gold 合格、候选完整执行且原有 P2P 全通过的已知错误补丁。'
        '误拒仅统计同口径的已知正确补丁；收集错误、缺失、skip 和未知远端状态均不计命中。</p>',
        '<table><tr><th>Prompt</th><th>生成成功 / 总数</th><th>BASE/gold 合格</th>'
        '<th>新增检出 / 原有测试通过的已知错误补丁</th><th>新增误拒 / 原有测试通过的已知正确补丁</th></tr>']
    for pid, row in summaries.items():
        parts.append('<tr><td>' + esc(pid) + '</td><td>' +
            str(row['generation'].get('success', 0)) + '/' + str(row['samples']) + '</td><td>' + str(row['valid']) +
            '</td><td>' + str(row['incremental_detections']) + '/' + str(row['known_bad_original_pass']) +
            '</td><td>' + str(row['false_rejections']) + '/' + str(row['known_good_original_pass']) + '</td></tr>')
    parts.append('</table><details><summary>严格配对的候选补丁统计</summary><pre>' +
        esc(json.dumps(paired, ensure_ascii=False, indent=2)) + '</pre></details>')
    lookup = {(c['environment_id'], c['prompt_id'], c['repeat']): c for c in cases}
    for task in suite['tasks']:
        statement = (root / 'environments' / task['id'] / 'problem_statement.md').read_text()
        parts.append('<h2>' + esc(task['task_id']) + '</h2><details><summary>固定题面</summary><pre>' +
                     esc(statement) + '</pre></details><div style="overflow:auto"><table><tr>')
        parts.extend('<th>' + esc(pid) + '</th>' for pid in prompt_ids)
        parts.append('</tr><tr>')
        for pid in prompt_ids:
            parts.append('<td>')
            for key, case in lookup.items():
                if key[:2] != (task['id'], pid):
                    continue
                folder = root / 'samples' / case['sample_id']
                a = case['assessment']
                parts.append('<p>r' + str(case['repeat']) + ': ' + esc(case['generation']['status']) +
                    ' / ' + esc(a['validation']) + '; F2P ' + str(len(a['f2p'])) + '; 新 P2P ' +
                    str(len(a['new_p2p'])) + '; 原 P2P ' + str(len(a['fixed_p2p'])) + '</p>')
                for name in ('trace.json', 'result.json', 'tests.json', 'receipt.json'):
                    if (folder / name).exists():
                        parts.append('<a href="' + esc((folder / name).relative_to(root).as_posix()) + '">' + name + '</a>')
                patch = folder / 'hidden-tests.patch'
                if patch.exists():
                    parts.append('<details><summary>生成测试 patch</summary><pre>' + esc(patch.read_text()) + '</pre></details>')
                parts.append('<details><summary>验证与逐补丁检出详情</summary><pre>' +
                    esc(json.dumps(a, ensure_ascii=False, indent=2)) + '</pre></details>')
                for result_path in sorted((root / 'evaluations' / case['sample_id']).glob('*/result.json')):
                    parts.append('<a href="' + esc(result_path.relative_to(root).as_posix()) + '">' +
                        esc(result_path.parent.name) + ' 执行结果</a>')
            parts.append('</td>')
        parts.append('</tr></table></div>')
    (root / 'report.html').write_text('\n'.join(parts))
