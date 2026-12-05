"""A dependency-free, file://-friendly comparison report, including failures."""
from collections import Counter
from html import escape
import json
from pathlib import Path

from .resources import save


def render(root):
    root = Path(root)
    config = json.loads((root / 'config.json').read_text())
    manifest = json.loads((root / 'environments/manifest.json').read_text())
    rows = []
    log = root / 'results.jsonl'
    if log.exists():
        rows = [json.loads(line) for line in log.read_text().splitlines() if line.strip()]
    lookup = {r['sample_id']: r for r in rows}
    rewriting = bool(config.get('rewrite_prompts'))
    rewrite_log = root / 'rewrite-results.jsonl'
    rewrite_rows = ([json.loads(line) for line in rewrite_log.read_text().splitlines() if line.strip()]
                   if rewrite_log.exists() else [])
    rewrite_lookup = {r['sample_id']: r for r in rewrite_rows}
    summaries = []
    for prompt in config['prompts']:
        done = [r for r in rows if r['prompt_id'] == prompt['id']]
        summaries.append(dict(prompt_id=prompt['id'], finished=len(done),
            statuses=dict(Counter(r['status'] for r in done)),
            word_counts=[r['word_count'] for r in done if r['status'] == 'success']))
    variants, rewrite_summaries = [], []
    for author in config['prompts']:
        for editor in config.get('rewrite_prompts', []):
            variants.append(dict(author_id=author['id'], rewrite_id=editor['id'],
                id=author['id'] + ' × ' + editor['id']))
            done = [r for r in rewrite_rows if r['prompt_id'] == author['id'] and r['rewrite_prompt_id'] == editor['id']]
            rewrite_summaries.append(dict(author_prompt_id=author['id'], rewrite_prompt_id=editor['id'],
                finished=len(done), statuses=dict(Counter(r['status'] for r in done)),
                word_counts=[r['word_count'] for r in done if r['status'] == 'success'],
                original_word_counts=[r['original_word_count'] for r in done if r['status'] == 'success']))
    if not rewriting:
        variants = [dict(author_id=p['id'], rewrite_id=None, id=p['id']) for p in config['prompts']]
    save(root / 'summary.json', dict(expected=len(config['samples']), finished=len(rows), prompts=summaries,
        rewrites=dict(expected=len(config.get('rewrite_samples', [])), finished=len(rewrite_rows), combinations=rewrite_summaries)))
    chunks = ['<!doctype html><html lang="zh"><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width,initial-scale=1">',
        '<title>TaskPilot prompt comparison</title><style>',
        'body{font:16px system-ui;margin:24px;background:#f5f6f8;color:#20252b}',
        '.grid{display:flex;gap:16px;overflow-x:auto;align-items:stretch;padding-bottom:16px}',
        'article{background:white;border:1px solid #ddd;border-radius:8px;padding:16px;min-width:360px;flex:1}',
        'article[hidden]{display:none}.controls{display:flex;gap:12px;flex-wrap:wrap;align-items:center;margin:16px 0}',
        '@media(max-width:800px){body.pair .grid{flex-direction:column}body.pair article{min-width:0}}',
        'pre{white-space:pre-wrap;overflow-wrap:anywhere;font:14px/1.6 ui-monospace,monospace}',
        'small{color:#555}details{margin-top:12px}a{color:#245aab}',
        '.blind .prompt-name{visibility:hidden}.error{color:#a22}',
        '</style><body><h1>TaskPilot 出题' + (' × 改写' if rewriting else '') + ' prompt 对照</h1>',
        f'<p>出题已记录 {len(rows)} / {len(config["samples"])}' +
        (f'；改写已记录 {len(rewrite_rows)} / {len(config["rewrite_samples"])}' if rewriting else '') +
        '（含失败和未派发）。刷新页面查看新结果；所有文本未经后处理。</p>',
        '<button onclick="document.body.classList.toggle(\'blind\')">隐藏 / 显示版本名</button>',
        ' <button onclick="location.reload()">刷新</button>',
        '<p>短题不自动代表好题。此报告不宣称可解性、测试正确性或训练收益已验证。</p>']
    options = ''.join(f'<option value="{n}">版本 {n}</option>' for n in range(1, len(variants) + 1))
    chunks.append('<div class="controls"><label>显示 <select id="view-mode"><option value="all">全部版本</option>'
        '<option value="pair">两版对照</option></select></label>'
        '<label>左侧 <select id="compare-left">' + options + '</select></label>'
        '<label>右侧 <select id="compare-right">' + options + '</select></label></div>')
    for name in ('config.json', 'lifecycle.json', 'summary.json', 'resources/cleanup.json'):
        if (root / name).exists():
            chunks.append(f'<a href="{name}">{name}</a> ')
    for env in manifest['environments']:
        chunks.append('<h2>' + escape(env['id'] + ' · ' + env['repository']) + '</h2>')
        chunks.append('<small>BASE ' + escape(env['base_commit']) + '</small><div class="grid">')
        for n, prompt in enumerate(variants, 1):
            chunks.append(f'<article data-version="{n}"><h3>版本 {n} <span class="prompt-name">{escape(prompt["id"])}</span></h3>')
            for repeat in range(1, config['repeats'] + 1):
                author_sid = f'{env["id"]}/{prompt["author_id"]}/r{repeat:02d}'
                sid = author_sid + ('/rewrites/' + prompt['rewrite_id'] if rewriting else '')
                row = (rewrite_lookup if rewriting else lookup).get(sid)
                chunks.append(f'<h4>样本 {repeat}</h4>')
                author_folder = root / 'samples' / author_sid
                if rewriting and (author_folder / 'problem_statement.md').exists():
                    original = (author_folder / 'problem_statement.md').read_text()
                    chunks.append('<details><summary>原始题面 · ' + str(len(original.split())) +
                        ' words</summary><pre>' + escape(original) + '</pre></details>')
                    chunks.append(f'<a href="samples/{author_sid}/problem_statement.md">原稿</a> ')
                if row is None:
                    chunks.append('<p>等待 / 执行中</p>')
                    continue
                chunks.append('<p>' + escape(row['status']) + ' · ' + str(round(row['elapsed_seconds'], 1)) + 's</p>')
                folder = root / 'samples' / sid
                if (folder / 'problem_statement.md').exists():
                    text = (folder / 'problem_statement.md').read_text()
                    chunks.append('<small>' + ('改写后 · ' if rewriting else '') +
                        str(row.get('word_count', 0)) + ' words（含代码与日志）</small><pre>' + escape(text) + '</pre>')
                if row.get('error'):
                    chunks.append('<pre class="error">' + escape(row['error']) + '</pre>')
                if (author_folder / 'issue.json').exists():
                    chunks.append('<details><summary>Author private metadata（未传给改写）</summary><pre>' +
                        escape((author_folder / 'issue.json').read_text()) + '</pre></details>')
                for name in ('trace.json', 'response.json', 'request.json', 'input.json', 'result.json', 'problem_statement.md'):
                    if (folder / name).exists():
                        chunks.append(f'<a href="samples/{sid}/{name}">{name}</a> ')
            chunks.append('</article>')
        chunks.append('</div>')
    chunks.append('''<script>
(() => {
  const mode = document.getElementById('view-mode');
  const left = document.getElementById('compare-left');
  const right = document.getElementById('compare-right');
  const params = new URLSearchParams(location.hash.slice(1));
  const restore = (control, value) => {
    if (Array.from(control.options).some(option => option.value === value)) control.value = value;
  };
  restore(mode, params.get('view'));
  restore(left, params.get('left'));
  restore(right, params.get('right') || (right.options.length > 1 ? '2' : '1'));
  function update(save) {
    const pair = mode.value === 'pair';
    document.body.classList.toggle('pair', pair);
    left.disabled = right.disabled = !pair;
    document.querySelectorAll('article[data-version]').forEach(article => {
      const version = article.dataset.version;
      article.hidden = pair && version !== left.value && version !== right.value;
      article.style.order = pair ? (version === left.value ? '0' : '1') : version;
    });
    if (save) {
      const hash = new URLSearchParams({view: mode.value, left: left.value, right: right.value});
      try { history.replaceState(null, '', '#' + hash.toString()); } catch (_) {}
    }
  }
  [mode, left, right].forEach(control => control.addEventListener('change', () => update(true)));
  update(false);
})();
</script></body></html>''')
    temp = root / 'report.html.tmp'
    temp.write_text('\n'.join(chunks))
    temp.replace(root / 'report.html')
