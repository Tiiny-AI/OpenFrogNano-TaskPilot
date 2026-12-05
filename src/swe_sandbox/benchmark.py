"""Narrow, exact-match installation adaptation; test commands remain unchanged."""

import re
from .spec import PreparationError
from .post_patch import offline_post_patch_steps


def adapt_eval_script(script, spec):
    originals = spec.get('eval_install_steps', [])
    replacements = offline_post_patch_steps(spec['post_patch_steps'])
    result = script
    installed = False
    for command in originals:
        needle = '\n' + command + '\n'
        if result.count(needle) != 1:
            raise PreparationError('Frozen eval install step missing or ambiguous: ' + command)
        replacement = '\n'.join(replacements) if not installed else ''
        result = result.replace(needle, '\n' + replacement + '\n', 1)
        installed = True
    if replacements and not originals:
        raise PreparationError('Benchmark post-patch steps require explicit frozen eval install mapping')
    # Every original install must be explicitly mapped, even for a no-op replacement.
    remainder = result
    for command in replacements:
        remainder = remainder.replace('\n' + command + '\n', '\n', 1)
    # Inspect shell command positions, not quoted filenames in the official
    # test-patch heredoc (pytest tests legitimately contain "setup.py").
    if re.search(r'(?:^|[;&|])\s*(?:(?:python[\d.]*\s+-m\s+)?pip[\d.]*\s+install\b|'
                 r'python[\d.]*\s+setup\.py\b|git\s+(?:reset\s+--hard|clean)\b)', remainder, re.M):
        raise PreparationError('Unqualified install/build/reset in prepared benchmark eval script')
    return result


def prepared_benchmark_environment(image_ref, base, *, evaluation):
    import os
    from .consumer import descriptor, ready_environment
    from .workflow import find_item
    if evaluation and os.environ.get('SWE_SANDBOX_EVAL_CATALOG'):
        from .offline_eval import load_catalog, available_images, OfflineImageMissing
        document, entries = load_catalog()
        matches = [e for e in entries.values() if e['spec']['base_commit'] == base
                   and e['spec']['source_image_ref'].rsplit('@', 1)[-1] == image_ref.rsplit('@', 1)[-1]]
        if len(matches) != 1:
            raise PreparationError('Benchmark environment absent or ambiguous in offline catalog')
        entry = matches[0]
        present = available_images(document, {entry['key']: entry})
        if entry['key'] not in present:
            raise OfflineImageMissing('prepared_eval_image_missing: ' + entry['tag'])
        receipt = dict(status='READY', key=entry['key'], image_id=present[entry['key']], tag=entry['tag'])
        from .spec import session_script
        return receipt, session_script(entry['spec']), entry['spec']
    directory = os.environ.get('SWE_SANDBOX_WORKFLOW')
    if not directory:
        if not evaluation:
            from .offline_train import for_benchmark
            return for_benchmark(image_ref, base)
        return None
    target = os.environ.get('SWE_SANDBOX_EVAL_TARGET' if evaluation else 'SWE_SANDBOX_TRAIN_TARGET')
    item = find_item(directory, image_ref, base, target=target)
    return ready_environment(descriptor(directory, item), image_ref, base, item['spec']['cwd'])
