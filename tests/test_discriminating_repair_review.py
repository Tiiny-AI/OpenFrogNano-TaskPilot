"""Review report contracts and real local replay, without model or service calls."""
import hashlib
import json

import pytest

from taskpilot.generation import quality
from taskpilot.generation.bundle import build_bundle, decode_export
from taskpilot.generation.config import load_config
from taskpilot.generation.environments import encoded
from taskpilot.generation.exporter import collect
from test_generation import author, git, make_config
from test_quality import LocalClient
from test_quality_review import model_report, parse

BASE_SOURCE = 'def display(value, keep_case=False):\n    return value.lower()\n'
GOOD_SOURCE = 'def display(value, keep_case=False):\n    return value if keep_case else value.lower()\n'
EXAMPLE_ONLY = ('def display(value, keep_case=False):\n'
                '    return value if keep_case and value == "Ab" else value.lower()\n')
OVERBROAD = 'def display(value, keep_case=False):\n    return value\n'


@pytest.mark.parametrize('verdict,kind', [('clean', 'gold_error'), ('uncertain', 'gold_error'),
                                       ('defect', 'test_gap'), ('defect', 'gold_error'),
                                       ('defect', 'contradiction'), ('defect', 'requirement_drift')])
def test_existing_report_decisions_and_artifact_whitelist_are_unchanged(verdict, kind):
    report = model_report(verdict=verdict, kind=kind)
    source = b'def test_case():\n    assert True\n' if report.get('counterexample') else None
    canonical, files = parse(report, source)
    assert canonical['verdict'] == verdict
    assert set(files) <= {'review.json', 'counterexample.py'}
    assert set(report) <= {'schema_version', 'verdict', 'requirements', 'findings', 'counterexample'}


@pytest.fixture
def incomplete_bundle(author, tmp_path, request):
    repo, output, params = author
    git(repo, 'reset', '--hard', params['base_commit'])
    git(repo, 'clean', '-fd')
    (repo / 'lib/__init__.py').write_text(BASE_SOURCE)
    (repo / 'tests/test_existing.py').write_text('def test_existing():\n    from lib import display\n    assert display("OLD") == "old"\n')
    git(repo, 'add', '.')
    git(repo, '-c', 'user.name=Fixture', '-c', 'user.email=fixture@example.invalid', 'commit', '-qm', 'case behavior')
    params = dict(params, base_commit=git(repo, 'rev-parse', 'HEAD').decode().strip(),
                  collect_all_hidden_tests=True)
    (output / 'problem_statement.md').write_text('display(value, keep_case=True) preserves the case of any text. The default remains lowercase.\n')
    candidate = json.loads((output / 'candidate.json').read_text())
    candidate['hidden_test_files'] = ['tests/test_taskpilot_quality_new.py']
    candidate.pop('f2p_tests', None)
    candidate['requirements_coverage'] = [dict(requirement='Preserve case for any text and keep the lowercase default',
                                             tests=['tests/test_taskpilot_quality_new.py::test_new'])]
    (output / 'candidate.json').write_bytes(encoded(candidate))
    (repo / 'lib/__init__.py').write_text(getattr(request, 'param', GOOD_SOURCE))
    (repo / 'tests/test_taskpilot_quality_new.py').write_text('def test_new():\n    from lib import display\n    assert display("Ab", keep_case=True) == "Ab"\n')
    config, environment, inventory, _ = load_config(make_config(tmp_path, params))
    files = decode_export(dict(patch_export=dict(passed=True, output=json.dumps(collect(params)))))
    root = tmp_path / 'discriminating-bundle'
    path = build_bundle(root, 'discriminating-task', environment, inventory, config,
                        dict(prompt_version='fixture', system='system', user='user'), files, {})
    return dict(repo=repo, root=root, path=path, params=params)


def implementation_patch(bundle, source, name):
    (bundle['repo'] / 'lib/__init__.py').write_text(source)
    raw = git(bundle['repo'], 'diff', '--binary', '--', 'lib/__init__.py')
    path = bundle['root'] / (name + '.patch')
    path.write_bytes(raw)
    return dict(path=str(path), sha256=hashlib.sha256(raw).hexdigest())


def test_original_suite_can_miss_example_only_repair_but_catches_old_default(incomplete_bundle, tmp_path):
    x = incomplete_bundle
    client = LocalClient(x['repo'], x['root'], tmp_path)
    # Replay the exact original hidden source plus the unchanged fixed P2P.
    source = (x['repo'] / 'tests/test_taskpilot_quality_new.py').read_bytes()
    counter = dict(test_file='tests/test_taskpilot_quality_new.py', test_ids=[])
    receipts = {}
    for name, implementation in [('example-only', EXAMPLE_ONLY), ('broad', OVERBROAD)]:
        selected = dict(patch_ref=implementation_patch(x, implementation, name))
        receipts[name] = quality.replay(x['root'], x['path'], dict(counterexample=counter), source,
            x['root'] / 'quality-audits' / name, 'http://never-called.invalid',
            dict(timeout_s=10, cpus=1, memory_mb=512), selected=selected,
            client=client, regression=True)
    narrow, broad = receipts['example-only'], receipts['broad']
    assert narrow['observations'] == {'baseline': ['fail'], 'gold': ['pass'], 'solver': ['pass']}
    assert narrow['p2p_regressions']['solver'] == []
    assert broad['observations']['solver'] == ['pass']
    assert broad['p2p_regressions']['solver'] == ['tests/test_existing.py::test_existing']
    assert len(client.calls) == 6


def test_new_witness_uses_existing_replay_without_claiming_automatic_mutant_mode(incomplete_bundle, tmp_path):
    x = incomplete_bundle
    counter = dict(test_file='tests/test_taskpilot_quality_contrast.py', test_ids=[])
    source = b'def test_other_text():\n    from lib import display\n    assert display("Cd", keep_case=True) == "Cd"\n'
    protected = {p: p.read_bytes() for p in x['root'].rglob('*') if p.is_file()}
    client = LocalClient(x['repo'], x['root'], tmp_path)
    receipt = quality.replay(x['root'], x['path'], dict(counterexample=counter), source,
                             x['root'] / 'quality-audits/pre_review', 'http://never-called.invalid',
                             dict(timeout_s=10, cpus=1, memory_mb=512), client=client)
    assert receipt['status'] == 'complete' and receipt['decision'] == 'repairable'
    assert receipt['observations'] == {'baseline': ['fail'], 'gold': ['pass']}
    assert receipt['supported_test_gap'] and not receipt['gold_failed']
    assert len(client.calls) == 2
    assert all(p.read_bytes() == raw for p, raw in protected.items())
    assert not list(x['repo'].glob('*xml'))
    mutant = implementation_patch(x, EXAMPLE_ONLY, 'example-only')
    selected = dict(patch_ref=mutant)
    # Explicit optional solver replay is an offline comparison, not a new pre-review stage.
    receipt = quality.replay(x['root'], x['path'], dict(counterexample=counter), source,
                             x['root'] / 'quality-audits/comparison', 'http://never-called.invalid',
                             dict(timeout_s=10, cpus=1, memory_mb=512), selected=selected, client=client)
    assert receipt['observations']['solver'] == ['fail']
    assert receipt['solver_failed'] and not receipt['gold_failed']
    assert len(client.calls) == 5


@pytest.mark.parametrize('incomplete_bundle', [OVERBROAD], indirect=True)
def test_same_witness_passing_gold_does_not_hide_a_fixed_p2p_regression(incomplete_bundle, tmp_path):
    x = incomplete_bundle
    counter = dict(test_file='tests/test_taskpilot_quality_contrast.py', test_ids=[])
    source = b'def test_other_text():\n    from lib import display\n    assert display("Cd", keep_case=True) == "Cd"\n'
    receipt = quality.replay(x['root'], x['path'], dict(counterexample=counter), source,
                             x['root'] / 'quality-audits/pre_review', 'http://never-called.invalid',
                             dict(timeout_s=10, cpus=1, memory_mb=512),
                             client=LocalClient(x['repo'], x['root'], tmp_path))
    assert receipt['observations']['gold'] == ['pass']
    assert receipt['p2p_regressions']['gold'] == ['tests/test_existing.py::test_existing']
    assert receipt['gold_failed'] and receipt['decision'] == 'repairable'
