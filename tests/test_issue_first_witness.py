"""Trusted local fixtures for project collection and literal preservation."""
import ast
import json
import os
from pathlib import Path
import subprocess
import sys

from taskpilot.generation import quality_review
from test_quality_review import model_report


def run_pytest(repo, *args):
    return subprocess.run([sys.executable, '-m', 'pytest', '-q', '-p', 'no:cacheprovider', *args],
        cwd=repo, capture_output=True, text=True, timeout=30,
        env=dict(os.environ, PYTHONPATH=str(repo), PYTEST_DISABLE_PLUGIN_AUTOLOAD='1',
                 PYTEST_PLUGINS='', PYTHONDONTWRITEBYTECODE='1', CUDA_VISIBLE_DEVICES='', RAY_ENABLE_AUTO_CONNECT='0'))


def test_witness_uses_native_collection_context_not_repository_root(tmp_path):
    repo = tmp_path/'project';unit = repo/'tests/unit';unit.mkdir(parents=True)
    (repo/'lib.py').write_text('VALUE = 1\n')
    (repo/'pytest.ini').write_text('[pytest]\n')
    (repo/'tests/conftest.py').write_text(
        'def pytest_collection_modifyitems(session, items):\n'
        '    for item in items:\n'
        '        path = item.path.relative_to(session.config.rootpath).as_posix()\n'
        '        if not path.startswith("tests/unit/"):\n'
        '            raise RuntimeError("Unknown test type (filename = " + path + ")")\n')
    (unit/'test_original.py').write_text('def test_original():\n    import lib\n    assert isinstance(lib.VALUE, int)\n')
    identity = {'task_id': 'fixture', 'task_sha256': 'a'*64}
    statement = 'Return value two.'
    report = model_report(statement)
    report.update(verdict='defect', counterexample=True, findings=[dict(kind='gold_error',
        statement_id=report['requirements'][0]['statement_id'], explanation='Wrong returned value', expected='Two', actual='One')])
    canonical = quality_review.normalize(report, identity, quality_review.statement_index(statement, statement),
        counterexample_directory='tests/unit')
    witness = canonical['counterexample']['test_file']
    assert witness.startswith('tests/unit/test_taskpilot_quality_')
    source = 'def test_witness():\n    import lib\n    assert lib.VALUE == 2\n'
    root_witness = repo/Path(witness).name;root_witness.write_text(source)
    # Include an original test so the actual project conftest is active too.
    rejected = run_pytest(repo, '--collect-only', str(root_witness), 'tests/unit/test_original.py')
    assert rejected.returncode == 3 and 'Unknown test type' in rejected.stdout
    root_witness.unlink();(repo/witness).write_text(source)
    collected = run_pytest(repo, '--collect-only', witness, 'tests/unit/test_original.py')
    assert collected.returncode == 0, collected.stdout + collected.stderr
    baseline = run_pytest(repo, witness, 'tests/unit/test_original.py')
    assert baseline.returncode == 1 and '1 failed, 1 passed' in baseline.stdout
    (repo/'lib.py').write_text('VALUE = 2\n')
    gold = run_pytest(repo, witness, 'tests/unit/test_original.py')
    assert gold.returncode == 0 and '2 passed' in gold.stdout
    assert (repo/witness).read_text() == source


def test_non_bmp_literals_require_actual_python_string_preservation():
    # This is trusted test code, not execution of any archived candidate patch.
    for value in (r'^\bfoo\b$', '^café$', '^\U0001f600$'):
        correct = ast.literal_eval(repr(value))
        alternative = ast.literal_eval(ascii(value))
        assert correct == alternative == value
    value = '^\U0001f600$'
    json_embedded_in_python = ast.literal_eval('"' + json.dumps(value)[1:-1] + '"')
    assert json_embedded_in_python != value
    assert [ord(c) for c in json_embedded_in_python] == [0x5e, 0xd83d, 0xde00, 0x24]
