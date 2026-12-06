"""Exact baseline P2P checks, executed using benchmark Python (3.6+).

The complete program and inventory travel on stdin, never a large shell argv.
Collection and execution use different Python processes in a disposable sandbox.
"""

import hashlib

PROGRAM = r'''
import collections, json, os, subprocess, sys, tempfile
from pathlib import Path

CHILD = r"""
import json, os, sys, traceback
data = json.load(open(sys.argv[2]))
result = dict(ids=[], collection_errors=[], reports=[])
try:
    import pytest
    sys.path.insert(0, os.getcwd())
    class Capture:
        def pytest_collection_finish(self, session):
            result['ids'] = [item.nodeid for item in session.items]
        def pytest_collectreport(self, report):
            if report.failed:
                result['collection_errors'].append(dict(nodeid=report.nodeid, message=str(report.longrepr)))
        def pytest_runtest_logreport(self, report):
            result['reports'].append(dict(nodeid=report.nodeid, when=report.when,
                                          outcome=report.outcome, xfail=hasattr(report, 'wasxfail')))
    if sys.argv[1] == 'collect':
        files = sorted(set(t.split('::', 1)[0] for t in data['tests']))
        result['missing_files'] = [f for f in files if not os.path.isfile(f)]
        files = [f for f in files if os.path.isfile(f)]
        result['exit_code'] = int(pytest.main(['--collect-only', '-q', '--'] + files,
                                            plugins=[Capture()])) if files else 5
    else:
        result['exit_code'] = int(pytest.main(['-q', '-rA', '--'] + data['tests'], plugins=[Capture()]))
except BaseException:
    result['error'] = traceback.format_exc()
json.dump(result, open(sys.argv[3], 'w'))
"""

def main(data):
    result = dict(status='incomplete', code='source_check_failed', collect=None, run=None, logs={})
    try:
        journal = Path('/tmp/taskpilot-environment-preparation.json')
        preparation = json.loads(journal.read_text())
        result['preparation'] = preparation
        head = subprocess.check_output(['git', 'rev-parse', 'HEAD']).decode().strip()
        if preparation.get('status') != 'complete' or preparation['after']['head'] != data['base_commit'] or head != data['base_commit']:
            raise RuntimeError('Incomplete or mismatched environment preparation')
        with tempfile.TemporaryDirectory(prefix='taskpilot-source-check-') as folder:
            folder = Path(folder)
            inputs = folder / 'input.json'
            inputs.write_text(json.dumps(data))
            for mode in ('collect', 'run'):
                output, log = folder / (mode + '.json'), folder / (mode + '.log')
                with log.open('w') as stream:
                    subprocess.check_call([sys.executable, '-c', CHILD, mode, str(inputs), str(output)],
                                          stdout=stream, stderr=subprocess.STDOUT)
                result['logs'][mode] = log.read_text(errors='replace')
                detail = result[mode] = json.loads(output.read_text())
                allowed = (0, 5) if mode == 'collect' else (0, 1)
                if detail.get('error') or detail['collection_errors'] or detail.get('exit_code') not in allowed:
                    result['code'] = 'source_p2p_' + mode + '_error'
                    break
                if mode == 'collect':
                    expected = set(data['tests'])
                    missing = sorted(expected - set(detail['ids']))
                    duplicate = sorted(t for t,n in collections.Counter(detail['ids']).items() if n > 1 and t in expected)
                    result.update(missing_ids=missing, duplicate_ids=duplicate)
                    if missing or duplicate:
                        result.update(status='rejected', code='source_p2p_inventory_mismatch')
                        break
                else:
                    passed = set(r['nodeid'] for r in detail['reports']
                                 if r['when'] == 'call' and r['outcome'] == 'passed' and not r['xfail'])
                    bad = set(r['nodeid'] for r in detail['reports'] if r['outcome'] != 'passed' or r['xfail'])
                    not_passed = sorted(set(data['tests']) - (passed - bad))
                    result['not_passed_ids'] = not_passed
                    result.update(status='rejected' if not_passed else 'passed',
                                  code='source_p2p_not_all_passed' if not_passed else None)
    except Exception as exc:
        result['error'] = '%s: %s' % (type(exc).__name__, exc)
    print(json.dumps(result, sort_keys=True))
'''

PROBE_SHA256 = hashlib.sha256(PROGRAM.encode()).hexdigest()
