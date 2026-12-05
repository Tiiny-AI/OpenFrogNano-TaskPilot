"""Complete pytest inventories for program-selected author tests.

PROGRAM also runs in repository images (Python 3.6+). It never imports the
host's grader or TaskPilot and writes results separately from pytest output.
"""

import json
import shlex

from swe_grader.protocol import ProtocolError


PROGRAM = r'''
import json, sys
import pytest
data = json.loads(sys.argv[1])
result = dict(ids=[], collection_errors=[], deselected=[], reports=[])
class Capture:
    def pytest_collection_finish(self, session):
        result['ids'] = [item.nodeid for item in session.items]
    def pytest_collectreport(self, report):
        if report.failed:
            result['collection_errors'].append(str(report.longrepr))
    def pytest_deselected(self, items):
        result['deselected'].extend(item.nodeid for item in items)
    def pytest_runtest_logreport(self, report):
        result['reports'].append(dict(nodeid=report.nodeid, when=report.when,
            outcome=report.outcome, xfail=hasattr(report, 'wasxfail')))
args = ['-q', '-rA', '-p', 'no:cacheprovider']
if data['collect_only']:
    args.append('--collect-only')
try:
    result['exit_code'] = int(pytest.main(args + ['--'] + data['files'], plugins=[Capture()]))
finally:
    with open(data['output'], 'w') as stream:
        json.dump(result, stream)
sys.exit(result['exit_code'])
'''


def collection_command(tests, output):
    data = dict(files=list(dict.fromkeys(t.split('::')[0] for t in tests)),
                collect_only=True, output=output)
    return 'python -c ' + shlex.quote(PROGRAM) + ' ' + shlex.quote(json.dumps(data))


def check_selection(grading, inventory=None):
    """Authored tests must all be selected; new P2P must be authored tests."""
    if 'authored_tests' not in grading:
        if 'hidden_test_files' in grading:
            files = grading['hidden_test_files']
            if (not isinstance(files, list) or not files or len(files) != len(set(files))
                    or grading['f2p_tests'] or grading['result_parser'] != 'pytest-junit-v1'
                    or inventory is not None and set(grading['p2p_tests']) != set(inventory)):
                raise ProtocolError('test_selection', 'Invalid pending whole-file test selection', 422)
            return
        if not grading['f2p_tests']:
            raise ProtocolError('test_selection', 'Require nonempty F2P', 422)
        if inventory is not None and not set(grading['p2p_tests']) <= set(inventory):
            raise ProtocolError('test_selection', 'P2P is outside authoritative inventory', 422)
        return
    authored = grading['authored_tests']
    if (not isinstance(authored, list) or not authored
            or any(not isinstance(t, str) or '::' not in t for t in authored)
            or len(set(authored)) != len(authored)):
        raise ProtocolError('test_selection', 'Invalid complete authored test inventory', 422)
    selected = set(grading['f2p_tests']) | set(grading['p2p_tests'])
    if (not grading['f2p_tests'] or grading['result_parser'] != 'pytest-junit-v1' or not set(authored) <= selected
            or not set(grading['f2p_tests']) <= set(authored)):
        raise ProtocolError('test_selection', 'Every authored test must participate in grading', 422)
    if inventory is not None and (set(grading['p2p_tests']) - set(authored) != set(inventory)
                                  or set(authored) & set(inventory)):
        raise ProtocolError('test_selection', 'Preserve existing P2P and only add authored regressions', 422)
    if ('hidden_test_files' in grading and set(grading['hidden_test_files']) !=
            {t.split('::')[0] for t in authored}):
        raise ProtocolError('test_selection', 'Hidden file inventory differs from authored tests', 422)


def check_collection(grading, collected):
    expected = grading.get('authored_tests')
    if (collected.get('exit_code') != 0 or collected.get('collection_errors') or collected.get('deselected')
            or len(collected.get('ids', [])) != len(set(collected.get('ids', [])))
            or not collected.get('ids')
            or expected is not None and set(collected.get('ids', [])) != set(expected)
            or 'hidden_test_files' in grading and set(grading['hidden_test_files']) !=
                {t.split('::')[0] for t in collected.get('ids', [])}):
        raise ValueError('Collected hidden tests differ from complete authored inventory')
    return collected['ids']
