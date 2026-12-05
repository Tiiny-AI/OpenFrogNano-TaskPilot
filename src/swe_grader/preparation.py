"""Frozen, standard-library-only preparation recipes and container journal.

The embedded program runs with benchmark Python (3.6+), not host Python.
The data preparation layer renders official install metadata once; executors
receive only the resulting initialization command, never the original issue.
"""
import base64
import hashlib
import json
import re
import shlex

JOURNAL = '/tmp/taskpilot-environment-preparation.json'
PROGRAM = r'''
import hashlib, json, os, stat, subprocess, sys, time
from pathlib import Path
path = Path(sys.argv[2])
def git(*args):
    return subprocess.check_output(['git', '-c', 'core.hooksPath=/dev/null'] + list(args))
def fingerprint(name):
    p = Path(name)
    s = p.lstat()
    if not stat.S_ISREG(s.st_mode):
        raise RuntimeError('Preparation artifact is not a regular file: ' + name)
    return dict(sha256=hashlib.sha256(p.read_bytes()).hexdigest(), mode=stat.S_IMODE(s.st_mode))
def state():
    return dict(head=git('rev-parse','HEAD').decode().strip(),
                tracked=hashlib.sha256(git('diff','--binary','--no-ext-diff','--no-textconv','HEAD')).hexdigest(),
                staged=hashlib.sha256(git('diff','--cached','--binary','--no-ext-diff','--no-textconv')).hexdigest(),
                untracked={n: fingerprint(n) for n in git('ls-files','--others','--exclude-standard','-z').decode().split('\0') if n})
def save(value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, sort_keys=True))
    tmp.replace(path)
mode = sys.argv[1]
if mode == 'begin':
    inherited = {}
    if path.exists():
        previous = json.loads(path.read_text())
        for name, expected in previous.get('generated_untracked', {}).items():
            try:
                if fingerprint(name) == expected and not git('ls-files','--',name).strip():
                    inherited[name] = expected
            except (OSError, RuntimeError):
                pass
    save(dict(schema_version=1, status='started', recipe_sha256=sys.argv[3],
              before=state(), inherited_generated=inherited, started_at=time.time()))
elif mode == 'finish':
    value = json.loads(path.read_text())
    before, after = value['before'], state()
    inherited = value.get('inherited_generated', {})
    unchanged = all(before[k] == after[k] for k in ('head','tracked','staged'))
    # begin accepts inherited artifacts only while their exact hash/mode still
    # match the trusted previous journal and they remain untracked. A rebuild
    # may regenerate or remove those artifacts (e.g. dirty-version PKG-INFO),
    # while every other pre-existing source file stays protected.
    unchanged = unchanged and all(k in inherited or after['untracked'].get(k) == v
                                  for k,v in before['untracked'].items())
    value['after'] = after
    value['generated_untracked'] = {k:v for k,v in after['untracked'].items() if k not in before['untracked']}
    value['generated_untracked'].update({k:v for k,v in after['untracked'].items() if k in inherited})
    ignored = git('ls-files','--others','--ignored','--exclude-standard','-z').decode().split('\0')
    value['native_artifacts'] = [n for n in ignored + list(after['untracked']) if n.endswith(('.so','.pyd','.dll'))]
    value.update(status='complete' if unchanged else 'source_modified', ended_at=time.time(),
                 python=sys.executable, python_version=sys.version, conda_prefix=os.environ.get('CONDA_PREFIX'))
    save(value)
    if not unchanged:
        raise RuntimeError('Environment preparation changed HEAD, tracked files or existing untracked source')
else:
    raise RuntimeError('Unknown preparation mode')
'''


def journal_command(mode, recipe_sha='generic-initialization', path=JOURNAL, *, interpreter='python'):
    program = 'import base64;exec(compile(base64.b64decode(' + repr(base64.b64encode(PROGRAM.encode()).decode()) + "),'<environment-preparation>','exec'))"
    return shlex.quote(interpreter) + ' -c ' + shlex.quote(program) + ' ' + shlex.quote(mode) + ' ' + shlex.quote(path) + ' ' + shlex.quote(recipe_sha)


def build_initialization(install_config, activation, cwd='/testbed'):
    if isinstance(install_config, str):
        install_config = json.loads(install_config)
    if not isinstance(install_config, dict):
        raise ValueError('Missing official install_config')
    install = install_config.get('install')
    if not isinstance(install, str) or not install.strip():
        raise ValueError('Missing official project install command')
    env_vars = install_config.get('env_vars') or {}
    if not isinstance(env_vars, dict):
        raise ValueError('install_config.env_vars must be an object')
    recipe = dict(version=1, activation=activation, cwd=cwd, install=install, env_vars=env_vars)
    digest = hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()
    commands = ['set -e', activation, 'cd -- ' + shlex.quote(cwd)]
    for key, value in sorted(env_vars.items()):
        if not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', key) or not isinstance(value, (str, int, float, bool)):
            raise ValueError('Invalid installation environment variable')
        commands.append('export ' + key + '=' + shlex.quote(str(value)))
    commands += ['# taskpilot-environment-preparation-v1 ' + digest,
                 journal_command('begin', digest), install, journal_command('finish', digest)]
    return '\n'.join(commands)
