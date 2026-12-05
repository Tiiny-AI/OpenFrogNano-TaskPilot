"""Conservative recipes for published synthetic training environments.

The complete original initializer runs once. Pip's isolated build dependencies
are retained in the image so the same project can be rebuilt without downloads.
Unknown shell installers require an explicit qualified recipe instead of being
silently omitted from post-patch grading.
"""
import base64
import re
import shlex
from urllib.parse import urlsplit

from .spec import PreparationError, digest

DEFAULT_INDEX = 'https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple'

# Runs under the benchmark interpreter (Python 3.6+), not the host Conda.
CAPTURE = r'''
import json, os, pathlib, sys
if sys.version_info < (3, 6):
    raise RuntimeError('Automatic training recipes require Python >=3.6; supply a qualified recipe')
root = pathlib.Path('/opt/frognano-prepared')
root.mkdir(parents=True, exist_ok=True)
environments = []
for source in sorted(pathlib.Path(os.environ['TMPDIR']).glob('pip-build-env-*')):
    if not source.is_dir() or source.is_symlink():
        continue
    libraries, binaries = [], []
    for prefix in ('overlay', 'normal'):
        libraries.extend(str(p) for p in sorted((source / prefix).glob('lib/python*/site-packages')))
        binary = source / prefix / 'bin'
        if binary.is_dir():
            binaries.append(str(binary))
    if not libraries:
        continue
    site = source / 'site' / 'sitecustomize.py'
    if not site.is_file() or site.is_symlink():
        raise RuntimeError('Retained pip build environment lacks its isolation configuration: ' + str(source))
    # Keep pip's exact system-site exclusion and .pth handling, not just a list
    # of added directories. Runtime packages must not shadow vendored build deps.
    environments.append(dict(root=str(source), libraries=libraries, binaries=binaries,
                             sitecustomize=str(site), isolation=site.read_text()))
if len(environments) > 1:
    raise RuntimeError('Multiple isolated build environments require an explicit per-install recipe')
bootstrap = root / 'build-bootstrap'
bootstrap.mkdir(exist_ok=True)
program = ('import os,sys\n' +
           'if sys.argv and os.path.basename(sys.argv[0]) == \"_in_process.py\":\n')
if environments:
    environment = environments[0]
    program += ('    os.environ[\"PYTHONNOUSERSITE\"] = \"1\"\n' +
                '    os.environ[\"PATH\"] = os.pathsep.join(' + repr(environment['binaries']) +
                ' + [os.environ.get(\"PATH\", \"\")])\n' +
                '    exec(compile(' + repr(environment['isolation']) + ', ' +
                repr(environment['sitecustomize']) + ', \"exec\"))\n')
else:
    # Legacy installs did not use pip isolation; preserve their original behavior.
    program += '    pass\n'
(bootstrap / 'sitecustomize.py').write_text(program)
(root / 'build-environments.json').write_text(json.dumps(environments, sort_keys=True))
'''


def _python(program):
    encoded = base64.b64encode(program.encode()).decode()
    return "python -c " + shlex.quote("import base64;exec(compile(base64.b64decode(" + repr(encoded) + "),'<training-preparation>','exec'))")


def validate_index(url):
    if url is None:
        return None
    parsed = urlsplit(url)
    if (parsed.scheme != 'https' or not parsed.hostname or parsed.username or parsed.password
            or parsed.query or parsed.fragment or any(c.isspace() for c in url)):
        raise PreparationError('PyPI index must be an HTTPS URL without credentials, query or fragment')
    return url.rstrip('/')


def source_initialization(task):
    from swe_grader.datasets import unwrap_initialization
    return unwrap_initialization(task['docker_init_command'])


def environment_binding(image_ref, base, cwd, initialization):
    return digest(dict(image_digest=image_ref.rsplit('@', 1)[-1], base_commit=base,
                       cwd=cwd, initialization=initialization))


def local_installs(initialization):
    """Recognize standalone local pip installs, never rewrite arbitrary shell."""
    commands = []
    for line in initialization.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith('#'):
            continue
        # Initializers include fixed journal Python programs; those are not installers.
        if not re.search(r'\bpip(?:\d(?:\.\d+)?)?\s+install\b|\bsetup\.py\b', stripped):
            continue
        words = shlex.split(stripped)
        if words[:2] == ['pip', 'install']:
            words = ['python', '-m', 'pip', *words[1:]]
        if words[:4] != ['python', '-m', 'pip', 'install']:
            raise PreparationError('Automatic training recipe cannot split this installer; use --recipes: ' + stripped)
        options, targets = [], []
        for word in words[4:]:
            if word in ('-e', '--editable', '-v', '--verbose', '--no-build-isolation', '--no-deps'):
                options.append(word)
            elif re.fullmatch(r'\.(?:\[[A-Za-z0-9_,.-]+\])?', word):
                targets.append(word)
            else:
                raise PreparationError('Automatic recipe requires a standalone local project install; use --recipes: ' + stripped)
        if len(targets) != 1:
            raise PreparationError('Automatic recipe requires one local project install; use --recipes')
        commands.append(shlex.join(['python', '-m', 'pip', 'install', '--no-index', '--no-deps',
                                   '--no-build-isolation', *[x for x in options if x not in ('--no-build-isolation','--no-deps')], *targets]))
    if not commands:
        raise PreparationError('No explicit project installer; use --recipes to declare post-patch behavior')
    return commands


def recipe(task, *, index_url=DEFAULT_INDEX, pip_timeout=60, pip_retries=2,
           prepare_timeout=1200, cpus=3, memory_mb=16384, source_layout='native'):
    if task.get('source') is not None:
        raise PreparationError('Automatic recipes accept published synthetic tasks; benchmark tasks require --recipes')
    initialization = source_initialization(task)
    installs = local_installs(initialization)
    index_url = validate_index(index_url)
    if min(pip_timeout, prepare_timeout, cpus, memory_mb) <= 0 or pip_retries < 0:
        raise PreparationError('Preparation resources/timeouts must be positive; retries must be nonnegative')
    setup = ['mkdir -p /opt/frognano-prepared/pip-tmp',
             'export TMPDIR=/opt/frognano-prepared/pip-tmp',
             'export PIP_NO_CLEAN=1', 'export PIP_DISABLE_PIP_VERSION_CHECK=1',
             'export PIP_DEFAULT_TIMEOUT=' + str(pip_timeout), 'export PIP_RETRIES=' + str(pip_retries)]
    if index_url:
        setup += ['export PIP_CONFIG_FILE=/dev/null',
                  'export PIP_INDEX_URL=' + shlex.quote(index_url), 'unset PIP_EXTRA_INDEX_URL']
    # Keep all shell activation/exports in the original initializer. Do not infer
    # which pieces can be removed or move installations into session_start.
    setup += [initialization, _python(CAPTURE)]
    post = ('(\nexport PIP_NO_INDEX=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_RETRIES=0\n'
            'export PYTHONPATH=/opt/frognano-prepared/build-bootstrap${PYTHONPATH:+:$PYTHONPATH}\n' +
            '\n'.join(installs) + '\n)')
    return dict(source_image_ref=task['docker_image'], base_commit=task['base_commit'], cwd=task['cwd'],
                prepare_steps=setup, session_start=[], post_patch_steps=[post],
                prepare_timeout_s=prepare_timeout, cpus=cpus, memory_mb=memory_mb,
                source_layout=source_layout)
