"""Bounded Docker preparation; consumers only inspect already published images."""

import json
import os
from pathlib import Path
import shlex
import subprocess
import signal
import time
import uuid

from .spec import PreparationError, encode, resolve_spec


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with temporary.open("xb") as f:
            f.write(encode(value))
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


class Docker:
    def __init__(self, prefix=("docker",), stop=None):
        self.prefix = list(prefix)
        self.stop = stop

    def run(self, *args, data=None, timeout=60):
        deadline = time.monotonic() + timeout
        proc = subprocess.Popen(self.prefix + list(args), stdin=subprocess.PIPE if data is not None else subprocess.DEVNULL,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
        try:
            first = True
            while True:
                if self.stop is not None and self.stop.is_set():
                    raise PreparationError("Docker operation cancelled by workflow")
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise PreparationError("Docker operation execution timeout")
                try:
                    out, err = proc.communicate(input=data if first else None, timeout=min(.2, remaining))
                    break
                except subprocess.TimeoutExpired:
                    first = False
            self.last_stdout, self.last_stderr = out, err
            if proc.returncode:
                raise PreparationError("Docker " + args[0] + " failed: " + err.decode(errors="replace")[-3000:])
            return out
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.communicate(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.communicate()

    def inspect(self, image):
        return json.loads(self.run("image", "inspect", image))[0]


def cache_directory(root=None):
    return Path(root or os.environ.get("SWE_SANDBOX_CACHE", str(Path.home() / ".local/state/frognano-sandbox")))


def inspect_prepared(root, resolved, docker=None):
    """None means not published. A corrupt published record is a hard failure."""
    path = Path(root) / "ready" / (resolved["key"] + ".json")
    if not path.exists():
        return None
    receipt = json.loads(path.read_bytes())
    if receipt.get("status") != "READY" or receipt.get("identity") != resolved["identity"]:
        raise PreparationError("Prepared receipt identity mismatch")
    image = (docker or Docker()).inspect(receipt["image_id"])
    if image["Id"] != receipt["image_id"] or image["Config"].get("Labels", {}).get("frognano.prepared-key") != resolved["key"]:
        raise PreparationError("Prepared image identity mismatch")
    return receipt


def prepare_one(value, root=None, *, docker=None, stop=None):
    """Called exclusively by the workflow owner. No pull, lock, retry or model inputs."""
    resolved = resolve_spec(value)
    spec, key = resolved["spec"], resolved["key"]
    root, docker = cache_directory(root), docker or Docker(stop=stop)
    cached = inspect_prepared(root, resolved, docker)
    if cached:
        return dict(cached, cache_hit=True)
    if (root / "failed" / (key + ".json")).exists():
        raise PreparationError("Known preparation failure; explicit intervention or a new recipe is required")
    started = time.time()
    deadline = time.monotonic() + spec["prepare_timeout_s"]
    name = "swe-prepare-" + uuid.uuid4().hex
    created = []
    evidence = root / "logs" / key
    evidence.mkdir(parents=True, exist_ok=True)
    atomic_json(root / 'specs' / (key + '.json'), resolved)

    def run(*args, data=None):
        if stop is not None and stop.is_set():
            raise PreparationError("Preparation stopped by workflow")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise PreparationError("Preparation execution timeout")
        return docker.run(*args, data=data, timeout=remaining)

    def shell(container, script, label):
        docker.last_stdout = docker.last_stderr = b''
        try:
            return run("exec", "-i", "-w", spec["cwd"], container, "bash", "-s", data=("set -e\n" + script).encode())
        finally:
            (evidence / (label + ".log")).write_bytes(getattr(docker, 'last_stdout', b'') + getattr(docker, 'last_stderr', b''))

    def create(container, image):
        run("create", "--pull=never", "--name", container, "--label", "frognano.prepare=" + key,
            "--cpus", str(spec["cpus"]), "--memory", str(spec["memory_mb"]) + "m", "--pids-limit", "512",
            "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--entrypoint", "bash", image,
            "-c", "sleep infinity")
        created.append(container)
        run("start", container)

    receipt = None
    try:
        source = docker.inspect(spec["source_image_ref"])
        if source.get("Os") + "/" + source.get("Architecture") != spec["platform"]:
            raise PreparationError("Source image platform mismatch")
        if spec["source_image_ref"] not in source.get("RepoDigests", []):
            raise PreparationError("Source digest not present locally")
        if source["Config"].get("Volumes"):
            raise PreparationError("Image volumes need a qualified preparation recipe; commit excludes volumes")
        create(name, spec["source_image_ref"])
        layout_receipt = None
        if spec['source_layout'] == 'flatten-v1':
            # Qualified source snapshotter issue, selected before any work.
            # No exception-triggered fallback and no source image mutation.
            from .source_layout import flatten_source
            run('stop', name)
            flat, layout_receipt = flatten_source(source, name, run, docker.inspect, root, spec['platform'])
            atomic_json(evidence / 'source-layout.json', layout_receipt)
            run('rm', name)
            created.remove(name)
            create(name, flat)
        from swe_grader.preparation import journal_command
        base = shlex.quote(spec["base_commit"])
        shell(name, "git -c core.hooksPath=/dev/null reset --hard " + base + "\ngit -c core.hooksPath=/dev/null clean -fd\n", "baseline")
        # Project installation may activate Python 2.7. Infrastructure programs
        # require Python 3.5+; never change the project's `python` executable.
        script = journal_command("begin", interpreter="python3") + "\n" + "\n".join(spec["prepare_steps"]) + "\n" + journal_command("finish", interpreter="python3") + "\n"
        # Persist only explicit runtime activation variables; never the complete shell export.
        script += "mkdir -p /opt/frognano-prepared\ncp /tmp/taskpilot-environment-preparation.json /opt/frognano-prepared/preparation.json\n"
        script += "python3 - <<'SWE_ENV'\nimport os,shlex\nfrom pathlib import Path\n"
        script += "keys=('PATH','LD_LIBRARY_PATH','PYTHONPATH','CONDA_PREFIX','CONDA_DEFAULT_ENV','CONDA_SHLVL','CONDA_EXE','PKG_CONFIG_PATH','CMAKE_PREFIX_PATH','VIRTUAL_ENV')\n"
        script += "Path('/opt/frognano-prepared/environment.sh').write_text('\\n'.join('export '+k+'='+shlex.quote(os.environ[k]) for k in keys if k in os.environ)+'\\n')\nSWE_ENV\n"
        shell(name, script, "prepare")
        for path in spec["filesystem_policy"]["remove"]:
            # Reject tracked cleanup targets rather than silently changing the base tree.
            shell(name, "test -z \"$(git ls-files -- " + shlex.quote(path) + ")\"\nrm -rf -- " + shlex.quote(path) + "\n", "cleanup-" + uuid.uuid4().hex)
        source_code = Path(__file__).with_name("git_history.py").read_text()
        import base64
        nested = spec['git_policy']['nested']
        tags = spec['git_policy']['tags']
        arguments = ['sanitize', spec['cwd'], spec['base_commit'], json.dumps([] if nested=='reject' else nested),
                     json.dumps({} if tags=='none' else tags), str(spec['git_pack_threads']), str(spec['git_pack_memory_mb'])]
        program = "import base64,sys;sys.argv=" + repr(arguments) + ";exec(compile(base64.b64decode(" + repr(base64.b64encode(source_code.encode()).decode()) + "),'<git-sanitizer>','exec'),{'__name__':'__main__'})"
        raw = shell(name, "source /opt/frognano-prepared/environment.sh\npython3 -c " + shlex.quote(program) + "\n", "git-history")
        git_receipt = json.loads(raw.decode().splitlines()[-1])
        run("stop", name)
        # commit inherits the prepare container's bash entrypoint. Consumers run
        # `image sleep infinity`, so publish a neutral, explicit startup config.
        image_id = run("commit", "--change", "LABEL frognano.prepared-key=" + key,
                       "--change", 'ENTRYPOINT ["/usr/bin/env"]', "--change", 'CMD ["sleep", "infinity"]', name).decode().strip()
        committed = docker.inspect(image_id)
        if committed['Id'] != image_id or committed['Config'].get('Labels', {}).get('frognano.prepared-key') != key:
            raise PreparationError("Committed image identity mismatch")
        if committed["Config"].get("Entrypoint") != ["/usr/bin/env"] or committed["Config"].get("Cmd") != ["sleep", "infinity"]:
            raise PreparationError("Prepared image startup configuration mismatch")
        receipt = dict(schema_version=1, status="READY", key=key, identity=resolved["identity"],
                       source_image_ref=spec["source_image_ref"], source_image_id=source["Id"], image_id=image_id,
                       source_layout=layout_receipt,
                       base_commit=spec["base_commit"], session_start=spec["session_start"],
                       post_patch_steps=spec["post_patch_steps"], git=git_receipt,
                       started_at=started, completed_at=time.time(), cache_hit=False)
    except BaseException as exc:
        atomic_json(root / "failed" / (key + ".json"), dict(status="FAILED", key=key, error=str(exc), completed_at=time.time()))
        raise
    finally:
        # Only exact IDs created by this invocation. A failed cleanup prevents READY publication.
        cleanup_errors = []
        for container in reversed(created):
            try:
                Docker(docker.prefix).run("rm", "-f", container, timeout=60)
            except Exception as exc:
                cleanup_errors.append(str(exc))
        if cleanup_errors:
            atomic_json(root / "failed" / (key + ".json"), dict(status="FAILED", key=key, error=cleanup_errors))
            raise PreparationError("Preparation cleanup failed: " + "; ".join(cleanup_errors))
    atomic_json(root / "ready" / (key + ".json"), receipt)
    return receipt
