"""Reconstruct an independent Git database containing exactly base's closure.

This file also executes under benchmark Python 3.5+, without package imports.
"""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


def sanitize_git(repository, base, nested=(), tags=None, pack_threads=1, pack_memory_mb=64):
    for name, value in (("pack_threads", pack_threads), ("pack_memory_mb", pack_memory_mb)):
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ValueError(name + " must be a positive integer")
    repo = Path(repository).resolve()
    if repo == Path("/") or not (repo / ".git").is_dir() or (repo / ".git").is_symlink():
        raise RuntimeError("Require a standalone repository directory")
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull,
               GIT_NO_REPLACE_OBJECTS="1", GIT_TERMINAL_PROMPT="0")

    def git(*args, **kw):
        return subprocess.check_output(["git", "--no-replace-objects", "-c", "core.hooksPath=/dev/null",
                                       "-c", "core.fsmonitor=false", "-C", str(repo)] + list(args), env=env, **kw)

    for path in ("shallow", "info/grafts", "objects/info/alternates", "objects/info/http-alternates", "commondir"):
        if (repo / ".git" / path).exists():
            raise RuntimeError("Unsupported Git indirection: " + path)
    if list((repo / ".git" / "objects").rglob("*.promisor")):
        raise RuntimeError("Partial repository is not qualified")
    config = git("config", "--local", "--list").decode()
    if any(term in config.lower() for term in ("extensions.partialclone", ".promisor=", "include.", "includeif.", "core.worktree=", "core.excludesfile=")):
        raise RuntimeError("External Git configuration is not qualified")
    exclude = repo / '.git/info/exclude'
    if exclude.is_symlink():
        raise RuntimeError('External Git exclusion file is not qualified')
    # Keep local ignore semantics without inheriting comments or other Git data.
    exclusions = b'\n'.join(line for line in exclude.read_bytes().splitlines()
                            if line.strip() and not line.startswith(b'#')) + b'\n' if exclude.exists() else b''
    stripped = []
    allowed = set(nested)
    for directory, dirs, files in os.walk(str(repo), followlinks=False):
        if Path(directory) == repo:
            dirs[:] = [d for d in dirs if d != ".git"]
        elif ".git" in dirs or ".git" in files:
            relative = str(Path(directory).relative_to(repo))
            marker = Path(directory) / '.git'
            if relative not in allowed or marker.is_symlink():
                raise RuntimeError("Nested Git history requires an explicit qualified policy: " + relative)
            # Qualified auxiliary repositories keep all source/build files. Only
            # their Git metadata is removed; the main repository is reconstructed
            # below with its original complete ancestry. Gitlink entries survive.
            if marker.is_dir():
                shutil.rmtree(str(marker))
            else:
                marker.unlink()
            dirs[:] = [d for d in dirs if d != '.git']
            stripped.append(relative)
    if git("rev-parse", "HEAD").decode().strip() != base:
        raise RuntimeError("HEAD differs from authoritative base")
    git("diff", "--exit-code", "--no-ext-diff", "--no-textconv", base)
    git("diff", "--cached", "--exit-code", "--no-ext-diff", "--no-textconv", base)
    tracked = git("ls-files", "-z")
    commits = set(git("rev-list", base).decode().splitlines())
    tags = tags or {}
    for name, target in tags.items():
        git('check-ref-format', 'refs/tags/' + name)
        if target not in commits or git('rev-parse', 'refs/tags/' + name + '^{}').decode().strip() != target:
            raise RuntimeError('Qualified version tag does not resolve to a base ancestor: ' + name)
    # Explicit full object IDs; do not copy old packs, refs, reflogs or configuration.
    objects = sorted({line.split()[0] for line in git("rev-list", "--objects", "--no-object-names", base).decode().splitlines()})
    object_input = ("\n".join(objects) + "\n").encode()
    tree = git("rev-parse", base + "^{tree}").decode().strip()
    temporary = Path(tempfile.mkdtemp(prefix="swe-git-"))
    old = repo / ".git"
    installed = False
    try:
        clean = temporary / "git"
        subprocess.check_call(["git", "init", "--bare", "--quiet", "--template=", str(clean)], env=env)
        pack = temporary / "allowed.pack"
        with pack.open("wb") as output:
            # Bound workers explicitly: host CPU discovery ignores Docker quota.
            # windowMemory is per thread; deltaCacheSize is shared by the pack.
            subprocess.run(["git", "--no-replace-objects", "-c", "core.hooksPath=/dev/null",
                            "-c", "pack.threads=" + str(pack_threads),
                            "-c", "pack.windowMemory=" + str(pack_memory_mb) + "m",
                            "-c", "pack.deltaCacheSize=" + str(pack_memory_mb) + "m", "-C", str(repo),
                            "pack-objects", "--stdout", "--no-reuse-delta", "--no-reuse-object"],
                           input=object_input, stdout=output, env=env, check=True)
        with pack.open("rb") as source:
            subprocess.run(["git", "--git-dir=" + str(clean), "index-pack", "--threads=" + str(pack_threads), "--stdin"],
                           stdin=source, stdout=subprocess.PIPE, env=env, check=True)
        def fresh(*args):
            return subprocess.check_output(["git", "--git-dir=" + str(clean)] + list(args), env=env)
        fresh("config", "core.bare", "false")
        fresh("config", "core.logAllRefUpdates", "false")
        fresh("config", "core.hooksPath", "/dev/null")
        (clean / 'info').mkdir(exist_ok=True)
        (clean / 'info/exclude').write_bytes(exclusions)
        fresh("update-ref", "refs/heads/task-base", base)
        fresh("symbolic-ref", "HEAD", "refs/heads/task-base")
        for name, target in tags.items():
            # Keep only the explicitly qualified name as a lightweight ref. Do
            # not inherit annotated-tag messages or their additional objects.
            fresh('update-ref', 'refs/tags/' + name, target)
        actual = {line.split()[0] for line in fresh("cat-file", "--batch-all-objects", "--batch-check=%(objectname)").decode().splitlines()}
        if actual != set(objects):
            raise RuntimeError("Reconstructed object database differs from allowed closure")
        backup = temporary / "old"
        shutil.move(str(old), str(backup))
        shutil.move(str(clean), str(old))
        installed = True
        git("read-tree", base)
        if git("ls-files", "-z") != tracked or git("rev-parse", base + "^{tree}").decode().strip() != tree:
            raise RuntimeError("Git reconstruction changed baseline inventory")
        git("diff", "--exit-code", "--no-ext-diff", "--no-textconv", base)
        # Genuine Requests/Scrapy ancestors have noncanonical timezone/email text.
        # Preserve their original hashes; hashes/closure remain checked independently.
        git("-c", "fsck.badTimezone=warn", "-c", "fsck.badEmail=warn",
            "fsck", "--full", "--no-reflogs", "--no-dangling")
        return dict(base_commit=base, tree=tree, commits=len(commits), objects=len(objects),
                    nested_history_removed=sorted(stripped),
                    version_tags=tags,
                    object_ids_sha256=hashlib.sha256(object_input).hexdigest(), policy="ancestors-v1")
    except BaseException:
        if (temporary / "old").exists():
            if old.exists():
                shutil.rmtree(str(old))
            shutil.move(str(temporary / "old"), str(old))
        raise
    finally:
        shutil.rmtree(str(temporary))


if __name__ == "__main__":
    import sys
    print(json.dumps(sanitize_git(sys.argv[1], sys.argv[2], json.loads(sys.argv[3]) if len(sys.argv)>3 else (),
                                  json.loads(sys.argv[4]) if len(sys.argv)>4 else None,
                                  int(sys.argv[5]) if len(sys.argv)>5 else 1,
                                  int(sys.argv[6]) if len(sys.argv)>6 else 64), sort_keys=True))
