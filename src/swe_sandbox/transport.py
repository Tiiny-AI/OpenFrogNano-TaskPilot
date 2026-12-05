"""Acknowledge SSH authentication before admitting the next connection burst."""
import select
import shlex
import subprocess
import time
import contextlib
import math
import tempfile
import threading
from pathlib import Path

from .spec import PreparationError


def start_authenticated(target, command, *, stop, timeout=30, control=None):
    # The marker precedes exec and stdin consumption. No preparation/result bytes
    # can be buffered behind it until the caller sends the spec via communicate.
    remote = "printf 'SWE_PREPARE_AUTHENTICATED\\n'; exec " + shlex.join(command)
    options = ['-S', str(control), '-o', 'ControlMaster=no', '-o', 'ProxyCommand=false'] if control else []
    proc = subprocess.Popen(['ssh', *options, '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10', target, remote],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if stop.is_set():
                raise PreparationError('Remote launch cancelled before preparation')
            if select.select([proc.stdout], [], [], .1)[0]:
                if proc.stdout.readline() == b'SWE_PREPARE_AUTHENTICATED\n':
                    return proc
                _, err = proc.communicate(timeout=5)
                raise PreparationError('Remote preparation launch failed: ' + err.decode(errors='replace')[-3000:])
        raise PreparationError('Remote preparation authentication timed out')
    except BaseException:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.communicate()
        raise


class SSHConnections:
    """Eight job channels per private master, leaving room for cancellation.

    This bounds transport connections only. It does not own image preparation or
    introduce per-image locks; the workflow remains the sole producer.
    """
    def __init__(self, targets, concurrency):
        self.temporary = tempfile.TemporaryDirectory(prefix='swe-ssh-')
        self.connections = {}
        self.next = {}
        self.lock = threading.Lock()
        try:
            for target in targets:
                entries = self.connections.setdefault(target, [])
                for index in range(math.ceil(concurrency / 8)):
                    path = Path(self.temporary.name) / ('c' + str(len(self.connections)) + '-' + str(index))
                    proc = subprocess.run(['ssh','-M','-N','-f','-S',str(path),'-o','ControlPersist=no',
                        '-o','BatchMode=yes','-o','ConnectTimeout=10',target], capture_output=True, timeout=30)
                    if proc.returncode:
                        raise PreparationError('SSH master startup failed: ' + proc.stderr.decode(errors='replace'))
                    entries.append((path, threading.BoundedSemaphore(8)))
                self.next[target] = 0
        except BaseException:
            self.close()
            raise

    def control(self, target):
        return self.connections[target][0][0]

    @contextlib.contextmanager
    def job(self, target):
        with self.lock:
            entries = self.connections[target]
            path, slot = entries[self.next[target] % len(entries)]
            self.next[target] += 1
        with slot:
            yield path

    def close(self):
        for target, entries in self.connections.items():
            for path, _ in entries:
                subprocess.run(['ssh','-S',str(path),'-O','exit',target], capture_output=True, timeout=15)
        self.temporary.cleanup()
