"""Single-instance grading service holding every job in memory."""

import fcntl
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import logging
from pathlib import Path
import queue
import select
import socket
import threading
import time

from swe_grader.jobs import JobQueue
from swe_grader.protocol import ProtocolError, ID, binding, check_request, decode, encode, is_dataset_request, shape

logger = logging.getLogger(__name__)


def failure_report(job_id, request, code, message, retryable=True):
    return dict(schema_version=1, job_id=job_id, binding=binding(request), execution=request["execution"],
                patch_sha256=request["patch_ref"]["sha256"] if request["patch_ref"] else None,
                success=None, outcome="execution_error", tests=[], logs=[],
                error=dict(code=code, message=message, category="infra_error", retryable=retryable))


class JobManager:
    # workers=64 is the measured default for the grading node (see docs/04 §11);
    # a run may set another value in service.toml.
    def __init__(self, loader, executor, *, workers=64, queue_timeout_s=300, max_timeout_s=900, max_cpus=2,
                 max_memory_mb=4096, report_retention_s=3600, instance_lock=None, dataset_queue_timeout_s=60):
        self.loader, self.executor = loader, executor
        self.queue_timeout_s = queue_timeout_s
        self.dataset_queue_timeout_s = dataset_queue_timeout_s
        self.limits = dict(timeout_s=max_timeout_s, cpus=max_cpus, memory_mb=max_memory_mb)
        self.queue = JobQueue(report_retention_s=report_retention_s,
            expire_report=lambda job: failure_report(job.job_id, job.request, 'queue_timeout', 'Job exceeded queue wait limit'))
        self.stop = threading.Event()
        self.expected_workers = workers
        # Frozen (kind, id, revision) digests, pinned for this service lifetime.
        self.pinned_resources = {}
        self.cleanup_failures = {}
        self.lock_handle = None
        self.threads = []
        if instance_lock is not None:
            self.acquire_instance_lock(instance_lock)
        try:
            self.clean_orphans()
            for _ in range(workers):
                thread = threading.Thread(target=self.worker, daemon=False)
                thread.start()
                self.threads.append(thread)
            self.queue_monitor = threading.Thread(target=self.expire_queued, daemon=False, name='grader-queue-deadline')
            self.queue_monitor.start()
        except BaseException:
            self.release_instance_lock()
            raise

    # --- process identity and orphan containers -------------------------------

    def acquire_instance_lock(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        handle = open(path, 'a')
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            handle.close()
            raise RuntimeError('Another grader holds the instance lock ' + str(path)) from exc
        self.lock_handle = handle

    def release_instance_lock(self):
        handle, self.lock_handle = self.lock_handle, None
        if handle is not None:
            handle.close()

    def clean_orphans(self):
        lister = getattr(self.executor, 'orphan_job_ids', None)
        if lister is None:
            return
        try:
            job_ids = lister()
        except Exception as exc:
            logger.error('Skipping orphan container scan: %s', exc)
            return
        for job_id in job_ids:
            try:
                self.executor.cleanup_job(job_id)
            except Exception as exc:
                # A leaked container is cheaper than refusing to grade at all.
                logger.error('Unconfirmed orphan container cleanup job_id=%s error=%s', job_id, exc)

    # --- intake ---------------------------------------------------------------

    def submit(self, request):
        submitted = time.monotonic()
        check_request(request)
        if any(request["execution"][key] > value for key, value in self.limits.items()):
            raise ProtocolError("execution_limit", "Execution budget exceeds service limits", 422)
        with self.queue.wake:
            self._check_accepting()
        snapshot = self.loader.load(request)
        if hasattr(self.executor, "validate"):
            self.executor.validate(snapshot)
        with self.queue.wake:
            # The queue condition lock is re-entrant, so these checks and the
            # enqueue share one critical section with request_stop(): a resource
            # load already in flight cannot enqueue after a stop.
            self._check_accepting()
            self._pin_resources(request)
            timeout = (min(self.queue_timeout_s, self.dataset_queue_timeout_s)
                       if is_dataset_request(request) else self.queue_timeout_s)
            job = self.queue.add(request, snapshot, queue_deadline=submitted + timeout)
        return self.queue.document(job.job_id)

    def _pin_resources(self, request):
        if is_dataset_request(request):
            # DatasetResourceLoader freezes all published resource bytes at startup.
            return
        for kind, field in (("environment", "environment_id"), ("grading", "resource_id")):
            ref = request[kind + "_ref"]
            identity = (kind, ref[field], ref["revision"])
            known = self.pinned_resources.setdefault(identity, ref["sha256"])
            if known != ref["sha256"]:
                raise ProtocolError("resource_revision_conflict", "Frozen resource revision has other content", 422)

    def _check_accepting(self):
        # Called under the queue lock. Any surviving worker keeps the service
        # useful; only a pool with no worker left refuses new jobs.
        if self.stop.is_set():
            raise ProtocolError("service_stopping", "Grader is stopping; no new jobs accepted", 503)
        if not any(thread.is_alive() for thread in self.threads):
            raise ProtocolError("service_degraded", "No grader worker is alive", 503)

    def document(self, job_id):
        return self.queue.document(job_id)

    def readiness(self):
        alive = sum(thread.is_alive() for thread in self.threads)
        counts = self.queue.counts()
        return dict(ready=not self.stop.is_set() and alive == self.expected_workers,
                    workers_alive=alive, workers_expected=self.expected_workers,
                    queue_depth=counts["queued"], running=counts["running"])

    # --- workers --------------------------------------------------------------

    def expire_queued(self):
        # Separate from workers so deadlines fire even when every worker is busy.
        with self.queue.wake:
            while not self.stop.is_set():
                self.queue.expire_queued()
                deadline = self.queue.next_expiration()
                delay = 1.0 if deadline is None else min(1.0, max(0, deadline - time.monotonic()))
                self.queue.wake.wait(delay)

    def worker(self):
        while not self.stop.is_set():
            try:
                job = self.queue.claim_or_wait(1.0)
            except Exception:
                # Job bookkeeping failed: retire this worker instead of
                # restarting into the same state. It holds no job here.
                logger.exception('Grader worker stopped during claim')
                return
            if job is None:
                self.queue.evict()
                continue
            try:
                self._publish(job, self.run_job(job))
            except Exception:
                logger.exception('Grader worker stopped while finishing job %s', job.job_id)
                return

    def run_job(self, job):
        try:
            return self.executor.execute(job.job_id, job.request, job.snapshot, stop_event=self.stop)
        except Exception as exc:
            report = failure_report(job.job_id, job.request, 'executor_error', str(exc), retryable=False)
            try:
                self.executor.cleanup_job(job.job_id)
                report['cleanup_error'] = None
            except Exception as cleanup_exc:
                report = failure_report(job.job_id, job.request, 'cleanup_error', str(cleanup_exc), retryable=False)
                report['cleanup_error'] = str(cleanup_exc)
            return report

    def _publish(self, job, report):
        try:
            self.queue.finish(job.job_id, report)
        except ProtocolError as exc:
            # The executor built a report the protocol rejects: a defect, not a
            # client error. Answer the poller instead of leaking a running job.
            logger.exception('Executor produced an invalid report job_id=%s', job.job_id)
            self.queue.finish(job.job_id, failure_report(job.job_id, job.request, 'executor_error',
                                                         f'Executor produced an invalid report: {exc}', retryable=False))

    # --- shutdown -------------------------------------------------------------

    def request_stop(self):
        with self.queue.wake:
            self.stop.set()
        self.queue.notify()

    def close(self):
        self.request_stop()
        self.queue_monitor.join()
        for thread in self.threads:
            thread.join()
        # Nobody can query a stopped service, so only container cleanup remains.
        for job in self.queue.unfinished():
            try:
                self.executor.cleanup_job(job.job_id)
            except Exception as exc:
                self.cleanup_failures[job.job_id] = str(exc)
                logger.error('Unconfirmed container cleanup job_id=%s error=%s', job.job_id, exc)
            else:
                self.cleanup_failures.pop(job.job_id, None)
        if self.cleanup_failures:
            raise RuntimeError(
                f"Container cleanup unconfirmed for {sorted(self.cleanup_failures)}; instance lock remains held")
        self.queue.clear()
        self.release_instance_lock()


class Server(ThreadingHTTPServer):
    """HTTP service with a bounded pool per request class.

    A submission validates resources and may read the shared disk for seconds;
    a query is an in-memory lookup. Separate pools mean a burst of submissions
    can never delay a poll, and full pools queue connections instead of dropping
    them: only the queue bounds and the kernel backlog refuse a client. Handler
    threads are drained before the instance lock is released, so a stale handler
    cannot act after a replacement instance starts.
    """

    daemon_threads = False
    request_queue_size = 512
    classify_timeout_s = 0.25

    def __init__(self, address, manager, *, max_body_bytes=65536, submit_pool=256, query_pool=32,
                 submit_queue_size=2048, query_queue_size=1024):
        self.manager, self.max_body_bytes = manager, max_body_bytes
        self.submit_queue = queue.Queue(submit_queue_size)
        self.query_queue = queue.Queue(query_queue_size)
        self.counters = dict(refused_connections=0)
        self.lock = threading.Lock()
        self.drained = False
        super().__init__(address, Handler)
        self.pool = []
        for name, work, size in (("submit", self.submit_queue, submit_pool),
                                 ("query", self.query_queue, query_pool)):
            for index in range(size):
                thread = threading.Thread(target=self.serve, args=(work,), daemon=False,
                                          name=f"grader-{name}-{index}")
                thread.start()
                self.pool.append((thread, work))

    def serve(self, work):
        while True:
            item = work.get()
            if item is None:
                return
            try:
                self.process_request_thread(*item)
            except Exception:
                logger.exception('Grader handler failed')

    def process_request(self, request, client_address):
        try:
            self.classify(request).put_nowait((request, client_address))
        except queue.Full:
            with self.lock:
                self.counters["refused_connections"] += 1
            request.close()

    def classify(self, request):
        # Queries are answered from memory; anything else may read the shared
        # disk. Routing needs the request line, which a client sends right after
        # connecting: wait briefly for it instead of guessing, so a burst of
        # submissions can never swallow a poll. An unidentified request goes to
        # the submission pool, which is slower but never wrong.
        if not select.select([request], [], [], self.classify_timeout_s)[0]:
            return self.submit_queue
        try:
            head = request.recv(4, socket.MSG_PEEK)
        except OSError:
            return self.submit_queue
        return self.query_queue if head.startswith(b"GET ") else self.submit_queue

    def stats(self):
        return dict(refused_connections=self.counters["refused_connections"],
                    submit_queue=self.submit_queue.qsize(), query_queue=self.query_queue.qsize())

    def server_close(self):
        # Stop accepting first, then let every queued connection finish: a
        # shutdown must not lose a request that was already accepted.
        super().server_close()
        if self.drained:
            return
        self.drained = True
        for _, work in self.pool:
            work.put(None)
        for thread, _ in self.pool:
            thread.join()


class Handler(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(60)

    def log_message(self, *_):
        pass

    def respond(self, status, value, request_id):
        raw = encode(dict(value, request_id=request_id))
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("X-Request-ID", request_id)
        self.end_headers()
        self.wfile.write(raw)

    def handle_api(self, submit=False):
        try:
            self._handle_api(submit)
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            return

    def _handle_api(self, submit=False):
        request_id = self.headers.get("X-Request-ID", "")
        try:
            shape(request_id, ID, "X-Request-ID")
            if not submit and self.path == "/healthz":
                self.respond(200, dict(schema_version=1, status="ok"), request_id)
                return
            if submit and self.path in {"/v1/evaluations", "/v1/dataset-evaluations"}:
                if self.headers.get("Content-Type", "").split(";")[0] != "application/json" or self.headers.get("Transfer-Encoding"):
                    raise ProtocolError("content_type", "Send JSON with Content-Length")
                try:
                    size = int(self.headers.get("Content-Length", "0"))
                except ValueError as exc:
                    raise ProtocolError("body_size", "Invalid Content-Length") from exc
                if not 0 < size <= self.server.max_body_bytes:
                    raise ProtocolError("body_size", "Request body exceeds limit or is empty", 413)
                raw = self.rfile.read(size)
                if len(raw) != size:
                    raise ProtocolError("incomplete_body", "Incomplete request body")
                request = decode(raw)
                if is_dataset_request(request) != (self.path == "/v1/dataset-evaluations"):
                    raise ProtocolError('request_route', 'Request kind does not match endpoint')
                self.respond(202, self.server.manager.submit(request), request_id)
            elif not submit and self.path.startswith("/v1/evaluations/"):
                job_id = self.path.removeprefix("/v1/evaluations/")
                shape(job_id, ID, "job_id")
                self.respond(200, self.server.manager.document(job_id), request_id)
            else:
                raise ProtocolError("route", "Unknown route", 404)
        except ProtocolError as exc:
            self.respond(exc.status, dict(schema_version=1, error=dict(code=exc.code, message=str(exc), retryable=exc.status in {503})), request_id)
        except (BrokenPipeError, ConnectionResetError):
            return
        except Exception as exc:
            try:
                self.respond(503, dict(schema_version=1, error=dict(code="service_error", message=str(exc), retryable=True)), request_id)
            except (BrokenPipeError, ConnectionResetError, TimeoutError):
                return

    def do_GET(self):
        self.handle_api()

    def do_POST(self):
        self.handle_api(submit=True)
