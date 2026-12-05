"""In-process job state for the single grader instance; no persistence."""

from collections import deque
import threading
import time
import uuid

from swe_grader.protocol import ProtocolError, binding, check_job

TERMINAL = ("completed", "error")


class Job:
    """One submitted grading job, held only in memory."""

    def __init__(self, job_id, request, snapshot, created, queue_deadline=None):
        self.job_id, self.request, self.snapshot = job_id, request, snapshot
        self.created = self.updated = created
        self.state, self.report = "queued", None
        self.queue_deadline = queue_deadline


class JobQueue:
    """FIFO jobs guarded by one condition, which is also the only lock.

    Reports are immutable once stored: readers receive the stored objects
    without copying, so nothing may mutate a report after finish().
    """

    def __init__(self, *, report_retention_s=3600, clock=time.monotonic, wall_clock=time.time,
                 expire_report=None):
        if report_retention_s < 0:
            raise ValueError("report_retention_s must not be negative")
        self.report_retention_s = report_retention_s
        self.clock, self.wall_clock = clock, wall_clock
        self.expire_report = expire_report
        self.wake = threading.Condition()
        self.jobs = {}
        self.pending = deque()
        self.terminal = deque()

    def add(self, request, snapshot, *, queue_deadline=None):
        now = self.wall_clock()
        job = Job(uuid.uuid4().hex, request, snapshot, now, queue_deadline)
        with self.wake:
            self.jobs[job.job_id] = job
            self.pending.append(job.job_id)
            self.wake.notify_all()
        return job

    def claim(self):
        with self.wake:
            return self._claim()

    def claim_or_wait(self, timeout):
        # Claiming and waiting share the condition lock, so a job added between
        # an empty claim and the wait still wakes this caller. Other waiters can
        # take the job first, so re-claim after every wake until the deadline.
        deadline = self.clock() + timeout
        with self.wake:
            while True:
                job = self._claim()
                if job is not None:
                    return job
                remaining = deadline - self.clock()
                if remaining <= 0 or not self.wake.wait(remaining):
                    return None

    def _claim(self):
        self._expire_queued()
        while self.pending:
            job = self.jobs.get(self.pending.popleft())
            if job is not None and job.state == "queued":
                job.state, job.updated = "running", self.wall_clock()
                return job
        return None

    def finish(self, job_id, report):
        with self.wake:
            job = self.jobs.get(job_id)
            if job is None:
                raise ProtocolError("job_not_found", "Unknown job ID", 404)
            if job.state != "running":
                raise RuntimeError(f"Job {job_id} is not running; refusing a second result")
            self._store_result(job, report)

    def _store_result(self, job, report):
        state = "error" if report.get("error") else "completed"
        check_job(dict(schema_version=1, job_id=job.job_id, binding=binding(job.request), state=state, report=report),
                  job.request)
        job.state, job.report, job.updated = state, report, self.wall_clock()
        self.terminal.append((self.clock() + self.report_retention_s, job.job_id))
        self._evict()

    def _expire_queued(self):
        if self.expire_report is None:
            return
        now = self.clock()
        pending = deque()
        while self.pending:
            job = self.jobs.get(self.pending.popleft())
            if job is None or job.state != 'queued':
                continue
            if job.queue_deadline is not None and now >= job.queue_deadline:
                self._store_result(job, self.expire_report(job))
            else:
                pending.append(job.job_id)
        self.pending = pending

    def expire_queued(self):
        """Expire under the same lock used by claim; a queued job never executes late."""
        with self.wake:
            self._expire_queued()

    def next_expiration(self):
        with self.wake:
            return min((job.queue_deadline for job in self.jobs.values()
                        if job.state == 'queued' and job.queue_deadline is not None), default=None)

    def document(self, job_id):
        with self.wake:
            job = self.jobs.get(job_id)
            if job is None:
                raise ProtocolError("job_not_found", "Unknown job ID", 404)
            return dict(schema_version=1, job_id=job.job_id, binding=binding(job.request), state=job.state,
                        created_at=job.created, updated_at=job.updated, report=job.report)

    def unfinished(self):
        with self.wake:
            return [job for job in self.jobs.values() if job.state not in TERMINAL]

    def counts(self):
        with self.wake:
            return dict(queued=sum(job.state == "queued" for job in self.jobs.values()),
                        running=sum(job.state == "running" for job in self.jobs.values()))

    def evict(self):
        with self.wake:
            self._evict()

    def _evict(self):
        now = self.clock()
        while self.terminal and self.terminal[0][0] <= now:
            self.jobs.pop(self.terminal.popleft()[1], None)

    def notify(self):
        with self.wake:
            self.wake.notify_all()

    def clear(self):
        with self.wake:
            self.jobs.clear()
            self.pending.clear()
            self.terminal.clear()
