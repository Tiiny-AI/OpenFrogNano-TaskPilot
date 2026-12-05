"""Per-round teacher episode admission, inside the existing task window W."""

import asyncio
from collections import deque
import logging
import time


class TeacherAdmission:
    """Shared capacity with follow-up episodes ahead of queued initial RPCs.

    Each of the two priority levels is FIFO. After nine consecutive follow-up
    grants, a waiting initial gets the next slot. Granted slots and active
    episodes are never preempted; only callers still waiting can be passed.

    Calls are created only after admission, so neither the HTTP timeout nor the
    remote episode deadline includes local queueing. No worker task or new task
    chain is created here; every waiter already occupies one place in W.
    """

    MAX_FOLLOWUP_BURST = 9

    def __init__(self, limit, events, *, started):
        if limit < 0:
            raise ValueError('Teacher capacity must not be negative')
        self.limit = limit
        self._available = limit
        self._waiters = (deque(), deque())  # Follow-ups first, initial second.
        self._followup_streak = 0
        self.events = events
        self.started = started
        self.active = self.waiting = self.peak_active = self.peak_waiting = 0
        self.dispatched = self.finished = self.cancelled_waiters = 0
        self.queue_wait_seconds = self.execution_seconds = 0.0

    def _wake_waiters(self):
        followups, initials = self._waiters
        while self._available:
            for queue in self._waiters:
                while queue and queue[0].done():
                    queue.popleft()
            if not followups and not initials:
                break
            initial = bool(initials) and (
                not followups or self._followup_streak >= self.MAX_FOLLOWUP_BURST)
            waiter = (initials if initial else followups).popleft()
            # Count grants, not completions. Cap the streak so an initial
            # arriving after follow-up-only traffic gets the next free slot.
            self._followup_streak = (0 if initial else
                min(self._followup_streak + 1, self.MAX_FOLLOWUP_BURST))
            self._available -= 1  # Reserve before the coroutine resumes.
            waiter.set_result(None)

    async def _acquire(self, stage):
        waiter = asyncio.get_running_loop().create_future()
        queue = self._waiters[int(stage == 'initial')]
        queue.append(waiter)
        self._wake_waiters()
        try:
            await waiter
        except BaseException:
            if waiter.done() and not waiter.cancelled():
                # Cancelled after being granted, but before entering the RPC.
                self._available += 1
            else:
                waiter.cancel()
            try:
                queue.remove(waiter)
            except ValueError:
                pass  # Already granted or skipped by another release.
            self._wake_waiters()
            raise

    def _release(self):
        self._available += 1
        self._wake_waiters()

    def _event(self, event, stage, task_id, revision, **details):
        self.events.append(dict(stage='teacher_admission', event=event,
            episode_stage=stage, task_id=task_id, revision=revision,
            elapsed_seconds=time.monotonic()-self.started,
            active=self.active, waiting=self.waiting, limit=self.limit, **details))
        logging.getLogger(__name__).info(
            'teacher_episode=%s task=%s revision=%s phase=%s active=%s/%s waiting=%s %s',
            event, task_id, revision, stage, self.active, self.limit, self.waiting, details)

    async def run(self, stage, task_id, revision, call):
        queued = time.monotonic()
        self.waiting += 1
        self.peak_waiting = max(self.peak_waiting, self.waiting)
        self._event('queued', stage, task_id, revision)
        try:
            await self._acquire(stage)
        except BaseException:
            self.waiting -= 1
            self.cancelled_waiters += 1
            self._event('cancelled', stage, task_id, revision,
                        queue_wait_seconds=time.monotonic()-queued)
            raise
        self.waiting -= 1
        self.active += 1
        self.peak_active = max(self.peak_active, self.active)
        self.dispatched += 1
        begin = time.monotonic()
        wait = begin-queued
        self.queue_wait_seconds += wait
        try:
            self._event('started', stage, task_id, revision, queue_wait_seconds=wait)
            return await call()
        finally:
            duration = time.monotonic()-begin
            self.execution_seconds += duration
            self.active -= 1
            self.finished += 1
            self._release()
            self._event('finished', stage, task_id, revision, duration_seconds=duration)

    def summary(self):
        return dict(queue_policy='followup_first_fifo_9_to_1',
            max_followup_burst=self.MAX_FOLLOWUP_BURST,
            max_teacher_episodes=self.limit, peak_active=self.peak_active,
            peak_waiting=self.peak_waiting, active=self.active, waiting=self.waiting,
            dispatched=self.dispatched, finished=self.finished,
            cancelled_waiters=self.cancelled_waiters,
            queue_wait_seconds=self.queue_wait_seconds, execution_seconds=self.execution_seconds)
