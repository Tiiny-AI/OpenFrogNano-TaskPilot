"""Run one bounded backend call without a shared thread-pool concurrency gate.

The caller admits chains first. Threads live only for their timed backend call;
cancelling the local future does not assert that remote work has stopped.
"""

import asyncio
from contextvars import copy_context
import threading


async def run_blocking(function, *args, **kwargs):
    loop = asyncio.get_running_loop()
    future = loop.create_future()
    context = copy_context()

    def deliver(result, error):
        if not future.done():
            if error is None:
                future.set_result(result)
            else:
                future.set_exception(error)

    def invoke():
        try:
            result, error = context.run(function, *args, **kwargs), None
        except BaseException as exc:
            result, error = None, exc
        try:
            loop.call_soon_threadsafe(deliver, result, error)
        except RuntimeError:
            pass  # A closed loop cannot imply remote cancellation or a retry.

    threading.Thread(target=invoke, name="taskpilot-backend-call", daemon=True).start()
    return await future
