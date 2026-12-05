"""Standard-library shared client; no containers, TaskPilot or molt imports."""

import time
import threading
import random
import urllib.error
import urllib.request
import uuid

from swe_grader.protocol import ProtocolError, check_job, check_request, decode, encode, is_dataset_request, sha


class ClientError(RuntimeError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


class GraderClient:
    """Submit one evaluation and wait for its terminal report.

    Every call carries a fresh request ID and the server never deduplicates, so
    a caller must not repeat a submission it already made.
    """

    def __init__(self, endpoint, *, http_timeout_s=60, wait_timeout_s=1200, poll_interval_s=1.0):
        if not endpoint.startswith(("http://", "https://")) or min(http_timeout_s, wait_timeout_s, poll_interval_s) <= 0:
            raise ValueError("Invalid HTTP client configuration")
        self.endpoint = endpoint.rstrip("/")
        self.http_timeout_s, self.wait_timeout_s = http_timeout_s, wait_timeout_s
        self.poll_interval_s = poll_interval_s
        # Shared /mnt resources are reached through the given internal endpoint, not ambient proxy settings.
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self._receipts = threading.local()

    @property
    def calls(self):
        # An adapter's concurrent evaluations must not mix transport receipts.
        if not hasattr(self._receipts, "calls"):
            self._receipts.calls = []
        return self._receipts.calls

    def call(self, method, path, body=None, *, deadline=None):
        request_id = uuid.uuid4().hex
        headers = {"X-Request-ID": request_id, "Content-Type": "application/json"}
        raw = encode(body) if body is not None else None
        receipt = dict(request_id=request_id, method=method, path=path, request_sha256=sha(raw) if raw else None, status=None)
        self.calls.append(receipt)
        remaining = self.http_timeout_s if deadline is None else min(self.http_timeout_s, deadline - time.monotonic())
        if remaining <= 0:
            raise ClientError("client_deadline", "Client total wait deadline exceeded")
        try:
            request = urllib.request.Request(self.endpoint + path, data=raw, headers=headers, method=method)
            with self.opener.open(request, timeout=remaining) as response:
                data = response.read(1024 * 1024 + 1)
                receipt["status"] = response.status
                if len(data) > 1024 * 1024 or response.headers.get("X-Request-ID") != request_id:
                    raise ProtocolError("response_identity", "Response too large or request ID mismatched", 502)
                value = decode(data)
                if not isinstance(value, dict) or value.get("request_id") != request_id:
                    raise ProtocolError("response_identity", "Response request ID mismatched", 502)
                return value
        except urllib.error.HTTPError as exc:
            receipt["status"] = exc.code
            try:
                value = decode(exc.read(1024 * 1024))
                error = value["error"]
            except (ValueError, KeyError, TypeError):
                error = dict(code="http_error", message=f"HTTP {exc.code}")
            raise ClientError(error.get("code", "http_error"), error.get("message", str(exc))) from exc
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
            raise ClientError("http_connection", str(exc)) from exc

    def evaluate(self, request):
        if is_dataset_request(request):
            raise ProtocolError('request_route', 'Use evaluate_dataset for a dataset request')
        return self._evaluate(request, '/v1/evaluations')

    def evaluate_dataset(self, request):
        if not is_dataset_request(request):
            raise ProtocolError('request_route', 'Dataset request required')
        return self._evaluate(request, '/v1/dataset-evaluations')

    def _evaluate(self, request, path):
        check_request(request)
        deadline = time.monotonic() + self.wait_timeout_s
        job = self.call("POST", path, request, deadline=deadline)
        check_job(job, request)
        job_id = job["job_id"]
        while job["state"] in {"queued", "running"}:
            if time.monotonic() >= deadline:
                raise ClientError("client_deadline", "Grading remains incomplete at client deadline")
            time.sleep(min(self.poll_interval_s * random.uniform(0.8, 1.2), max(0, deadline - time.monotonic())))
            job = self.call("GET", "/v1/evaluations/" + job_id, deadline=deadline)
            check_job(job, request)
            if job["job_id"] != job_id:
                raise ProtocolError("response_identity", "Polling returned a different job", 502)
        return job
