"""Grin line-delimited Stratum client. One I/O thread serves all devices."""

from __future__ import annotations

import json
import random
import socket
import ssl
import threading
import time
from collections import deque
from dataclasses import dataclass
from urllib.parse import urlsplit

_MAX_LINE = 65536
_MAX_PENDING = 64
_REPLY_TIMEOUT = 30
_KEEPALIVE = 30


class PoolError(RuntimeError):
    """Permanent failure, requiring operator intervention."""


class _Retry(Exception):
    """Transient connection or protocol failure."""


def _uint(value, bits=64):
    return type(value) is int and 0 <= value < 1 << bits


@dataclass(frozen=True)
class Job:
    height: int
    job_id: int
    difficulty: int
    pre_pow: bytes

    @classmethod
    def parse(cls, data):
        if not isinstance(data, dict):
            raise _Retry("missing job")
        fields = [data.get(k) for k in ("height", "job_id", "difficulty")]
        raw = data.get("pre_pow")
        if not all(map(_uint, fields)) or not fields[2]:
            raise _Retry("invalid job parameters")
        if not isinstance(raw, str) or len(raw) != 476:
            raise _Retry("expected 238-byte Grin pre_pow")
        try:
            pre_pow = bytes.fromhex(raw)
        except ValueError:
            raise _Retry("invalid pre_pow hex") from None
        if len(pre_pow) != 238:
            raise _Retry("invalid pre_pow")
        return cls(*fields, pre_pow)

    def header(self, nonce: int) -> bytes:
        if not _uint(nonce):
            raise ValueError("nonce must be an unsigned 64-bit integer")
        return self.pre_pow + nonce.to_bytes(8, "big")


def _endpoint(url):
    try:
        parts = urlsplit(url)
        if (parts.scheme in ("stratum+tcp", "stratum+ssl", "stratum+tls")
                and parts.hostname and parts.port and parts.username is None
                and parts.path in ("", "/") and not parts.query and not parts.fragment
                and not any(c.isspace() or ord(c) < 32 for c in url)):
            return (parts.hostname, parts.port), parts.scheme != "stratum+tcp"
    except ValueError:
        pass
    raise ValueError("use stratum+tls://host:port or stratum+tcp://host:port without credentials")


def _decode(line):
    try:
        msg = json.loads(line.decode("utf-8"))
    except (ValueError, RecursionError):
        raise _Retry("invalid JSON") from None
    if not isinstance(msg, dict) or msg.get("jsonrpc", "2.0") != "2.0":
        raise _Retry("invalid RPC message")
    return msg


class PoolClient:
    """Context manager. Call wait_job(0) for a nonblocking snapshot."""

    def __init__(self, url, login, password="", *, agent="c32miner/0.1", log=print):
        self._address, self._tls = _endpoint(url)
        self._login = {"login": login, "pass": password, "agent": agent}
        self._log = log
        self._stop = threading.Event()
        self._cv = threading.Condition()
        self._queue = deque()
        self._job = None
        self._error = None
        self._stats = dict(connected=False, accepted=0, rejected=0, stale=0,
                           lost=0, pending=0, blocks=0)
        self._thread = threading.Thread(target=self._run, name="grin-stratum", daemon=True)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        self._stop.set()
        self._disconnect()
        if self._thread.is_alive() and threading.current_thread() is not self._thread:
            self._thread.join(timeout=2)

    def stats(self):
        with self._cv:
            return self._stats.copy()

    def wait_job(self, timeout=1.0):
        with self._cv:
            self._cv.wait_for(lambda: self._job is not None or self._error or self._stop.is_set(),
                              timeout)
            if self._error:
                raise PoolError(self._error)
            return self._job

    def submit(self, job, nonce, proof):
        """Queue a locally verified, difficulty-qualified share. True means queued."""
        edges = list(proof)
        if (len(edges) != 42 or not all(_uint(x, 32) for x in edges)
                or any(x >= y for x, y in zip(edges, edges[1:]))):
            raise ValueError("expected 42 strictly increasing unsigned 32-bit edges")
        if not _uint(nonce):
            raise ValueError("nonce must be an unsigned 64-bit integer")
        with self._cv:
            if job is None or job is not self._job:
                self._stats["stale"] += 1
                return False
            if self._stats["pending"] >= _MAX_PENDING:
                self._stats["lost"] += 1
                return False
            self._queue.append((job, nonce, edges))
            self._stats["pending"] += 1
            return True

    def _disconnect(self):
        with self._cv:
            self._stats["connected"] = False
            self._stats["lost"] += self._stats["pending"]
            self._stats["pending"] = 0
            self._job = None
            self._queue.clear()
            self._cv.notify_all()

    def _publish(self, job):
        with self._cv:
            if self._stop.is_set() or job == self._job:
                return
            first = self._job is None
            self._stats["stale"] += len(self._queue)
            self._stats["pending"] -= len(self._queue)
            self._queue.clear()
            self._job = job
            self._cv.notify_all()
        if first:
            self._log(f"Pool ready at height {job.height}, share difficulty {job.difficulty}")

    def _run(self):
        delay = 1
        try:
            while not self._stop.is_set():
                start = time.monotonic()
                try:
                    with socket.create_connection(self._address, timeout=10) as sock:
                        if self._stop.is_set():
                            return
                        if self._tls:
                            context = ssl.create_default_context()
                            with context.wrap_socket(sock, server_hostname=self._address[0]) as tls:
                                self._session(tls)
                        else:
                            self._session(sock)
                    return
                except ssl.SSLCertVerificationError:
                    raise PoolError("TLS certificate verification failed") from None
                except (_Retry, OSError) as exc:
                    reason = str(exc) if isinstance(exc, _Retry) else type(exc).__name__
                finally:
                    self._disconnect()
                if time.monotonic() - start >= 60:
                    delay = 1
                if not self._stop.is_set():
                    self._log(f"Pool disconnected ({reason}), retrying in about {delay}s")
                self._stop.wait(delay * random.uniform(0.8, 1.2))
                delay = min(delay * 2, 60)
        except Exception as exc:
            with self._cv:
                self._error = str(exc) if isinstance(exc, PoolError) else type(exc).__name__
                self._cv.notify_all()

    def _session(self, sock):
        """Track RPCs by id, independent of the order of job pushes and replies."""
        pending = {}
        seq = 0
        authenticated = False
        buffer = bytearray()
        heartbeat = time.monotonic() + _KEEPALIVE

        def send(method, params=None):
            nonlocal seq
            seq += 1
            req = {"id": str(seq), "jsonrpc": "2.0", "method": method, "params": params}
            sock.settimeout(5)
            sock.sendall((json.dumps(req, separators=(",", ":")) + "\n").encode())
            pending[str(seq)] = (method, time.monotonic() + _REPLY_TIMEOUT)

        if self._stop.is_set():
            return
        send("login", self._login)
        while not self._stop.is_set():
            now = time.monotonic()
            if any(now >= deadline for _, deadline in pending.values()):
                raise _Retry("reply timeout")
            if authenticated and now >= heartbeat:
                send("keepalive")
                heartbeat = now + _KEEPALIVE
            with self._cv:
                share = self._queue.popleft() if self._queue else None
            if share:
                job, nonce, edges = share
                send("submit", dict(height=job.height, job_id=job.job_id,
                                    nonce=nonce, edge_bits=32, pow=edges))
            sock.settimeout(0.1)
            try:
                chunk = sock.recv(16384)
            except socket.timeout:
                continue
            if not chunk:
                raise _Retry("connection closed")
            buffer.extend(chunk)
            while b"\n" in buffer:
                line, _, buffer = buffer.partition(b"\n")
                if len(line) > _MAX_LINE:
                    raise _Retry("oversized message")
                if not line.strip():
                    continue
                msg = _decode(line)
                if self._stop.is_set():
                    return
                if msg.get("method") == "job":
                    if authenticated:
                        self._publish(Job.parse(msg.get("params")))
                    continue
                rpc = pending.pop(str(msg.get("id")), None)
                if not rpc:
                    continue
                method = rpc[0]
                if msg.get("method", method) != method:
                    raise _Retry("unexpected response method")
                error = msg.get("error")
                code = error.get("code") if isinstance(error, dict) else None
                result = msg.get("result")
                status = result.lower() if isinstance(result, str) else ""
                ok = error is None and (status == "ok" or result is True)
                if code == -32500 or (method == "login" and not ok and code != -32000):
                    raise PoolError("pool login rejected, check account and credentials")
                if method == "submit":
                    block = error is None and status.startswith("blockfound - ")
                    with self._cv:
                        if self._stop.is_set():
                            return
                        self._stats["pending"] -= 1
                        if ok or block:
                            self._stats["accepted"] += 1
                            self._stats["blocks"] += int(block)
                        elif code == -32503:
                            self._stats["stale"] += 1
                        else:
                            self._stats["rejected"] += 1
                    if block:
                        self._log("Pool reported a block found")
                    elif not ok and code != -32503:
                        reason = ("low difficulty" if code == -32501 else
                                  "invalid proof" if code == -32502 else "unexpected reply")
                        self._log(f"Pool rejected a share ({reason})")
                elif error is not None:
                    raise _Retry("pool RPC error")
                elif method == "login":
                    authenticated = True
                    with self._cv:
                        if self._stop.is_set():
                            return
                        self._stats["connected"] = True
                    send("getjobtemplate")
                elif method == "getjobtemplate":
                    # A push can arrive before this initial response.
                    if self._job is None:
                        self._publish(Job.parse(result))
                elif not ok:
                    raise _Retry("keepalive rejected")
            if len(buffer) > _MAX_LINE:
                raise _Retry("oversized message")
