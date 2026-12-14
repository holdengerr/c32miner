"""Persistent line-oriented Cuckatoo32 solver. See docs/engine.md."""
import argparse
from collections import deque
from contextlib import ExitStack, contextmanager
import hashlib
import json
import math
import mmap
import os
from pathlib import Path
import queue
import struct
import subprocess
import sys
import tempfile
import threading
import uuid

if __package__:
    from .independent import check, require
else:
    from independent import check, require

BIN = Path(__file__).resolve().parent / "bin"
WINDOWS = os.name == "nt"
SLOTS_SIZE = 3 << 25


def keys(header):
    digest = hashlib.blake2b(bytes.fromhex(header), digest_size=32).digest()
    return [f"{word:016x}" for word in struct.unpack("<4Q", digest)]


def slot_options(stack):
    if WINDOWS:
        name = "C32_" + uuid.uuid4().hex
        stack.enter_context(mmap.mmap(-1, SLOTS_SIZE, tagname=name))
        return dict(env=dict(os.environ, C32_MAPPING115=name))
    fd = os.memfd_create("c32")
    stack.callback(os.close, fd)
    os.ftruncate(fd, SLOTS_SIZE)
    return dict(env=dict(os.environ, C32_MAPPING115=str(fd)), pass_fds=(fd,))


@contextmanager
def child(command, options):
    p = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         text=True, encoding="ascii", bufsize=1, **options)
    try:
        yield p
    finally:
        if p.poll() is None:
            p.kill()
        p.wait()
        p.stdin.close()
        p.stdout.close()


def feed(stream, tag, events, limit=None):
    try:
        for line in stream:
            if limit:
                limit.acquire()
            events.put((tag, line))
        events.put((tag, None))
    except Exception as err:
        events.put(("error", err))


def finish(row, idx, header, tail, folder, cpu):
    require(row["index"] == idx, "GPU stream out of order")
    counts = row["counts"]
    require(0 < len(counts) <= 128 and (len(counts) == 128 or counts[-1] == 0)
            and all(type(n) is int and 0 <= n <= 2**32 for n in counts)
            and all(a >= b for a, b in zip(counts, counts[1:])), "invalid GPU counts")
    require(math.isfinite(row["gpu_ms"]) and row["gpu_ms"] >= 0, "invalid GPU timing")
    n = counts[-1]
    if tail:
        require(12*n + 64 <= 1 << 25, "tail does not fit slot")
        print(f"{idx}-{n}", file=tail.stdin, flush=True)
        line = tail.stdout.readline()
        require(line, "CPU tail exited early")
        record = json.loads(line)
        proofs, summary = record["proofs"], record["tail"]
    else:
        path = Path(folder) / f"{idx}.bin"
        require(path.stat().st_size == 4*n, "tail file size mismatch")
        result = subprocess.run([cpu, path, *keys(header)], capture_output=True, text=True)
        require(result.returncode == 0, f"CPU tail failed: {result.stderr}")
        path.unlink()
        proofs = [json.loads(line)["proof"] for line in result.stdout.splitlines()]
        summary = json.loads(result.stderr)
    require(summary["records"] == n and summary["proofs"] == len(proofs),
            "CPU tail accounting mismatch")
    check(header, proofs)
    return sorted(proofs)


def run(backend):
    single = backend == "single"
    suffix = ".exe" if WINDOWS else ""
    binary = BIN / (backend + suffix)
    cpu = BIN / (backend + "-tail" + suffix)
    if not binary.is_file() or not cpu.is_file():
        raise RuntimeError(f"Build first with python engine/build.py --backend {backend}")
    with ExitStack() as stack:
        options = slot_options(stack) if single else {}
        folder = "-" if single else stack.enter_context(tempfile.TemporaryDirectory(prefix="c32-"))
        gpu = stack.enter_context(child([binary, "128", folder], options))
        tail = stack.enter_context(child([cpu, "--stream"], options)) if single else None
        events = queue.Queue()
        capacity = threading.Semaphore(8)
        # Bound both the input buffer and outstanding native requests. The single
        # backend has three slots which must never wrap into a live CPU read.
        # Use a separate reader to avoid holding the interpreter's stdin lock
        # if the native worker fails while the client still has the pipe open.
        reader = os.fdopen(os.dup(sys.stdin.fileno()), encoding="utf-8")
        for args in [(reader, "job", events, capacity), (gpu.stdout, "gpu", events)]:
            threading.Thread(target=feed, args=args, daemon=True).start()
        queued, pending = deque(), deque()
        eof, sent = False, 0
        while True:
            send_pair = not single and len(pending) <= 2 and len(queued) == 1
            try:
                tag, line = events.get(timeout=0.05 if send_pair and not eof else None)
            except queue.Empty:
                tag, line = "pad", None
            if tag == "error":
                raise line
            if tag == "job":
                if line is None:
                    eof = True
                else:
                    task, header = line.split()
                    require(0 < len(header) <= 8192, "expected 1 to 4096 bytes of header hex")
                    queued.append((task, header))
            if tag == "gpu":
                if line is None:
                    require(gpu.wait() == 0 and eof and not pending and not queued,
                            "GPU stopped before completing the stream")
                    if tail:
                        tail.stdin.close()
                        require(not tail.stdout.read() and tail.wait() == 0, "CPU stream failed")
                    return
                require(pending, "unexpected GPU result")
                idx, task, header = pending.popleft()
                row = json.loads(line)
                proofs = finish(row, idx, header, tail, folder, cpu)
                if task is not None:
                    print(json.dumps(dict(id=task, proofs=proofs, gpu_ms=row["gpu_ms"])), flush=True)

            while queued and len(pending) <= (1 if single else 2):
                if not single and len(queued) == 1:
                    if not eof and tag != "pad":
                        break
                    queued.append((None, queued[0][1]))
                for _ in range(1 if single else 2):
                    task, header = queued.popleft()
                    if task is not None:
                        capacity.release()
                    print(*keys(header), file=gpu.stdin, flush=True)
                    pending.append((sent, task, header))
                    sent += 1
            if eof and not queued and not gpu.stdin.closed:
                gpu.stdin.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["single", "dual"], default="single")
    try:
        run(parser.parse_args().backend)
    except (OSError, RuntimeError, KeyError, ValueError) as exc:
        sys.exit(f"C32 worker: {exc}")
