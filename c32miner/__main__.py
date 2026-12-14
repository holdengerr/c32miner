"""C32Miner — Grin Cuckatoo32 CUDA client."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import queue
import secrets
import signal
import struct
import subprocess
import sys
import threading
import time

from engine.independent import check
from .pool import PoolClient

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = json.loads((ROOT / "c32miner/fixtures.json").read_text())
MASK = (1 << 64) - 1


def difficulty(proof):
    h = hashlib.blake2b(struct.pack("<42I", *proof), digest_size=32).digest()
    return min(MASK, (1 << 64) // max(1, int.from_bytes(h[:8], "big")))


def inventory():
    fields = "index,uuid,name,compute_cap,memory.free,memory.total"
    rows = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=" + fields, "--format=csv,noheader,nounits"],
        text=True, timeout=15)
    return {r[0]: r[1:] for r in csv.reader(rows.splitlines(), skipinitialspace=True) if r}


def select(cards, ids):
    requested = ids.split(",")
    if len(requested) not in (1, 2) or len(set(requested)) != len(requested):
        raise ValueError("select one card or a distinct peer pair, e.g. --devices 0,1")
    uuids = []
    for index in requested:
        if index not in cards:
            raise ValueError(f"GPU {index!r} unavailable. Run python -m c32miner devices")
        uuid, name, cap, free, total = cards[index]
        if float(cap) < 7 or int(free) < 12000:
            raise ValueError(f"GPU {index} needs compute 7.0+ and more free memory "
                             f"(found {cap}, {free} MiB free). Recommend 16 GB cards.")
        print(f"GPU {index}  {name}  SM {cap}  {free}/{total} MiB free", flush=True)
        uuids.append(uuid)
    return uuids


class Worker:
    def __init__(self, devices):
        self.width = len(devices)
        backend = "single" if self.width == 1 else "dual"
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(devices))
        env.pop("C32_PASSWORD", None)
        self.process = subprocess.Popen(
            [sys.executable, "-B", str(ROOT / "engine/worker.py"), "--backend", backend],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env,
            start_new_session=os.name != "nt",
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0)
        self.lines = queue.Queue()
        threading.Thread(target=self.read, daemon=True).start()

    def read(self):
        try:
            for line in self.process.stdout:
                self.lines.put(line)
        finally:
            self.lines.put(None)

    def send(self, index, header):
        print(index, header, file=self.process.stdin, flush=True)

    def result(self):
        try:
            line = self.lines.get(timeout=120)
        except queue.Empty:
            raise RuntimeError("No solver result for 120 seconds") from None
        if not line:
            raise RuntimeError("Solver exited early. Check build, available memory and driver.")
        return json.loads(line)

    def close(self):
        p = self.process
        try:
            p.stdin.close()
        except BrokenPipeError:
            pass
        try:
            p.wait(timeout=12)
        except subprocess.TimeoutExpired:
            if os.name == "nt":
                subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"], check=False)
            else:
                os.killpg(p.pid, signal.SIGKILL)
            p.wait(timeout=5)
        finally:
            p.stdout.close()
        if p.returncode:
            raise RuntimeError(f"Worker exited with code {p.returncode}")


def offline(index, test):
    if test:
        return FIXTURES[index]["header_hex"]
    return FIXTURES[0]["header_hex"][:-16] + f"{index:016x}"


def solve(worker, count=None, test=False, pool=None):
    start = last = time.monotonic()
    sent = done = cycles = obsolete = 0
    pending = {}
    nonce = secrets.randbits(64)
    while done != count:
        while (len(pending) <= worker.width and (count is None or sent < count)):
            job = pool.wait_job(0 if pending else 1) if pool else None
            if pool and job is None:
                if pending:
                    break
                continue
            for _ in range(worker.width):
                if sent == count:
                    break
                header = job.header(nonce).hex() if job else offline(sent, test)
                worker.send(sent, header)
                pending[str(sent)] = (job, nonce, header)
                nonce = (nonce + 1) & MASK
                sent += 1
        row = worker.result()
        job, n, header = pending.pop(row["id"])
        proofs = check(header, row["proofs"])
        if test and proofs != check(header, FIXTURES[int(row["id"])]["proofs"]):
            raise RuntimeError(f"Proof set mismatch for fixture {row['id']}")
        if pool:
            if pool.wait_job(0) is not job:
                obsolete += 1
            else:
                for proof in proofs:
                    if difficulty(proof) >= job.difficulty:
                        pool.submit(job, n, proof)
        cycles += len(proofs)
        done += 1
        now = time.monotonic()
        if now - last >= 15 or done == count:
            elapsed = now - start
            stats = "" if not pool else f" obsolete_graphs={obsolete} " + " ".join(
                f"{k}={v}" for k, v in pool.stats().items())
            print(f"{done} graphs in {elapsed:.3f}s  {done/elapsed:.4f} graphs/s  "
                  f"verified_cycles={cycles}{stats}", flush=True)
            last = now


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", action="version", version="C32Miner 0.1.0")
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("devices", help="list NVIDIA indices and memory")
    for name in ("selftest", "benchmark", "mine"):
        cmd = commands.add_parser(name)
        cmd.add_argument("--devices", default="0", help="nvidia-smi index or pair, e.g. 0,1")
        if name == "benchmark":
            cmd.add_argument("--graphs", default=60, type=int)
        if name == "mine":
            cmd.add_argument("--pool", required=True, help="stratum+tls://HOST:PORT")
            cmd.add_argument("--user", required=True, help="pool login, password via C32_PASSWORD")
    args = parser.parse_args()
    cards = inventory()
    if args.action == "devices":
        for i, (_, name, cap, free, total) in cards.items():
            print(f"{i}  {name}  SM {cap}  {free}/{total} MiB free")
        return
    devices = select(cards, args.devices)
    test = args.action == "selftest"
    count = len(FIXTURES) if test else getattr(args, "graphs", None)
    if count is not None and (count < 1 or count % len(devices)):
        parser.error("use a positive graph count divisible by the number of GPUs")
    client = None
    if args.action == "mine":
        client = PoolClient(args.pool, args.user, os.getenv("C32_PASSWORD", ""))
    worker = Worker(devices)
    try:
        if client:
            with client:
                solve(worker, pool=client)
        else:
            solve(worker, count, test)
    finally:
        worker.close()
    if test:
        print("PASS — all four expected proof sets matched")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError) as error:
        sys.exit(f"C32Miner: {error}")
