"""Run a local Grin Stratum round trip on GPU 0 with python -m tests.loopback."""

import json
import socket
import time
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

from c32miner.__main__ import FIXTURES, Worker, inventory, select, solve
from c32miner.pool import PoolClient
from engine.independent import check


HEADER = FIXTURES[0]["header_hex"]
NONCE = int(HEADER[-16:], 16)
TEMPLATE = dict(height=int(HEADER[4:20], 16), job_id=17, difficulty=1,
                pre_pow=HEADER[:-16])


def serve(listener):
    """Accept only valid C32 proofs for our four consecutive nonces."""
    shares = set()
    sock, _ = listener.accept()
    with sock, sock.makefile("rb") as reader:
        sock.settimeout(65)
        for line in reader:
            msg = json.loads(line)
            method = msg["method"]
            params = msg["params"]
            result = "ok"
            if method == "login":
                if params["login"] != "loopback" or params["pass"] != "":
                    raise AssertionError("Expected the local test account")
            elif method == "getjobtemplate":
                result = TEMPLATE
            elif method == "submit":
                nonce = params["nonce"]
                if (params["edge_bits"] != 32 or params["height"] != TEMPLATE["height"]
                        or params["job_id"] != TEMPLATE["job_id"] or nonce not in range(NONCE, NONCE + 4)):
                    raise AssertionError("Unexpected submission parameters")
                header = TEMPLATE["pre_pow"] + f"{nonce:016x}"
                proof, = check(header, [params["pow"]])
                if (nonce, proof) in shares:
                    raise AssertionError("Duplicate proof")
                shares.add((nonce, proof))
            elif method != "keepalive":
                raise AssertionError(f"Unexpected RPC method {method}")
            response = dict(jsonrpc="2.0", id=msg["id"], method=method,
                            result=result, error=None)
            sock.sendall((json.dumps(response) + "\n").encode())
    return shares


def main():
    expected = check(HEADER, FIXTURES[0]["proofs"])
    if not expected:
        raise AssertionError("First fixture must include a solution")
    worker = Worker(select(inventory(), "0"))
    try:
        with socket.socket() as listener, ThreadPoolExecutor(max_workers=1) as executor:
            listener.bind(("127.0.0.1", 0))
            listener.listen(1)
            listener.settimeout(10)
            url = f"stratum+tcp://127.0.0.1:{listener.getsockname()[1]}"
            server = executor.submit(serve, listener)
            with PoolClient(url, "loopback") as client:
                if client.wait_job(5) is None:
                    raise RuntimeError("Loopback pool did not provide a job")
                with patch("c32miner.__main__.secrets.randbits", return_value=NONCE):
                    solve(worker, count=4, pool=client)
                deadline = time.monotonic() + 5
                while client.stats()["pending"] and time.monotonic() < deadline:
                    time.sleep(0.02)
                stats = client.stats()
            shares = server.result(timeout=5)
    finally:
        worker.close()
    if {proof for nonce, proof in shares if nonce == NONCE} != expected:
        raise AssertionError("Server did not receive the exact first fixture proof set")
    if stats["accepted"] != len(shares) or any(
            stats[k] for k in ("pending", "lost", "rejected", "stale", "blocks")):
        raise AssertionError(f"Share accounting mismatch {stats}")
    print(f"PASS — 4 GPU graphs, {len(shares)} distinct shares verified and acknowledged on loopback")


if __name__ == "__main__":
    main()
