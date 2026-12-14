"""Offline Grin Stratum tests. No DNS, hardware or pool account required."""

import json
import socket
import ssl
import time
import unittest
from unittest.mock import patch

from c32miner import pool


URL = "stratum+tcp://pool.invalid:3416"
TEMPLATE = dict(height=123, job_id=3, difficulty=4, pre_pow="ab" * 238)
PROOF = list(range(41)) + [2**32 - 1]


def response(request, result="ok", error=None):
    return dict(id=request["id"], method=request["method"], jsonrpc="2.0",
                error=error, result=result)


def push(**changes):
    return {"id": "Stratum", "jsonrpc": "2.0", "method": "job",
            "params": {**TEMPLATE, **changes}}


def wire(*messages):
    return b"".join(json.dumps(m).encode() + b"\n" for m in messages)


class Jobs(unittest.TestCase):
    def test_header(self):
        job = pool.Job.parse(TEMPLATE)
        self.assertEqual(job.header(0x0102030405060708), b"\xab" * 238 + bytes(range(1, 9)))
        self.assertEqual(job.header(2**64 - 1)[-8:], b"\xff" * 8)
        for bad in (-1, True, 1.0, 2**64):
            with self.assertRaises(ValueError):
                job.header(bad)

    def test_invalid_jobs(self):
        for bad in (dict(height=-1), dict(job_id=False), dict(difficulty=0),
                    dict(difficulty=2**64), dict(difficulty=1.5), dict(pre_pow="0" * 470),
                    dict(pre_pow="z" * 476), dict(pre_pow=" " * 476)):
            with self.subTest(bad=bad), self.assertRaises(pool._Retry):
                pool.Job.parse({**TEMPLATE, **bad})

    def test_endpoints(self):
        for url in ("http://a:1", "stratum+tcp://a", "stratum+tcp://a:0",
                    "stratum+tls://user:pass@host:1", "stratum+tcp://a:1/?q"):
            with self.assertRaises(ValueError):
                pool.PoolClient(url, "worker")
        self.assertEqual(pool._endpoint("stratum+ssl://[::1]:123"), (("::1", 123), True))

    def test_malformed_proofs(self):
        client = pool.PoolClient(URL, "worker")
        for edges in ([], PROOF[:-1], PROOF[::-1], [True] + PROOF[1:],
                      [0] * 42, PROOF[:-1] + [2**32]):
            with self.assertRaises(ValueError):
                client.submit(None, 0, edges)

    @patch.object(pool, "_MAX_PENDING", 1)
    def test_queue_bound_and_replacement(self):
        client = pool.PoolClient(URL, "worker", log=lambda _: None)
        job = pool.Job.parse(TEMPLATE)
        client._publish(job)
        self.assertTrue(client.submit(job, 1, PROOF))
        self.assertFalse(client.submit(job, 2, PROOF))
        self.assertEqual(client.stats()["lost"], 1)
        client._publish(pool.Job.parse(TEMPLATE))
        self.assertIs(client.wait_job(0), job)
        client._publish(pool.Job.parse({**TEMPLATE, "job_id": 4}))
        self.assertEqual(client.stats()["pending"], 0)
        self.assertEqual(client.stats()["stale"], 1)


class Protocol(unittest.TestCase):
    def setUp(self):
        self.logs = []
        self.sockets = []
        connection = patch.object(socket, "create_connection", side_effect=self.sockets)
        self.connect = connection.start()
        self.addCleanup(connection.stop)
        self.server, self.reader = self.pair()

    def pair(self):
        client, server = socket.socketpair()
        self.sockets.append(client)
        self.addCleanup(client.close)
        self.addCleanup(server.close)
        server.settimeout(2)
        reader = server.makefile("rb")
        self.addCleanup(reader.close)
        return server, reader

    def start(self, url=URL):
        self.client = pool.PoolClient(url, "worker", "dummy", log=self.logs.append)
        self.client.__enter__()
        self.addCleanup(self.client.close)

    def read(self, method):
        request = json.loads(self.reader.readline())
        self.assertEqual(request["method"], method)
        self.assertEqual(request["jsonrpc"], "2.0")
        return request

    def login(self):
        request = self.read("login")
        self.assertEqual(request["params"]["login"], "worker")
        self.assertEqual(request["params"]["pass"], "dummy")
        self.server.sendall(wire(response(request)))
        return self.read("getjobtemplate")

    def ready(self):
        self.start()
        self.assertIsNone(self.client.wait_job(0))
        reply = wire(response(self.login(), TEMPLATE))
        self.server.sendall(reply[:12])
        self.server.sendall(reply[12:])
        job = self.client.wait_job(2)
        self.assertEqual(job, pool.Job.parse(TEMPLATE))
        return job

    def eventually(self, predicate):
        end = time.monotonic() + 2
        while not predicate():
            if time.monotonic() >= end:
                self.fail(f"timed out, stats={self.client.stats()}, log={self.logs}")
            time.sleep(0.01)

    def test_submission_and_out_of_order_results(self):
        job = self.ready()
        requests = []
        for nonce in (2**64 - 1, 0, 1, 2):
            self.assertTrue(self.client.submit(job, nonce, PROOF))
            req = self.read("submit")
            self.assertEqual(req["params"], dict(height=123, job_id=3, nonce=nonce,
                                                 edge_bits=32, pow=PROOF))
            requests.append(req)
        self.server.sendall(wire(response(requests[3], None, {"code": -32503}),
                                 response(requests[0], "blockfound - " + "0" * 64),
                                 response(requests[2], None, {"code": -32502}),
                                 response(requests[2]), response(requests[1])))
        self.eventually(lambda: self.client.stats()["pending"] == 0)
        self.assertEqual(self.client.stats(), dict(connected=True, accepted=2, rejected=1,
                                                   blocks=1, stale=1, lost=0, pending=0))

    def test_push_supersedes_delayed_template(self):
        self.start()
        request = self.login()
        self.server.sendall(wire(push(job_id=4), response(request, TEMPLATE)))
        job = self.client.wait_job(2)
        self.assertEqual(job.job_id, 4)
        self.server.sendall(wire(push(height=124, job_id=0)))
        self.eventually(lambda: self.client.wait_job(0).height == 124)
        self.assertFalse(self.client.submit(job, 1, PROOF))
        self.assertEqual(self.client.stats()["stale"], 1)

    def test_no_replay_after_disconnect(self):
        second = self.pair()
        job = self.ready()
        self.assertTrue(self.client.submit(job, 5, PROOF))
        self.read("submit")
        self.server.shutdown(socket.SHUT_RDWR)
        self.eventually(lambda: self.client.stats()["lost"] == 1)
        self.assertIsNone(self.client.wait_job(0))
        self.server, self.reader = second
        self.server.sendall(wire(response(self.login(), TEMPLATE)))
        fresh = self.client.wait_job(2)
        self.assertEqual(job, fresh)
        self.assertIsNot(job, fresh)
        self.assertFalse(self.client.submit(job, 6, PROOF))
        self.assertTrue(self.client.submit(fresh, 7, PROOF))
        self.assertEqual(self.read("submit")["params"]["nonce"], 7)

    def test_rejected_login_stops_without_echo(self):
        self.start()
        error = {"code": -32500, "message": "dummy"}
        self.server.sendall(wire(response(self.read("login"), None, error)))
        with self.assertRaisesRegex(pool.PoolError, "login rejected") as exc:
            self.client.wait_job(2)
        self.assertNotIn("dummy", str(exc.exception) + str(self.logs))
        self.assertEqual(self.connect.call_count, 1)

    @patch.object(ssl, "create_default_context")
    def test_bad_certificate_never_falls_back(self, context):
        wrap = context.return_value.wrap_socket
        wrap.side_effect = ssl.SSLCertVerificationError()
        self.start("stratum+tls://pool.invalid:1234")
        with self.assertRaisesRegex(pool.PoolError, "certificate"):
            self.client.wait_job(2)
        wrap.assert_called_once_with(self.sockets[0], server_hostname="pool.invalid")
        self.assertEqual(self.connect.call_count, 1)

    @patch.object(pool, "_KEEPALIVE", 0.2)
    def test_keepalive(self):
        self.ready()
        self.server.sendall(wire(response(self.read("keepalive"))))
        self.assertTrue(self.client.stats()["connected"])

    def test_message_size_limit(self):
        self.ready()
        self.server.sendall(b" " * (pool._MAX_LINE + 1))
        self.eventually(lambda: not self.client.stats()["connected"])
        self.assertIsNone(self.client.wait_job(0))

    @patch.object(pool, "_REPLY_TIMEOUT", 0.35)
    def test_share_timeout(self):
        job = self.ready()
        self.assertTrue(self.client.submit(job, 5, PROOF))
        self.read("submit")
        self.eventually(lambda: self.client.stats()["lost"] == 1)
        self.assertIsNone(self.client.wait_job(0))
        self.assertFalse(self.client.stats()["connected"])


if __name__ == "__main__":
    unittest.main()
