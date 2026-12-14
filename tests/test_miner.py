import unittest
from unittest.mock import Mock, patch
from contextlib import redirect_stdout
import io

from c32miner.__main__ import FIXTURES, difficulty, offline, select, solve
from c32miner.pool import Job
from engine.independent import check


class MinerTests(unittest.TestCase):
    def test_fixtures(self):
        expected = [[1, 5860], [7], [], []]
        for item, values in zip(FIXTURES, expected, strict=True):
            self.assertEqual(sorted(map(difficulty, check(item['header_hex'], item['proofs']))), values)

    def test_wrong_header_and_duplicate(self):
        p = FIXTURES[0]['proofs'][0]
        with self.assertRaises(ValueError):
            check('00', [p])
        with self.assertRaises(ValueError):
            check(offline(0, True), [p, p])

    def test_gpu_selection(self):
        cards = {'4': ['GPU-test', 'unknown model', '8.6', '15000', '16000']}
        with redirect_stdout(io.StringIO()):
            self.assertEqual(select(cards, '4'), ['GPU-test'])
        for ids in ('4,4', '0', '1,2,3'):
            with self.assertRaises(ValueError):
                select(cards, ids)

    def test_omitted_solution(self):
        worker = Mock(width=1)
        worker.result.return_value = dict(id='0', proofs=[])
        with self.assertRaisesRegex(RuntimeError, 'mismatch'):
            solve(worker, 1, True)

    def test_share_filters(self):
        header = bytes.fromhex(offline(0, True))
        n = int.from_bytes(header[-8:], 'big')
        job = Job(123, 1, 2, header[:-8])
        for current, expected in [(job, 1), (None, 0)]:
            pool = Mock()
            pool.wait_job.side_effect = [job, current]
            pool.stats.return_value = {}
            worker = Mock(width=1)
            worker.result.return_value = dict(id='0', proofs=FIXTURES[0]['proofs'])
            with patch('c32miner.__main__.secrets.randbits', return_value=n), redirect_stdout(io.StringIO()):
                solve(worker, 1, pool=pool)
            self.assertEqual(pool.submit.call_count, expected)
            if expected:
                self.assertEqual(difficulty(pool.submit.call_args.args[2]), 5860)
