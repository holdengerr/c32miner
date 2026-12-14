"""Exercise the native CPU continuation without starting CUDA or a pool."""
import argparse
from contextlib import ExitStack
import json
import mmap
from pathlib import Path
import struct
import tempfile

from independent import endpoint, require
from worker import BIN, SLOTS_SIZE, WINDOWS, child, finish, keys, slot_options


def test(backend):
    fixtures = json.loads((BIN.parents[1] / "c32miner/fixtures.json").read_text())
    cpu = BIN / (backend + "-tail" + (".exe" if WINDOWS else ""))
    if not cpu.is_file():
        raise SystemExit(f"Build {backend} first.")
    with ExitStack() as stack:
        folder = stack.enter_context(tempfile.TemporaryDirectory(prefix="c32-test-"))
        tail = None
        if backend == "single":
            options = slot_options(stack)
            name = options["env"]["C32_MAPPING115"]
            view = (mmap.mmap(-1, SLOTS_SIZE, tagname=name) if WINDOWS
                    else mmap.mmap(int(name), SLOTS_SIZE))
            stack.enter_context(view)
            tail = stack.enter_context(child([cpu, "--stream"], options))
        for i, fixture in enumerate(fixtures * 2):
            header, proofs = fixture["header_hex"], fixture["proofs"]
            ids = sorted({edge for proof in proofs for edge in proof})
            if tail:
                key = tuple(int(word, 16) for word in keys(header))
                offset = (i % 3) << 25
                struct.pack_into("<III", view, offset, i, len(ids), 0xc32115)
                for j, edge in enumerate(ids):
                    struct.pack_into("<III", view, offset + 64 + j*12, edge,
                                     endpoint(key, 2*edge), endpoint(key, 2*edge + 1))
            else:
                path = Path(folder) / f"{i}.bin"
                path.write_bytes(struct.pack(f"<{len(ids)}I", *ids))
            row = dict(index=i, gpu_ms=0, counts=[len(ids)] * 128)
            found = finish(row, i, header, tail, folder, cpu)
            require(found == sorted(proofs), f"CPU proof mismatch on fixture {i}")
        if tail:
            tail.stdin.close()
            require(not tail.stdout.read() and tail.wait() == 0, "CPU stream failed")
    print(f"{backend} CPU continuation passed {2 * len(fixtures)} synthetic tails")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["single", "dual"], default="single")
    test(parser.parse_args().backend)
