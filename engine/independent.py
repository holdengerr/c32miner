"""Independent proof verifier from independent62."""
import hashlib
MASK = (1 << 64) - 1


def require(condition, message):
    if not condition:
        raise ValueError(message)


def right(x, n):
    return (x >> n) | ((x << (64 - n)) & MASK)


def rounds(a, b, c, d, count):
    for _ in range(count):
        a = (a + b) & MASK
        b = a ^ right(b, 51)
        a = right(a, 32)
        c = (c + d) & MASK
        d = c ^ right(d, 48)
        a = (a + d) & MASK
        d = a ^ right(d, 43)
        c = (c + b) & MASK
        b = c ^ right(b, 47)
        c = right(c, 32)
    return a, b, c, d


def endpoint(key, message):
    # The input is a 33-bit integer, with side in the least significant bit.
    a, b, c, d = key
    a, b, c, d = rounds(a, b, c, d ^ message, 2)
    a, b, c, d = rounds(a ^ message, b, c ^ 255, d, 4)
    return (a ^ b ^ c ^ d) & 0xffffffff


def walk(sides):
    # Find the unique other edge at each visited vertex by a linear scan.
    # A branch, a same-parity match or an early return invalidates the proof.
    current = visited = 0
    for step in range(42):
        require(not (visited >> current) & 1, "early closure")
        visited |= 1 << current
        plane = sides[step & 1]
        x = plane[current]
        partner = None
        for j, y in enumerate(plane):
            if j != current and (x ^ y) < 2:
                require(partner is None and y != x, "branch or wrong parity")
                partner = j
        require(partner is not None, "missing partner")
        current = partner
    require(current == 0 and visited == (1 << 42) - 1, "failed closure")


def check(header_hex, proofs):
    """Validate all supplied C32 proofs, returning a set for exact comparisons.

    An empty list is valid in isolation. Detection of omissions requires a
    reference set, as in the miner self-test.
    """
    require(isinstance(header_hex, str) and header_hex, "expected header hex")
    header = bytes.fromhex(header_hex)
    require(len(header)*2 == len(header_hex), "invalid serialized header")
    digest = hashlib.blake2b(header, digest_size=32).digest()
    key = tuple(int.from_bytes(digest[j:j+8], "little") for j in range(0, 32, 8))
    require(isinstance(proofs, (list, tuple)), "expected proof array")
    result = set()
    for proof in proofs:
        require(isinstance(proof, (list, tuple)) and len(proof) == 42, "expected 42 edges")
        require(all(type(i) is int and 0 <= i < 2**32 for i in proof), "invalid uint32 ID")
        require(all(x < y for x, y in zip(proof, proof[1:])), "IDs must strictly increase")
        token = tuple(proof)
        require(token not in result, "duplicate proof")
        walk([[endpoint(key, (i << 1) | side) for i in proof] for side in (0, 1)])
        result.add(token)
    return frozenset(result)
