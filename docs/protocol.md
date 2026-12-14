# Mining through Grin Stratum

Use a Grin node or pool that accepts Cuckatoo32 through the
[Grin Stratum API](https://github.com/mimblewimble/grin/blob/dbaff34f7751ee23316fbbfe5806b47c546776ca/doc/stratum.md).
The endpoint must support `login`, `getjobtemplate`, pushed `job` messages,
`submit` and `keepalive`. Bitcoin-style `mining.subscribe` and other
Stratum dialects are unsupported. Ask the pool for its C32 endpoint, worker
login format, payout address rules and share difficulty.

| Endpoint form | Transport |
| --- | --- |
| `stratum+tls://pool.example:443` or `stratum+ssl://pool.example:443` | TLS with the system trust store and hostname verification |
| `stratum+tcp://127.0.0.1:3416` | Plain TCP, suitable for a trusted local node |

The host and port above are examples. Keep credentials separate from the
URL. A plaintext connection exposes the login, password, work and results
to anyone observing the connection. Use a distinct worker password and
never enter a wallet seed or spending key. Certificate verification errors
stop mining. Check the hostname, system clock and certificate trust chain.
There is no automatic downgrade to TCP.

## What happens on the wire

One network thread handles all devices. Messages are UTF-8 JSON objects,
one per line, with JSON-RPC version `2.0` and string request IDs. The
[reference server](https://github.com/mimblewimble/grin/blob/dbaff34f7751ee23316fbbfe5806b47c546776ca/servers/src/mining/stratumserver.rs)
defines both the field names and which difficulty it checks.

1. Send `login` with `login`, `pass` and `agent` in `params`. A login
   rejection is fatal. Successful login triggers `getjobtemplate`.
2. Decode `height`, `job_id`, `difficulty` and `pre_pow` from the template
   result or from a pushed `job`'s parameters. A job push takes precedence
   over a delayed initial result. Identical repeats preserve current work.
3. Build the 246-byte header and solve a graph per nonce. The controller
   checks each proof and its unscaled share difficulty before submission.
4. Send `submit` with the original `height` and `job_id`, the unsigned
   64-bit `nonce`, `edge_bits` equal to 32 and `pow` containing exactly
   42 strictly increasing unsigned 32-bit integers. All numeric fields are
   JSON integers. Proxies must preserve 64-bit precision.
5. Match replies by ID even if they arrive out of order. Every 30 seconds
   the client also sends a `keepalive`. An unanswered request times out
   after 30 seconds. A broken connection or malformed template clears
   current work and triggers reconnect with jittered exponential backoff
   from about one second to about a minute.

### Byte layout and share difficulty

For the current Grin format the node serializes
[226 bytes of block fields](https://github.com/mimblewimble/grin/blob/dbaff34f7751ee23316fbbfe5806b47c546776ca/core/src/core/block.rs)
followed by [12 bytes of PoW fields](https://github.com/mimblewimble/grin/blob/dbaff34f7751ee23316fbbfe5806b47c546776ca/core/src/pow/types.rs).
Decode the 476 hexadecimal characters of `pre_pow` into 238 bytes, then
append the nonce as [eight big-endian bytes](https://github.com/mimblewimble/grin/blob/dbaff34f7751ee23316fbbfe5806b47c546776ca/core/src/ser.rs).
Some historical Stratum examples show a shorter header. The client
rejects those templates to avoid hashing a different graph.

For C32 the packed proof consists of 42 **little-endian** 32-bit edge
indices. In hash mode Grin omits the edge-bits byte. Compute BLAKE2b
with a 32-byte digest over those 168 bytes and read its first eight
bytes as a [big-endian integer](https://github.com/mimblewimble/grin/blob/dbaff34f7751ee23316fbbfe5806b47c546776ca/core/src/core/hash.rs)
`h`. The reference server uses the unscaled value
`min(2**64 - 1, 2**64 // max(1, h))` for shares. A proof qualifies at
or above the job difficulty. The node separately evaluates the scaled
network target when processing a possible block.

## Understanding the counters

| Counter | Meaning |
| --- | --- |
| connected | Login succeeded. Work can still be pending. |
| pending | Queued shares plus submissions awaiting acknowledgement, capped at 64. |
| accepted | Positive replies, including reported blocks. |
| blocks | Subset of accepted shares for which the server returned `blockfound - …`. This does not establish chain finality or payment. |
| stale | Discarded work from a previous job and late replies with code `-32503`. |
| rejected | Other negative submit replies. Grin uses `-32501` for low difficulty and `-32502` for invalid proof. |
| lost | Queue overflow or submissions left unresolved on disconnect or shutdown. The server may have received some of these. |

A new template supersedes all unsent work for the old template, including
same-height changes. This conservative policy can discard some shares a
server would still accept. Already transmitted shares remain pending until
the server replies or the connection ends. A reconnect always starts a
new job identity, even if the template bytes match. Unconfirmed shares
are never replayed.

## Offline validation

From the project directory run
`python -B -m unittest discover -s tests -p test_pool.py -v`. Tests use
local socket pairs and a simulated certificate error. They exercise
message framing, job replacement, nonce order, response matching, share
accounting and reconnection. The synthetic edge list tests serialization
only. Live compatibility and share credit at individual pools require
separate confirmation from the pool.
