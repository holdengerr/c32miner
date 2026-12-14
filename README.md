# C32Miner

An open-source CUDA miner for Grin Cuckatoo32. The GPU trims each graph while the CPU finishes earlier graphs and checks 42-edge cycles. Run an offline test, benchmark your card or connect to a Grin Stratum endpoint. No developer fee, built-in pool, power tuning or background installation.

**v0.1.0 is a preview.** On an RTX 4070 Ti SUPER the Windows build recovered all three reference cycles and submitted two verified shares to a local Grin Stratum simulator. Public pool acceptance and payouts remain unverified. Check your pool's worker statistics before leaving the miner unattended.

![Offline Windows comparison with lolMiner](docs/rtx-benchmarks.png)

[Windows measurements](docs/rtx.md) · [Wall power and V100 results](docs/benchmarks.md) · [Build guide](docs/engine.md) · [Grin Stratum](docs/protocol.md)

## Start on Windows

1. Download the [Windows x64 single-GPU bundle](https://github.com/holdengerr/c32miner/releases/tag/v0.1.0), verify its SHA-256 against the release file and extract the whole ZIP. The automatic source archives require a build.
2. Install 64-bit Python 3.10 or newer with `python` on PATH, a recent NVIDIA driver compatible with CUDA 13.3 and the Visual C++ x64 runtime. The bundle needs no Python packages or CUDA toolkit.
3. Open PowerShell in the extracted folder. Run these commands in order, using the index shown by `devices` for your card.

```powershell
python -m c32miner devices
python -m c32miner selftest --devices 0
python -m c32miner benchmark --devices 0 --graphs 80
```

The self-test compares four complete searches with expected sets of two, one, zero and zero proofs. Stop on a mismatch. A pass checks these four graphs only. Run `python -m tests.loopback` on GPU 0 for an offline test of job delivery and share acknowledgement.

## Hardware and Linux

Start with **16 GB of VRAM per card**, preferably 14 GB free. The CLI checks free memory and compute capability. There is no model whitelist. The Windows bundle contains single-GPU kernels for SM 75, 80, 86, 89, 90 and 120. Resource limits vary by GPU. Only SM 89 was hardware-tested in this Windows release.

For a source build install Python 3.10+, a CUDA toolkit supporting the GPU and a compatible C++17 compiler. Run from the project root.

```sh
git clone https://github.com/holdengerr/c32miner.git
cd c32miner
python3 -m c32miner devices
python3 engine/build.py --backend single --arch native
python3 -m c32miner selftest --devices 0
```

Use CUDA 12.9 with `--arch 70` for Volta. To use two peer-capable cards build `python3 engine/build.py --backend dual --arch native` and test with `--devices 0,1`. The paired solver requires bidirectional CUDA peer access and cooperative launch support. For independent cards use separate single-GPU processes with distinct indices and worker names. Two small cards cannot share the memory requirement. See [resource tuning](docs/engine.md).

## Connect a worker

Replace the example host, port and login with the settings supplied by your Grin pool. Set the optional `C32_PASSWORD` environment variable to a worker password in the launching shell. Never use wallet keys or a recovery phrase. The login is visible to local process viewers.

```sh
python -m c32miner mine --pool stratum+tls://pool.example:443 --user account.worker --devices 0
```

For your own Grin node with Stratum enabled on loopback use `--pool stratum+tcp://127.0.0.1:3416` and the login expected by that node. Plain TCP is unencrypted. The client expects Grin JSON-RPC and a 238-byte pre-PoW prefix.

Every 15 seconds while completing work the miner prints cumulative graphs/s, verified cycles and pool counters. **Accepted** counts positive server replies. A cycle can miss the share difficulty. A new job can invalidate work already running. `obsolete_graphs` counts completed graphs from replaced jobs. See [counters and reconnect behavior](docs/protocol.md). Press Ctrl+C once and allow outstanding GPU work to drain.

## What the bounty taught us

![Whole-machine measurements versus the Grin efficiency bounty](docs/wall-benchmarks.png)

The best measured dual V100 configuration ran at 960 MHz, producing 1.625 graphs/s at 346 W from both power supplies combined. Raising the clock increased throughput but also raised energy per graph. Our best complete-system measurement was 213 J/graph, above [Tromp's 100 J/graph target](https://forum.grin.mw/t/new-efficient-commodity-hardware-bounty/12709). We make no bounty claim.

![Historical single V100 comparison](docs/v100-benchmarks.png)

These are historical research builds. The release's paired kernels compiled on Linux for SM 70 and passed synthetic CPU continuation tests. The V100s were occupied during release testing, so the new paired client still needs a hardware run. The [measurement notes](docs/benchmarks.md) distinguish board telemetry from wall power.

## Troubleshooting and contributing

| Symptom | First check |
|---|---|
| Missing executable | Extract the complete Windows bundle or build the selected backend. Run commands from the folder containing this README. |
| Allocation failure | Check free VRAM with `devices`. Other programs and the desktop can reserve several GB. |
| No kernel image | Rebuild for your compute capability with a compatible toolkit and driver. |
| Peer or cooperative grid error | Test each card separately, then check the [dual build settings](docs/engine.md). |
| No accepted shares | Check for a current job, share difficulty, rejects, pending replies and pool credit. |
| Proof mismatch or worker failure | Stop mining. Save the error, driver and compiler versions, models, free memory and build command. Remove credentials before reporting. |

Run `python -B -m unittest discover -s tests -v` for the CPU-only suite. When reporting new cards include the self-test result, graph count, elapsed time, OS, power cap and measurement method. Optional plot scripts use Pillow. The miner uses only the Python standard library.

## License and data

Code is available under [Apache 2.0](LICENSE). The four fixture headers come from a retained public Grin mainnet sample via GrinSight. See the [original MIT notice](GrinSight-LICENSE.txt) and [capture provenance](GrinSight-provenance.json). Expected proof sets are reference outputs from the solver research. Fixture agreement cannot establish the overall cycle loss rate.
