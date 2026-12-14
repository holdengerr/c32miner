# Building and checking the C32 engine

Run all commands from the repository root. Use Python 3.10 or newer on x86-64. Replace
`python` with `python3` where appropriate. The native worker does no networking,
changes no clocks and sets no power limit.

## Choosing a backend

| Backend | Starting configuration | Other requirements |
| --- | --- | --- |
| `single` | One 16 GB NVIDIA GPU, preferably 14 GB or more free | 96 MiB of pinned host buffers, plus space for the CPU search |
| `dual` | Two idle 16 GB NVIDIA GPUs | Peer access in both directions, cooperative CUDA launches and at least 96 KiB of opt-in shared memory per block on each GPU |

The miner selects a backend by device count. The solver uses fixed-size arenas to
process all 2^32 edges. It cannot pool two undersized cards into one larger memory
space. Desktop use, driver allocations, other jobs and hardware reservations can
leave too little memory even if a device passes the CLI's initial checks.

The kernels originated on an RTX 4070 Ti SUPER and two V100s. No card name or
PCI ID is required. A successful build for a new device is only the first step.
Check the exact fixture proof sets on that device before mining. On a pair, CUDA
checks both directions of peer access before allocating the main buffers.
A physical PCIe switch or NVLink bridge alone cannot establish driver support.
If peer access is unavailable, try the single backend on one device at a time.

## Build

Install a CUDA toolkit compatible with your target and driver, including
`nvcc`. Use `nvcc --list-gpu-code` to see available targets. A Windows build
uses the x64 Visual Studio C++ build tools. Start in the x64 Native Tools
Command Prompt or use the default VS 2022 Build Tools installation. A Linux
build uses `g++` with C++17 and pthreads. The Linux single backend also needs
Python's `os.memfd_create` support. Place the CUDA bin directory on PATH.

For the current machine use the default `--arch native`. For an explicit
target, remove the dot from compute capability as shown by the device list.
For example, choose `86` for 8.6 or `89` for 8.9. The build accepts numeric
targets starting at 70. Compiler support, per-block resources, free VRAM and
the self-test are separate requirements.

```sh
python -m c32miner devices
python engine/build.py --backend single
python engine/test_tail.py --backend single
python -m c32miner selftest --devices 0
```

For a Linux V100 pair use a toolkit with `sm_70` support such as CUDA 12.9.
The optional AVX2 tail accelerates endpoint reconstruction. Omit `--avx2`
on CPUs without AVX2 and on Windows.

```sh
python engine/build.py --backend dual --arch 70 --avx2
python engine/test_tail.py --backend dual
python -m c32miner selftest --devices 0,1
```

Each build replaces only that backend's two programs in `engine/bin`.
Stop that backend before rebuilding. Rebuild when changing architecture,
toolkit or source. Both backends can coexist. The default dual launch uses
160 cooperating blocks. If the error says `cooperative grid exceeds residency`,
try rebuilding with `--batch 2` (64 blocks) or `--batch 1` (32 blocks). Smaller
grids iterate over more batches of the same 256 groups. This option cannot
add cooperative launch support or increase shared memory.

## Checks and failure behavior

* `test_tail.py` uses known proof edges to construct small synthetic tails. It
  exercises the native CPU path and independent verifier without running CUDA.
  The single test reuses the three shared buffers across several jobs.
* `selftest` runs complete graphs and compares proof sets against checked-in
  fixtures. It tests the GPU and CPU working together. A passing small sample
  cannot establish the loss rate on arbitrary graphs.
* Every worker result is checked for ordered GPU completion, monotone trim
  populations, transfer size, CPU accounting and valid unique cycles. A
  capacity overflow, CUDA error or invalid proof terminates the stream. Check
  the exit code. Never count unfinished jobs as empty graphs.
* If GPU allocation fails, free device memory and check which GPUs the
  process can see. If a kernel image is unavailable, rebuild for the device.
  For a failed shared mapping or pinned buffer registration, check host RAM,
  driver support and the Linux locked-memory limit. The dual worker creates
  temporary per-graph files in the system temporary directory. Keep it writable
  and use a local temporary filesystem to minimize I/O.
* To report a problem include the OS, GPU model, compute capability, driver,
  toolkit, build flags, failing command and first CUDA error. Omit pool
  credentials and private network details.

## Worker protocol

The miner launches `python engine/worker.py --backend single` or `dual` with
`CUDA_VISIBLE_DEVICES` set to the selected GPU UUIDs. Each stdin line contains
a whitespace-free ID, a space and the complete hex header including nonce.
The worker accepts 1 through 4096 bytes so developers can also exercise short
reference inputs. The pool client is responsible for Grin header layout.
For each job the worker flushes one JSON line in order. An example empty
result is shown below with an illustrative timing.

```json
{"id":"job-17","proofs":[],"gpu_ms":420.5}
```

Each proof has 42 increasing unsigned 32-bit edge IDs. The worker validates
the graph cycle. The client decides whether a proof meets share difficulty.
Keep two single jobs or four dual jobs outstanding for CPU overlap. The dual
engine consumes pairs. A lone job waiting for a partner is duplicated after
a 50 ms idle wait or at end of input. Only the requested copy yields a
response. Close stdin to drain the queue and wait for a clean exit.

GPU timing excludes host processing and can overlap another graph's work.
Measure throughput using completed jobs divided by elapsed wall time.
For energy per graph, divide wall energy in joules by the completed job count.
Include both power supplies in a dual system and identify the measurement
window and any warm-up exclusion when publishing results.

## Implementation and provenance

The single path comes from research checkpoint CP182. `cuda/shared182.cu`
uses several U bitmap sweeps, packet pairing and early positive endpoint
matches. After 128 GPU trims it writes 12-byte edge triples to three 32 MiB
shared slots. `host/single/tail116.cpp` checks slot ownership and completes the
CPU pruning and cycle search. Shared slots are named mappings on Windows and
anonymous file descriptors on Linux.

The paired path comes from CP177. `cuda/paired.cu` cooperatively routes the
early passes across the GPUs, then runs the sparse searches concurrently.
`pair174.cuh` stores ordinals with a fallback for natural IDs. After 128 GPU
trims each graph's remaining edge IDs go to `host/dual/tail171.cpp`, which
reconstructs endpoints and invokes the CPU continuation. The production
build omits the original research energy profiler and its NVML dependency.

`host/*/defines.txt` records the compile-time configurations for those
checkpoints. Common CUDA includes are shared. Variant includes dispatch on
`PAIRED`. Historical experimental branches inside the kernels are retained
for context. The supported configurations are those exposed by `build.py`.
The independent Python verifier hashes the submitted header and walks both
endpoint planes without relying on the CUDA trim decisions. See the repository
fixture attribution for the historical GrinSight sample.

## Windows release build

The x64 single-GPU ZIP includes the two executables built with
`python engine/build.py --backend single --arch portable` using CUDA 13.3
and Visual Studio 2022. This emits native code for SM 75, 80, 86, 89, 90
and 120 plus compute 120 PTX. Use a native build for other targets.
Run the self-test after extracting. The release benchmark used a dedicated
SM 89 build before bundling the same kernels for multiple architectures.
