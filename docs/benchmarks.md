# Grin Cuckatoo32 measurements

The most efficient of the complete system runs below used two Tesla V100 SXM2 16 GB cards at 960 MHz. Together they processed **1.625 graphs/s at 213.03 joules per graph from the wall**. At a higher clock they processed 2.188 graphs/s, but the energy cost rose to 280.02 J/graph.

These are offline measurements of the solver builds used in development. CP numbers identify experimental builds. Installation, the new mining client, network latency, job changes, rejects and pool fees can all affect delivered performance. The tables give **graphs searched per second**. A graph can have zero, one or several valid cycles. The test panels deliberately include known solutions, so proof counts cannot predict shares per hour.

## Full system results

| Hardware and setting | Solver | Graphs/s | Wall W | Wall J/graph | Meter Wh converted to J/graph | GPU J/graph |
|---|---|---:|---:|---:|---:|---:|
| Two V100s, 960 MHz | CP177 | 1.62539 | 346.25 | 213.03 | 211.39 | 158.40 |
| Two V100s, unlocked | CP177 | 2.18785 | 612.64 | 280.02 | 279.09 | 224.60 |
| RTX 4070 Ti SUPER, 171 W cap | CP131 | 1.0272 | 246.56 | 240.04 | 238.88 | 155.12 |
| RTX 4070 Ti SUPER, 171 W cap | CP182 | 1.0401 | 249.80 | 240.17 | 239.87 | 152.94 |

The main wall figure integrates AC power over elapsed time and divides by completed graphs. The next column checks this against the same meter's cumulative energy counter, using 3,600 joules per Wh. Wall power includes both supplies on the dual system and all background load on the desktop. No idle power was subtracted. GPU figures cover only the participating cards.

* **Linux, two V100s.** Both runs used the same solver on separate panels of 320 historical headers. The 960 MHz run took 196.876 seconds and recovered all 320 published proofs plus three more. The unlocked run took 146.262 seconds and recovered all 320 plus five more. An independent verifier accepted the proofs and rejected duplicate-edge mutations. Median busy clocks on the unlocked run were 1,515 and 1,522 MHz. Neither run had missing meter requests. Shifting the integration windows by up to two seconds gave 212.06–213.51 and 277.06–281.21 J/graph respectively.
* **Windows, one RTX 4070 Ti SUPER and Core i7-13700K.** The CPU maximum was 80%, boost disabled and energy performance preference 75. The test order was CP131, CP182, CP182, CP131. Each process handled the same 40 headers, including startup, GPU trimming, CPU continuation, search and drain. All 7,040 intermediate counts and 13 proofs agreed in each run. CP182 gained 1.26% in throughput, while the wall figures were effectively tied.

[Tromp's bounty announcement](https://forum.grin.mw/t/new-efficient-commodity-hardware-bounty/12709) requires at least one graph/s and at most 100 wall J/graph on widely available consumer hardware, with minimal cycle loss. At 1.62539 graphs/s the power budget would be 162.54 W. The dual system would need a **53.1% reduction** in energy per graph. Even its GPUs alone exceeded the budget. Consumer eligibility for SXM2 hardware is also uncertain. We make no bounty claim.

## Other miners on the same hardware

The single-card results below keep device count constant. Board telemetry excludes the CPU, other cards, fans outside the card and power supply losses. **These values cannot be compared directly with the wall target.**

| Single V100 SXM2 16 GB | Power cap | Graphs/s | GPU W | GPU J/graph |
|---|---:|---:|---:|---:|
| lolMiner 1.98a, C32 benchmark | 125 W | 0.500 | 123.78 | ~247.6 |
| lolMiner 1.98a, C32 benchmark | 300 W | 0.835 | 272.68 | ~326.6 |
| CP72, compact layout at 1,312 MHz | 300 W | 0.70060 | 179.55 | 256.28 |
| CP73, prefix reuse at 1,312 MHz | 300 W | 0.95775 | 203.51 | 212.49 |
| CP73, 1,530 MHz requested | 300 W | 1.06282 | 270.35 | 254.37 |

At roughly 270 W, the CP73 reading was 27% above the reported lolMiner rate. Treat that as a reason to repeat the experiment on matched jobs. The clocks, input and timing methods differed, and the benchmark output alone does not establish lolMiner's proof recovery rate.

* [lolMiner 1.98a](https://github.com/Lolliedieb/lolMiner-releases/releases/tag/1.98a) selected one V100 with the OpenCL Cuckatoo 32-16G kernel. Its four rounded 15-second reports were 0.47, 0.47, 0.53 and 0.53 graphs/s at 125 W and 0.80, 0.80, 0.87 and 0.87 at 300 W. Each power mean used 57 NVML samples above 90% utilization. The speed and power windows were only approximately aligned.
* CP72 and CP73 used the same 64 historical headers, two CPU threads and 128 GPU trims. Each run included startup and drain. All 8,192 trim counts matched and all 65 proofs verified. Changing the layout at 1,312 MHz raised throughput 36.7% and lowered board energy per graph 17.1%. The higher clock request produced a busy median of 1,500 MHz.
* A local Tromp-derived `mean.cu` build for SM 7.0 with `NEPS_A=135`, `NEPS_B=88` and `PART_BITS=2` requested 20,096 MiB on a device reporting 16,144 MiB. Initialization failed despite exit code zero. This configuration has no valid speed result.

### External RTX reference

[Hashrate.no's GMiner entry](https://hashrate.no/gpus/4070tis/GRIN) dated June 20, 2025 reports **1.13 graphs/s at 175 W** on a 4070 Ti SUPER running SimpleMining, about 155 reported J/graph. That is another operator's machine. On our Windows desktop, CP72 measured 1.21439 graphs/s at 241.98 GPU W (199.26 GPU J/graph) on the same 64-header panel as the single V100 tests. CP182 at the lower cap in the full system table was slower and used 152.94 GPU J/graph. The data cannot establish a winner at equal power or equal accepted work.

## How to collect a comparable result

1. Record GPU model, memory size, driver, OS, CPU, software versions, power limits, actual clocks and device selection. Check for thermal throttling and competing work. Keep the same cooling and host settings across trials.
2. For the [lolMiner benchmark](https://github.com/Lolliedieb/lolMiner-releases), run `lolMiner --benchmark C32 --devices 0` after confirming its device numbering. For a PCI address use `--devicesbypcie on --devices BUS:SLOT` with the address shown by that miner. Check the active device and kernel in the output.
3. Alternate A, B, B, A at each power limit. Keep warmup policy and timing boundaries identical. Record completed graphs, elapsed seconds, and wall Wh at both boundaries. For dual devices count each completed graph once. Include CPU completion and drain time.
4. Calculate graphs/s as completed graphs divided by seconds. Calculate wall J/graph as `3600 × (end Wh − start Wh) / completed graphs`. Reject runs with failed initialization, incomplete batches, invalid proofs, or missing meter coverage. Report telemetry separately when only board power is available.
5. Where possible, replay identical headers and verify recovered proofs independently. For a pool comparison, use distinct workers at the same share difficulty, log accepted, stale and rejected work over a long interval, and report total wall energy. A short solver benchmark cannot settle which miner earns more per kWh.
