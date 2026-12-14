# Windows benchmark on one RTX 4070 Ti SUPER

On this desktop, C32Miner completed **1.2657 graphs/s** and lolMiner reported **0.6675 graphs/s**. The ratio was 1.90× in these short offline tests. C32Miner drew about 40 W more while active, but its estimated GPU energy per graph was 37.4% lower. Different inputs and timers limit the comparison. Neither test measured accepted shares or energy at the wall.

![Offline RTX results with speed, active board watts and estimated energy per graph](rtx-benchmarks.png)

## Measurements

Both programs used the same RTX 4070 Ti SUPER on Windows with NVIDIA driver 610.88. Every power sample reported a 285 W limit. The active column counts samples at or above 90% GPU utilization out of all samples collected.

| Miner | Run | Timing basis | Active | Graphs/s | Active GPU W | Est. GPU J/graph |
|---|---|---|---:|---:|---:|---:|
| C32Miner v0.1.0 | 1 | 80 graphs in 63.687 s | 71/72 | 1.2561 | 253.07 | 201.46 |
| C32Miner v0.1.0 | 2 | 80 graphs in 62.730 s | 69/71 | 1.2753 | 258.54 | 202.73 |
| C32Miner v0.1.0 | Pooled | 160 graphs in 126.417 s | 140/143 | 1.2657 | 255.76 | 202.08 |
| lolMiner 1.98a | 1 | 4 × 15 s | 68/70 | 0.6825 | 221.79 | 324.97 |
| lolMiner 1.98a | 2 | 4 × 15 s | 68/69 | 0.6525 | 209.50 | 321.07 |
| lolMiner 1.98a | Pooled | 8 × 15 s | 136/139 | 0.6675 | 215.64 | 323.06 |

## How we measured

1. **C32Miner.** We ran `python -B -m c32miner benchmark --graphs 80` twice using CUDA device 0. Each run used the first fixture's header prefix with successive nonce values from 0 through 79. The timer starts in the solve loop after launching the worker and ends after the final result has been checked. We used the final 80-graph reports, excluding intermediate cumulative updates. Each run produced four verified cycles on the same inputs. For the pooled rate, divide 160 graphs by the sum of both reported durations.
2. **lolMiner.** We ran `lolMiner.exe --benchmark C32 --devices 1` twice with the [1.98a Win64_cln build](https://github.com/Lolliedieb/lolMiner-releases/releases/tag/1.98a). This build listed the same GPU twice. Only OpenCL entry 1 was active with the Cuckatoo 32-16G kernel. Check the device listing before reusing the number on another system. The four 15-second reports in each run were **0.73, 0.67, 0.60, 0.73** and **0.60, 0.47, 0.67, 0.87** graphs/s. We averaged all eight rounded values with equal weight. The benchmark supplied its own work, and we could not independently verify the proofs or match the headers.
3. **Power.** During each process we queried `nvidia-smi --query-gpu=power.draw,utilization.gpu,clocks.sm,temperature.gpu,power.limit --format=csv,noheader,nounits` and waited 0.85 seconds between queries. Including query overhead, the interval was about 0.89 seconds. For each miner, sum the board watts for all qualifying samples and divide by their count. The two C32Miner sums were 17,967.64 and 17,839.12, and the lolMiner sums were 15,081.67 and 14,245.74. These sums are intermediate values for calculating a mean.
4. **Energy estimate.** Divide the unrounded mean active GPU watts by the pooled graphs/s. The speed and power windows differ, and the utilization filter can retain low-power samples or skip work. This ratio excludes CPU, fans external to the card, supply losses and other system loads. It cannot demonstrate compliance with a wall-power target.

The two C32Miner runs preceded the two OpenCL runs. We did not randomize the order or control background desktop activity. These results apply to the specified versions, APIs and device settings. They cannot establish a general ranking across GPUs, operating systems, pool jobs or other miners.

To regenerate the chart from the pooled rows, run `python tools/plot_rtx.py` from the project root with Pillow and Arial or Liberation Sans installed. See [historical results](benchmarks.md) for the lower-power desktop tests and the dual V100 measurements.
