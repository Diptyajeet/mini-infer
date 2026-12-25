# Phase 9: the same benchmarks on an AMD GPU

The benchmarks of phases 5 to 7 were repeated on a PC with an AMD Radeon RX 9070 XT.
With 32 clients our server produces 591 tokens/s there, against 340 on the T4: 1.7
times as many. vLLM gains more, 4.0 times, so its lead over ours grows from 2.4x to
5.5x.

`engine/` and `server/` are the same code on both machines.

## What ROCm is, and why the device is called `cuda`

ROCm is AMD's counterpart of NVIDIA's CUDA: the software that runs programs on the GPU.
PyTorch has a build for each. The ROCm build keeps the name `cuda` in its interface, so
code written for NVIDIA runs without changes. That is why the results say `cuda:0`. The
version, `2.14.1+rocm7.2`, shows which build it was.

## The two machines

| | T4 | RX 9070 XT (RX) |
|---|---|---|
| Machine | Google Colab | desktop PC, Ryzen 5 7600X, 32 GB |
| GPU memory | 16 GB | 16 GB |
| System | Linux | Ubuntu 24.04 in WSL2 on Windows 11, driver Adrenalin 26.8.1 |
| Naive and ours | PyTorch 2.14.1+cu130, Python 3.13 | PyTorch 2.14.1+rocm7.2, Python 3.13 |
| vLLM 0.35.0 | PyTorch 2.14.0, Python 3.12 | PyTorch 2.13.0+rocm10.1.0, Python 3.14 |

WSL2 runs Linux inside Windows. AMD calls its support for it in ROCm 10.2 a technology
preview.

## Results

![Tokens per second on both machines](../benchmarks/results/compare-t4-rx9070xt.png)

The load and all settings are those of [phase 7](phase7-benchmarks.md): Qwen2.5-1.5B in
fp16, greedy, 64 new tokens per request. Tokens per second, mean of 3 runs, for the RX
with the lowest and highest run:

| Clients | Naive, T4 | Naive, RX | Ours, T4 | Ours, RX | vLLM, T4 | vLLM, RX |
|---|---|---|---|---|---|---|
| 1 | 21.1 | 38.2 (37.7-38.6) | 21.2 | 38.5 (38.4-38.7) | 61.9 | 164.7 (164.5-164.8) |
| 4 | 21.1 | 38.0 (37.7-38.1) | 78.2 | 134.9 (133.7-136.3) | 223.3 | 597.0 (595.3-599.8) |
| 8 | 21.3 | 38.0 (37.9-38.1) | 140.4 | 244.1 (242.4-245.8) | 384.1 | 1062.1 (1060.7-1062.9) |
| 16 | 21.5 | 37.7 (36.7-38.1) | 235.7 | 405.2 (400.4-407.8) | 622.6 | 1880.1 (1875.1-1884.7) |
| 32 | 21.5 | 36.5 (33.4-38.2) | 340.2 | 590.6 (587.5-595.3) | 808.3 | 3269.0 (3266.6-3272.9) |

The same as ratios:

| Clients | Naive, RX / T4 | Ours, RX / T4 | vLLM, RX / T4 | vLLM / ours, T4 | vLLM / ours, RX |
|---|---|---|---|---|---|
| 1 | 1.8x | 1.8x | 2.7x | 2.9x | 4.3x |
| 4 | 1.8x | 1.7x | 2.7x | 2.9x | 4.4x |
| 8 | 1.8x | 1.7x | 2.8x | 2.7x | 4.4x |
| 16 | 1.8x | 1.7x | 3.0x | 2.6x | 4.6x |
| 32 | 1.7x | 1.7x | 4.0x | 2.4x | 5.5x |

Time to first token, p50 / p95, including time spent in the queue:

| Clients | Naive, T4 | Naive, RX | Ours, T4 | Ours, RX | vLLM, T4 | vLLM, RX |
|---|---|---|---|---|---|---|
| 1 | 0.07 / 0.08 s | 0.03 / 0.04 s | 0.07 / 0.08 s | 0.03 / 0.04 s | 0.07 / 0.09 s | 0.02 / 0.02 s |
| 4 | 9.20 / 9.57 s | 5.07 / 5.29 s | 0.16 / 0.27 s | 0.08 / 0.14 s | 0.14 / 0.16 s | 0.03 / 0.04 s |
| 8 | 21.00 / 21.88 s | 11.79 / 12.10 s | 0.29 / 0.50 s | 0.15 / 0.26 s | 0.26 / 0.28 s | 0.05 / 0.05 s |
| 16 | 44.25 / 46.15 s | 25.14 / 27.23 s | 0.54 / 0.98 s | 0.28 / 0.49 s | 0.38 / 0.49 s | 0.07 / 0.09 s |
| 32 | 90.97 / 94.34 s | 51.75 / 62.28 s | 1.09 / 2.03 s | 0.54 / 0.97 s | 0.62 / 0.99 s | 0.10 / 0.16 s |

Inter-token latency, p50 / p95:

| Clients | Naive, T4 | Naive, RX | Ours, T4 | Ours, RX | vLLM, T4 | vLLM, RX |
|---|---|---|---|---|---|---|
| 1 | 44 / 62 ms | 25 / 31 ms | 44 / 63 ms | 25 / 34 ms | 15 / 18 ms | 6 / 7 ms |
| 4 | 44 / 63 ms | 25 / 31 ms | 45 / 67 ms | 27 / 34 ms | 16 / 18 ms | 6 / 8 ms |
| 8 | 44 / 62 ms | 25 / 31 ms | 46 / 70 ms | 28 / 34 ms | 17 / 20 ms | 7 / 8 ms |
| 16 | 43 / 61 ms | 25 / 32 ms | 49 / 74 ms | 31 / 36 ms | 19 / 23 ms | 7 / 8 ms |
| 32 | 43 / 62 ms | 26 / 33 ms | 60 / 77 ms | 39 / 42 ms | 25 / 31 ms | 8 / 9 ms |

**GPU memory of the servers was not measured on the RX.** The benchmark reads it from
`nvidia-smi`, or from files of AMD's driver that exist on native Linux but not in WSL2.
On the T4 the peaks were 3315 MiB for naive, 4459 for ours and 13353 for vLLM.

### Quantization

Decoding speed in tokens/s, median of 3 runs. Peak memory is what PyTorch itself
allocated while generating, so here both machines were measured in the same way:

| Model | Weights | Batch 1, T4 | Batch 1, RX | Batch 8, T4 | Batch 8, RX | Perplexity, T4 | Perplexity, RX | Peak memory, T4 | Peak memory, RX |
|---|---|---|---|---|---|---|---|---|---|
| 0.5B | float32 | 23.3 | 45.9 | 216.7 | 357.9 | 18.797 | 18.797 | 2041 MB | 2112 MB |
| 0.5B | float16 | 27.8 | 49.0 | 220.8 | 418.3 | 18.790 | 18.789 | 1032 MB | 1103 MB |
| 0.5B | int8 | 22.2 | 41.8 | 138.0 | 326.0 | 18.727 | 18.727 | 675 MB | 746 MB |
| 1.5B | float16 | 23.5 | 41.2 | 174.0 | 308.5 | 12.655 | 12.655 | 3152 MB | 3223 MB |
| 1.5B | int8 | 10.9 | 25.3 | 85.5 | 196.5 | 12.695 | 12.695 | 1881 MB | 1952 MB |

### Speculative decoding

1.5B target, 0.5B draft model, fp16, median of 3 runs. In brackets: the difference from
normal decoding.

| Temperature | Guesses (k) | T4, tokens/s | RX, tokens/s | Accepted, T4 | Accepted, RX |
|---|---|---|---|---|---|
| 0.0 | none | 21.9 | 40.2 | - | - |
| 0.0 | 2 | 18.9 (-14%) | 35.4 (-12%) | 68% | 66% |
| 0.0 | 4 | 15.4 (-30%) | 30.0 (-25%) | 53% | 52% |
| 0.0 | 8 | 11.1 (-49%) | 21.2 (-47%) | 37% | 36% |
| 0.8 | none | 22.4 | 39.3 | - | - |
| 0.8 | 2 | 18.6 (-17%) | 35.1 (-11%) | 66% | 67% |
| 0.8 | 4 | 15.6 (-30%) | 28.6 (-27%) | 55% | 52% |
| 0.8 | 8 | 11.8 (-47%) | 22.1 (-44%) | 39% | 38% |

Greedy output was equal to normal decoding for all 8 prompts, for every k.

Raw data in `benchmarks/results/`: `rx9070xt-*.json`, `quantization-rx9070xt-*.json` and
`speculative-rx9070xt-fp16.json`.

## What the numbers say

**Batching works as well as on the T4.** With 32 clients ours is 16.2 times as fast as
naive, against 15.8. One slow naive run helps this figure: compared with naive's fastest
run it is 15.4.

**Our server does not use the faster GPU fully.** Three measurements point to this:

- vLLM runs the same model on the same GPU 4.3 times as fast with one client, where
  there is nothing to batch.
- With one sequence, the 0.5B model is only 1.2 times as fast as the 1.5B model, although
  its weights are three times smaller.
- The GPU was busy for 73% of the time with our server and for 100% with vLLM (median of
  samples every 5 seconds, `rx9070xt-gpu-log.csv`).

The likely reason is the work around the GPU. Our model starts many small operations from
Python, one after another, and a faster GPU does not shorten that part. vLLM joins
operations with `torch.compile`, records whole steps as graphs, and has a compiled
attention kernel (`TRITON_ATTN` on both machines). This was not measured separately.

**Int8 still costs speed, but less.** For the 1.5B model it decodes 1.6 times slower than
fp16, against 2.0 to 2.2 times on the T4. Perplexity is the same on both machines within
0.001.

**Speculative decoding is still slower than normal decoding**, by 11% to 47%. The draft
model is not much faster than the target, as on the T4.

**One thing got slower:** reading the prompts with the 0.5B model in float32 at batch 8
took 137 ms instead of 107. The cause is not known.

## Is the comparison fair?

**It compares two whole machines, not two GPUs.** The GPU maker, processor, driver,
operating system and CUDA or ROCm all differ. For vLLM the PyTorch and Python versions
and the compiled kernels differ too. A difference in speed is not caused by the GPU alone.

**Same work.** The load, the options of every server and the number of tokens are
identical.

**Same text.** On the RX, naive gave identical text for a prompt in all 960 requests.
Ours matched it in 945 and vLLM in 897. As on the T4, this comes from very few prompts:
one for ours and two for vLLM.

**One uneven result.** Naive with 32 clients measured 33.4, 37.9 and 38.2 tokens/s. The
cause is not known. All three runs are in the mean. In all other cases the runs differ by
less than 4%.

**The PC was not empty.** It also ran the Windows desktop, and two programs were open in
the background. The GPU did not report slowing down from heat; its hottest point
reached 77 degrees Celsius.

## Limitations

- One PC, measured once, in WSL2. Native Linux may give other numbers.
- Reading GPU memory from AMD's driver files was tested with imitated files only, never on
  a real AMD card.
- The Docker image was not tested on an AMD GPU.
- The other limitations of phase 7 apply here too.

## Running it

**1. The project.** The README has the
[commands for WSL2](../README.md#run-it-on-a-gpu). They install AMD's library
[librocdxg 1.2.0](https://github.com/ROCm/librocdxg/releases/tag/v1.2.0), which connects
Linux programs to the Windows driver, and set three variables:

| Variable | Why |
|---|---|
| `LD_LIBRARY_PATH` | where PyTorch finds `librocdxg.so` |
| `HSA_ENABLE_DXG_DETECTION=1` | use the Windows driver |
| `ROCPROFILER_REGISTER_ENABLED=0` | AMD's profiler crashes in WSL2 |

Check that this prints a ROCm version and not `None`, then add what the benchmark needs:

```text
python -c "import torch; print(torch.version.hip, torch.cuda.get_device_name())"
pip install -e ".[test,bench]"
```

PyTorch 2.14.1 for ROCm 7.14 found the GPU on this PC, but its first operation never
finished.

**2. vLLM.** It needs `gcc`, `g++` and an environment of its own with Python 3.14:

```text
pip install vllm==0.35.0+rocm101 --extra-index-url https://wheels.vllm.ai/rocm/0.35.0/rocm101
```

vLLM must not see the three variables above, because it brings its own ROCm 10.1. A small
script called `vllm` starts it with the right ones:

```text
#!/bin/sh
unset HSA_ENABLE_DXG_DETECTION ROCPROFILER_REGISTER_ENABLED
export LD_LIBRARY_PATH=/path/to/vllm-lib
exec /path/to/vllm-env/bin/vllm "$@"
```

`vllm-lib` is a folder with two links, `librocdxg.so` and `libhsa-runtime64.so`. They
point to the files with the same names and the ending `.so.1` in
`site-packages/_rocm_sdk_core/lib` of the vLLM environment.

**3. The benchmark.** Give it the script from step 2:

```text
python -m benchmarks.run_all --label my-gpu --hardware "my GPU" --vllm /path/to/script/vllm
python -m benchmarks.plots --label t4 --compare my-gpu
```

The main comparison took 39 minutes.
