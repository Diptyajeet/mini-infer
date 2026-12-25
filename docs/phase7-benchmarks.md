# Phase 7: benchmarks

Three servers run the same model on the same GPU under the same load: our naive
server, our continuous batching server, and vLLM. With 32 clients on a T4, ours
produces 340 tokens/s: 15.8 times naive, and 42% of vLLM's 808.

One command starts each server, waits for it, warms it up, measures it and stops it.
At the end it prints a table and saves a plot:

```text
python -m benchmarks.run_all --label t4 --hardware "Google Colab T4" --vllm /path/to/vllm
```

## Results

![Speed and latency of the three servers](../benchmarks/results/t4-servers.png)

| Clients | Naive, tokens/s | Ours, tokens/s | vLLM, tokens/s | Ours / naive | vLLM / ours |
|---|---|---|---|---|---|
| 1 | 21.1 (20.7-21.4) | 21.2 (21.0-21.3) | 61.9 (58.5-65.2) | 1.0x | 2.9x |
| 4 | 21.1 (20.8-21.5) | 78.2 (77.7-78.5) | 223.3 (220.7-226.9) | 3.7x | 2.9x |
| 8 | 21.3 (21.0-21.8) | 140.4 (138.8-141.4) | 384.1 (379.9-392.3) | 6.6x | 2.7x |
| 16 | 21.5 (21.1-21.7) | 235.7 (229.5-240.0) | 622.6 (616.0-632.1) | 11.0x | 2.6x |
| 32 | 21.5 (21.0-21.8) | 340.2 (336.1-346.1) | 808.3 (783.1-845.2) | 15.8x | 2.4x |

Time to first token (TTFT), p50 / p95, including time spent in the queue:

| Clients | Naive | Ours | vLLM |
|---|---|---|---|
| 1 | 0.07 / 0.08 s | 0.07 / 0.08 s | 0.07 / 0.09 s |
| 4 | 9.20 / 9.57 s | 0.16 / 0.27 s | 0.14 / 0.16 s |
| 8 | 21.00 / 21.88 s | 0.29 / 0.50 s | 0.26 / 0.28 s |
| 16 | 44.25 / 46.15 s | 0.54 / 0.98 s | 0.38 / 0.49 s |
| 32 | 90.97 / 94.34 s | 1.09 / 2.03 s | 0.62 / 0.99 s |

Inter-token latency (ITL), p50 / p95:

| Clients | Naive | Ours | vLLM |
|---|---|---|---|
| 1 | 44 / 62 ms | 44 / 63 ms | 15 / 18 ms |
| 4 | 44 / 63 ms | 45 / 67 ms | 16 / 18 ms |
| 8 | 44 / 62 ms | 46 / 70 ms | 17 / 20 ms |
| 16 | 43 / 61 ms | 49 / 74 ms | 19 / 23 ms |
| 32 | 43 / 62 ms | 60 / 77 ms | 25 / 31 ms |

Peak GPU memory over the whole run, from `nvidia-smi` every 2 seconds:

| Server | Peak | What decides it |
|---|---|---|
| Naive | 3315 MiB | weights and one request |
| Ours | 4459 MiB | weights and 32 slots of 1,024 tokens (940 MB of cache) |
| vLLM | 13353 MiB | `--gpu-memory-utilization 0.9`: it reserves this share at startup |

vLLM's figure is a setting, not what this load needs. Its log reports a cache of
9.57 GiB, enough for 350 requests of 1,024 tokens.

**Settings.** `Qwen/Qwen2.5-1.5B-Instruct`, fp16, greedy, 64 new tokens per request
(end-of-text ignored), at most 1,024 tokens per request. Ours and vLLM run up to 32
requests together. 16 fixed prompts, alternating between 5-18 and 285-287 tokens. 64
requests per run and 3 runs per level, after a warm-up; speeds are the mean, with
the lowest and highest run in brackets. Clients send their next request as soon as
the last one ends. Hardware: Google Colab Tesla T4. Ours: PyTorch 2.14.1+cu130,
Python 3.13. vLLM 0.35.0 with PyTorch 2.14.0, Python 3.12, prefix caching off.
Raw data: `benchmarks/results/t4-naive.json`, `t4-batched.json`, `t4-vllm.json`.

## What the numbers say

**Batching is the large gain over naive.** Naive stays at 21 tokens/s however many
clients wait, so its queue grows: with 32 clients the median wait for a first token
is 91 seconds, against 1.1 for ours.

**Batching has a price.** With 32 clients the median gap between tokens is 60 ms
instead of 43, and the server uses 1.1 GiB more memory. With one client it gains
nothing.

**vLLM is faster at every level.** The gap is already 2.9x with one client, where
there is nothing to batch, so scheduling does not explain it: each forward pass is
faster. vLLM's log shows what it does and we do not:

- a compiled attention kernel (`TRITON_ATTN`), where we repeat the key/value heads,
  build the full score matrix and apply the softmax as separate operations;
- `torch.compile` and recorded CUDA graphs, which reduce the Python work per step;
- merged projections (q, k and v in one, gate and up in one).

These are likely reasons. How much each contributes was not measured.

**Our TTFT spreads more under load.** At 32 clients the p95 is 2.03 s against 0.99.
We prefill one prompt at a time, so the last request of a group waits for all the
others.

## Is the comparison fair?

**Same work.** Every request produced exactly 64 tokens on all three servers, one per
message.

**Same text.** Naive gave identical text for a prompt in all 960 requests. Ours
matched it in all requests up to 16 clients and in 180 of 192 with 32. vLLM matched in
894 of 960. Every difference is in one prompt, a weather report, whose text depends on
the batch. Rounding in fp16 between two almost equal tokens is the likely cause; the
logits were not inspected.

**A setting that had to change.** By default vLLM applies the model's
`generation_config.json`. Qwen's contains a repetition penalty of 1.1, which changes
even greedy output. A short trial showed different text, so vLLM now runs with
`--generation-config vllm`, and `run_all` prints how many texts agree.

**In vLLM's disfavour:** this version ran the model through its Transformers backend,
and FlashAttention 2 does not support the T4. On a newer GPU, an RX 9070 XT, vLLM's lead
was larger: see [phase 9](phase9-gpu-comparison.md).

## Limitations

- One model and one output length. As all requests have 64 tokens, they finish in
  groups, which suits batching. Mixed output lengths were not measured.
- These results are for a T4 only. [Phase 9](phase9-gpu-comparison.md) repeats them on
  an AMD GPU.
- The load generator shares the machine with the server.
- At most 32 clients. vLLM had memory for many more requests, so its highest
  throughput may be above 808 tokens/s.
- p95 values come from 192 requests per level.
- Memory is sampled, so a very short peak can be missed.
- vLLM is installed without a fixed version; a later one may give other numbers.
- Quantization and speculative decoding were measured alone, not under this load.

## Running it

On a T4, open `benchmarks/colab_servers.ipynb`. The full run took about 70 minutes,
most of it for the naive server. Finished servers are saved and skipped when the
command is repeated; `--force` measures them again.

```text
python -m benchmarks.run_all --help
pytest tests/test_run_all.py          tests against a fake server with known timing
```
