# Phase 4: continuous batching

The naive server spends a whole forward pass on one token for one request. The
scheduler runs one pass for many requests, which share the cost of reading the
model's weights. Requests join and leave at every step, so a short request never
waits for a long one to finish.

One step of `Scheduler.step` in `engine/scheduler.py`:

```text
drop cancelled requests -> prefill waiting requests into free slots
                        -> decode one token for every active request
                        -> free the slots of finished requests
```

## Decisions

**Every cache row has its own length.** The length gives each row's RoPE positions
and its mask. A token sees only columns up to its own position. This also hides the
unused part of a slot, which may still hold another request's data. The tests fill
the cache with garbage to check that nothing leaks.

**Active requests always fill the first rows.** When one finishes, the last active
row is copied into its place. That is one copy per finished request, instead of
computing empty rows at every step.

**One thread owns the model.** Web handlers only add requests to a queue and set a
`cancelled` flag. Tokens go back through `call_soon_threadsafe`, because asyncio
queues are not thread-safe.

**The queue is bounded.** At most `max_slots + max_queue` requests are accepted.
Beyond that the server answers HTTP 429 at once.

**Errors do not hang clients.** A failed prefill ends one request. A failed decode
ends all active ones, because they shared the pass. Later requests still run.

**Each request keeps its own sampling settings and random generator.**

## Correctness

Greedy output on the real 0.5B model equals single-request output in three
workloads of 10 requests, with prompts of 1 to 424 tokens: 8 slots at once, 3 slots
with a queue, and 4 slots with a request joining every third step.

## Results

| Concurrency | Tokens/s, naive | Tokens/s, batched | Ratio |
|---|---|---|---|
| 1 | 18.07 (17.73-18.42) | 16.80 (15.17-18.43) | 0.93x |
| 2 | 17.92 (17.55-18.29) | 26.25 (25.51-26.99) | 1.47x |
| 4 | 17.84 (17.82-17.86) | 44.68 (44.23-45.14) | 2.50x |
| 8 | 17.42 (17.14-17.69) | 65.37 (64.19-66.54) | 3.75x |

| Concurrency | Time to first token p50 / p95, naive | batched | Inter-token latency p50 / p95, naive | batched |
|---|---|---|---|---|
| 1 | 0.08 / 0.09 s | 0.08 / 0.13 s | 53.2 / 58.1 ms | 53.8 / 79.3 ms |
| 2 | 0.96 / 1.04 s | 0.12 / 0.16 s | 54.0 / 61.1 ms | 70.3 / 83.5 ms |
| 4 | 2.73 / 2.94 s | 0.19 / 0.31 s | 54.2 / 58.8 ms | 74.5 / 95.6 ms |
| 8 | 6.31 / 6.68 s | 0.34 / 0.62 s | 55.2 / 62.8 ms | 87.9 / 177.9 ms |

Model: `Qwen/Qwen2.5-0.5B-Instruct`. Settings: float32, greedy, 8 slots of 1,024
tokens (201 MB of cache), 16 new tokens per request, 8 short fixed prompts, 16
requests per run, 2 runs per level (min-max in brackets) after a warm-up. Hardware:
Intel Core Ultra 5 125H laptop CPU, 14 PyTorch threads, PyTorch 2.16.0, Windows 11.
Raw data: `benchmarks/results/phase4-naive-cpu.json` and `phase4-batched-cpu.json`.
Both modes generated the same text for every prompt.

A first attempt was discarded: another program was using the CPU during the naive
runs, which made naive look slower. Both modes were rerun on an idle machine.

**What gets worse:**

- Each request's tokens arrive more slowly: the median gap at concurrency 8 is
  87.9 ms instead of 55.2 ms.
- The p95 gap grows more, to 177.9 ms. Joining requests are prefilled while the
  others wait, which is a likely cause; it was not measured separately.
- At concurrency 1 batching cannot help. The measured mean is 7% lower, but the two
  batched runs differ by more than that (15.17 and 18.43), so this may be noise.

All requests here have similar lengths. The benchmark does not show how much is
gained over static batching when lengths differ.

## Limitations

- Prefill handles one prompt at a time and is not split into chunks. A long prompt
  pauses all running requests.
- All rows are padded to the longest active one, so one long request slows down the
  others in its batch.
- Every slot reserves `max_len` positions, even for short requests.
- The results above are for a CPU. For a T4 in fp16 with the 1.5B model, see
  `phase7-benchmarks.md`.

## Running it

```text
python -m server.app                          batched mode, 8 slots
python -m server.app --max-slots 4 --max-queue 16 --max-len 512
python -m server.app --mode naive             the Phase 3 baseline
pytest tests/test_scheduler.py                fast scheduler tests
pytest tests/test_batch_parity.py -s          real model
```
