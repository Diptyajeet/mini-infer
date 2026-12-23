# Phase 2: the KV cache

Without a cache, generating each token reprocesses the whole sequence. The causal
mask means earlier tokens never see later ones, so their keys and values never
change. `engine/kv_cache.py` stores them, and `engine/generate.py` uses them.

- **Prefill** processes the whole prompt once and fills the cache.
- **Decode** processes one new token and appends one position.

## Decisions

**Preallocated.** Space for `max_len` tokens is reserved once. Growing a tensor
with `torch.cat` would copy the whole cache at every step. The cost is that short
sequences still use the full amount of memory.

**One code path.** Prefill, decode and the uncached pass all use `Model.forward`.
The cache length gives the first new token's position, which sets both the RoPE
angles and the mask. A single new token gets a mask that hides nothing.

**Keys are stored after rotation.** A token's position never changes, so it only
needs rotating once.

**The length advances once per forward pass**, after every layer has written.
If the cache is full, the first layer raises before writing anything, so the
stored tokens remain valid.

**Only the last position's logits are computed** during generation. The output
projection covers 151,936 vocabulary entries, and the other rows would be unused.

## Memory

`layers x 2 x KV heads x head_dim x bytes per number`, for each token:

| Model | dtype | Per token | 2,048 tokens |
|---|---|---|---|
| 0.5B | float32 | 24,576 bytes | 50.3 MB |
| 1.5B | fp16 | 28,672 bytes | 58.7 MB |

These are calculated from the config. A test checks that the allocated size
follows the formula.

## Results

Greedy output is identical with and without the cache for all five prompts, over
32 new tokens each.

Time to generate those 32 tokens, including prefill:

| Prompt | Prompt tokens | Cached | Uncached | Speedup |
|---|---|---|---|---|
| single_token | 1 | 1.80 s | 2.61 s | 1.5x |
| english | 5 | 1.64 s | 3.08 s | 1.9x |
| code | 17 | 1.61 s | 3.26 s | 2.0x |
| non_english | 34 | 1.78 s | 5.20 s | 2.9x |
| long | 424 | 3.10 s | 41.20 s | 13.3x |

Model: `Qwen/Qwen2.5-0.5B-Instruct`. Settings: float32, batch size 1, CPU (Intel
Core Ultra 5 125H, 14 PyTorch threads), PyTorch 2.16.0, Windows 11. Each time is a
**single run** after a short warm-up, on a laptop with other apps open. Treat them
as an indication, not a benchmark. Phase 7 does repeated runs.

The speedup grows with sequence length, because uncached work per token grows with
the sequence while cached decoding still processes a single token.

## Limitations

- Every sequence in a batch must have the same length. Phase 4 adds slots.
- Repeating KV heads for grouped-query attention copies the layer's cached keys
  and values at each step. Avoiding that copy is a possible optimization.
- Cached and uncached logits can differ by rounding, because the matrix shapes
  differ. Two nearly tied tokens could in principle swap; none did in these tests.
- The results above are for a CPU. Later phases ran the cache on a T4 in fp16 with
  the 1.5B model; see `phase7-benchmarks.md`.

## Running the tests

```text
pytest -m "not parity"                       fast tests
pytest tests/test_generate_parity.py -s      real model, prints the timings
```
