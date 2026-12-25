# Phase 6: speculative decoding

On a T4, speculative decoding with a 1.5B target and a 0.5B draft model is 14% to 49%
**slower** than normal decoding. Greedy output is identical. On Colab's CPU, two
guesses per round make it 11% faster.

One round of `generate_speculative` in `engine/speculative.py`:

```text
draft model guesses k tokens, one at a time
target model scores all k guesses in one pass
keep guesses up to the first rejected one, then add one token from the target
forget the rejected guesses in both caches
```

A round produces 1 to k + 1 tokens for one pass of the target model.

## Decisions

**Greedy: keep a guess only if it is the target's own most likely token.** So the
output is the target's greedy output, whatever the draft model guesses.

**Sampling: keep a guess x with probability min(1, p(x) / q(x)).** p is the target's
probability and q the draft's, both after temperature and top-p. That way x is
proposed and kept with probability min(p(x), q(x)). What is missing to reach p(x) is
max(0, p(x) - q(x)), so the replacement for a rejected guess is sampled from that,
rescaled to a sum of 1. The two parts add up to exactly p(x).

**Rollback only shortens the cache's length.** The mask already hides columns beyond
a row's length, and later tokens overwrite them. Nothing is copied or erased.

**The draft cache may fall behind.** If every guess is kept, the draft model has never
read its own last guess. The next round feeds it all the tokens it is missing.

**Drafting stops at an end token, and before the token limit.** Guesses beyond either
would be thrown away.

**Single requests only.** `--draft-model` needs `--mode naive`. In a batch, rows would
keep different numbers of guesses, which the scheduler does not handle.

## Correctness

- Greedy output equals normal decoding for the 1.5B and 0.5B pair in float32 on a CPU:
  five prompts, 32 tokens each, k = 4. The same holds for the 0.5B model with its int8
  copy as the draft.
- On the T4 it was also equal for all 8 benchmark prompts, for every k, in fp16 and
  float32. In fp16 this is not guaranteed: scoring several tokens in one pass rounds
  differently, which could change a near-tie.
- For sampling, the frequencies of all 64 possible 3-token outputs of a tiny model are
  compared with their exact probabilities.
- Twelve bugs were injected one at a time, and the tests caught all of them.

## Results

k is the number of guesses per round; 0 is normal decoding.

**T4, fp16**

| Temperature | k | Decode | Against normal | Guesses kept | Tokens per round |
|---|---|---|---|---|---|
| 0 | 0 | 21.88 tok/s | | | |
| 0 | 2 | 18.87 tok/s | 0.86x | 67.5% | 2.32 |
| 0 | 4 | 15.35 tok/s | 0.70x | 52.7% | 3.05 |
| 0 | 8 | 11.13 tok/s | 0.51x | 36.6% | 3.76 |
| 0.8 | 0 | 22.40 tok/s | | | |
| 0.8 | 2 | 18.61 tok/s | 0.83x | 65.6% | 2.29 |
| 0.8 | 4 | 15.58 tok/s | 0.70x | 54.9% | 3.10 |
| 0.8 | 8 | 11.84 tok/s | 0.53x | 39.4% | 3.92 |

**Colab CPU, float32, greedy**

| k | Decode | Against normal | Guesses kept | Tokens per round |
|---|---|---|---|---|
| 0 | 1.75 tok/s | | | |
| 2 | 1.94 tok/s | 1.11x | 50.0% | 1.94 |
| 4 | 1.31 tok/s | 0.75x | 39.1% | 2.38 |
| 8 | 0.87 tok/s | 0.49x | 22.6% | 2.48 |

Models: `Qwen/Qwen2.5-1.5B-Instruct` as the target, `Qwen/Qwen2.5-0.5B-Instruct` as the
draft. PyTorch 2.14.1+cu130, Python 3.13. Speed excludes the first token and is the
median of the repeats, after a warm-up.

- T4: 8 prompts, 64 new tokens, 3 repeats. A float32 run with 1 repeat gave similar
  speeds: 21.87, 17.75, 15.10 and 11.19 tok/s.
- CPU: Intel Xeon at 2.00 GHz, 2 virtual CPUs, 1 PyTorch thread. Only 2 prompts, 32 new
  tokens and 2 repeats, so this is a much smaller sample.

Raw data: `speculative-t4-fp16.json`, `speculative-t4-float32.json` and
`speculative-colab-cpu.json` in `benchmarks/results/`.

**Why it is slower on the T4.** The draft model is three times smaller but not much
faster there: each extra guess costs about 35 ms, and a normal token 46 ms. With k = 4 a
round takes 199 ms, the time of 4.4 normal tokens, but produces only 3.05.

**Why k = 2 helps on the CPU.** There an extra guess costs about 310 ms and a normal
token 570 ms, so guessing is relatively cheaper.

**More guesses do not help here.** One wrong guess wastes all later ones, so the share
that is kept falls as k grows, while every guess costs the same.

**It depends on the text.** With k = 4 and greedy decoding on the T4, 98% of the guesses
were kept for the quicksort prompt, but 41% to 56% for the other seven.

## Limitations

- It is slower than normal decoding with these two models, on the T4 and on the RX 9070
  XT of [phase 9](phase9-gpu-comparison.md). A target much larger than the draft should
  gain more, but this was not measured.
- One request at a time.
- k is fixed. Adapting it to the acceptance rate was not tried.
- Both models and two caches must fit in memory.
- With sampling, a seed gives different text than normal decoding does.

## Running it

```text
python -m server.app --mode naive --model Qwen/Qwen2.5-1.5B-Instruct --draft-model Qwen/Qwen2.5-0.5B-Instruct
python -m benchmarks.speculative --label speculative-gpu --hardware "your GPU"
pytest tests/test_speculative.py -m "not parity"
```

The server logs the acceptance rate after every request. To repeat the T4 run, use
`benchmarks/colab_speculative.ipynb`.
