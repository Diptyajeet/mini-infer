# Phase 5: int8 weight-only quantization

On a T4 with the 1.5B model, int8 weights take 42% less memory than fp16, perplexity
is 0.3% higher, and decoding is about half as fast.

`engine/quantize.py` stores the weights of every linear layer as int8. Each output
row has its own scale:

```text
scale = largest |weight| in the row / 127
q     = round(weight / scale)          int8, -127 to 127
weight is approximately q * scale      off by at most scale / 2
```

## Decisions

**One scale per output row.** With one scale for the whole matrix, a single large
weight would make all other rows less precise.

**Symmetric.** Zero maps to zero exactly, so there is no offset to store.

**Weight-only.** Activations stay in floating point, so no calibration data is
needed.

**The weight is scaled before the matrix product.** Multiplying the input by raw
integers first and scaling afterwards would be cheaper, but the sums can overflow
fp16, whose largest value is 65504.

**The embedding is not quantized.** In Qwen2.5 it is also the output head. It holds
28% of the 0.5B model's weights and 15% of the 1.5B model's, which limits the
saving.

**Weights are converted back at every call.** This keeps the layer simple and shows
the real cost of int8 without specialised kernels.

## Results on a laptop CPU

| Format | Math in | Weights | Perplexity | Decode, batch 1 | Decode, batch 8 | Prefill, batch 1 | Prefill, batch 8 |
|---|---|---|---|---|---|---|---|
| float32 | float32 | 1976.1 MB | 22.4498 | 16.87 tok/s | 92.53 tok/s | 204 ms | 1205 ms |
| fp16 | fp16 | 988.1 MB | 22.4377 | 21.54 tok/s | 36.35 tok/s | 1136 ms | 7872 ms |
| int8 | float32 | 903.9 MB | 22.3191 | 6.37 tok/s | 40.20 tok/s | 288 ms | 1275 ms |

Model: `Qwen/Qwen2.5-0.5B-Instruct`. Perplexity: the first 16 windows of 512 tokens
of the WikiText-2 raw test set (8,192 of 299,008 tokens), each window scored on its
own. Speed: 64 prompt tokens and 32 new tokens per sequence, median of 3 runs after
a warm-up. Hardware: Intel Core Ultra 5 125H, 14 PyTorch threads, PyTorch 2.16.0,
Windows 11. Raw data: `benchmarks/results/quantization-cpu.json`.

**Memory.** Int8 is 54% smaller than float32, but only 9% smaller than fp16. On a
CPU the embedding stays in float32, which takes 545 MB of the 904 MB. With an fp16
embedding, as on a GPU, the total is calculated to be about 630 MB, 36% less than
fp16.

**Speed.** Int8 decodes 2.6 times slower than float32 at batch 1 and 2.3 times
slower at batch 8, because every pass converts all weights again. During prefill
that cost is spread over many tokens: 1.4 times slower at batch 1 and 1.06 times at
batch 8. fp16 prefill is very slow on this CPU, which says nothing about GPUs.

**Quality.** The three perplexities are within 0.6% of each other. Int8 scores
slightly *better* here. On a sample this small, that should not be read as an
improvement; the T4 run uses the full test set.

**Generated text.** Int8 text is not identical to float32 text. Over 24 greedy
tokens, 1, 11, 13, 22 and 24 tokens were the same for the five test prompts. After
the first different token, the rest follows a different path. Batched int8 output
does equal single-request int8 output.

## Results on a T4

| Model | Format | Weights | Peak memory | Perplexity | Decode, batch 1 | Decode, batch 8 | Prefill, batch 1 | Prefill, batch 8 |
|---|---|---|---|---|---|---|---|---|
| 0.5B | float32 | 1976.1 MB | 2040.9 MB | 18.7969 | 23.34 tok/s | 216.66 tok/s | 45.0 ms | 107.2 ms |
| 0.5B | fp16 | 988.1 MB | 1032.1 MB | 18.7900 | 27.79 tok/s | 220.80 tok/s | 38.5 ms | 43.1 ms |
| 0.5B | int8 | 631.5 MB | 675.2 MB | 18.7272 | 22.24 tok/s | 138.04 tok/s | 46.6 ms | 53.2 ms |
| 1.5B | fp16 | 3087.4 MB | 3152.0 MB | 12.6548 | 23.52 tok/s | 174.02 tok/s | 47.6 ms | 82.1 ms |
| 1.5B | int8 | 1779.8 MB | 1881.5 MB | 12.6954 | 10.93 tok/s | 85.49 tok/s | 102.3 ms | 148.9 ms |

Int8 does its math in fp16 here. Models: `Qwen/Qwen2.5-0.5B-Instruct` and
`Qwen/Qwen2.5-1.5B-Instruct`. Perplexity: the full WikiText-2 raw test set, 584
windows of 512 tokens. Speed: 64 prompt tokens and 32 new tokens per sequence,
median of 3 runs after a warm-up. Peak memory is what PyTorch allocated while
generating. Hardware: Google Colab Tesla T4, PyTorch 2.14.1+cu130, Python 3.13.
Raw data: `quantization-t4-0.5b.json` and `quantization-t4-1.5b.json` in
`benchmarks/results/`.

**Memory.** Compared with fp16, int8 weights are 36% smaller for the 0.5B model and
42% smaller for the 1.5B model. The larger model gains more because its embedding is
a smaller share of the weights.

**Speed.** For the 1.5B model, int8 decodes 2.2 times slower than fp16 at batch 1 and
2.0 times slower at batch 8. For the 0.5B model it is 1.2 and 1.6 times slower.

**Quality.** Int8 raises the 1.5B model's perplexity by 0.3%, and 484 of the 584
windows get worse. It lowers the 0.5B model's perplexity by 0.3%, with 153 windows
worse. Both changes are small but larger than the noise between windows. The cause of
the 0.5B improvement was not investigated.

**Speeds vary between runs.** An earlier 0.5B run in the same session, before the fix
described below, gave 31.40 tok/s for float32 at batch 1 and 170.91 tok/s for int8 at
batch 8. The table has 23.34 and 138.04. Treat differences of up to about 35% as
possible noise. Perplexity agreed to within 0.0001.

## The fp16 overflow this run found

In the first T4 run, the 1.5B model returned NaN in fp16. The 0.5B model did not.
Attention computed `q @ k` and then divided by `sqrt(d)`. In layer 0 of the 1.5B
model, the undivided scores reached 255,197 on a test sentence, above fp16's limit of
65,504. After the division the largest was 22,556, which fits.

The fix is to divide `q` first: `(q / sqrt(d)) @ k`. The result is mathematically the
same, but no intermediate value overflows. `test_attention_scores_do_not_overflow_fp16`
fails with the old formula. The benchmark now stops if a loss is not finite.

After the fix, the 1.5B logits match transformers in float32 on a CPU: the largest
difference over five prompts is 2.66e-04, with a limit of 1e-3. The laptop results
above were measured before the fix.

## Limitations

- Int8 saves memory but costs speed. Fast int8 needs specialised kernels.
- A model is loaded in floating point first and then converted, so loading briefly
  needs more memory than running.
- The int8 server has not been tested on a GPU. Phases 7 and 9 ran the server on GPUs in
  fp16 only. The tests run on the CPU.
- For the same benchmark on an AMD GPU, see [phase 9](phase9-gpu-comparison.md).

## Running it

```text
python -m server.app --quantize int8
python benchmarks/quantization.py --label quantization-cpu --hardware "your CPU" --windows 16
pytest tests/test_quantize.py -m "not parity"
```

The benchmark took about 9 minutes on the laptop, mostly in fp16.

For the T4, create `mini-infer.zip` in the project folder, then open
`benchmarks/colab_quantization.ipynb` in Google Colab and follow its steps:

```text
tar -a -c -f mini-infer.zip --exclude __pycache__ benchmarks docs engine server tests pyproject.toml
```

That command is for Windows PowerShell. On Linux or macOS use `zip -r` instead.
