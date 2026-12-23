# Phase 1: the model

`engine/model.py` implements Qwen2.5 and loads its published weights. It turns
token IDs into logits. It has no cache, sampling or text generation yet.

## Structure

```text
token IDs (B, T)
  -> embedding                        (B, T, D)
  -> N x block                        (B, T, D)
       x = x + attention(RMSNorm(x))
       x = x + SwiGLU(RMSNorm(x))
  -> RMSNorm
  -> multiply by the embedding matrix (B, T, V)
```

## Decisions

**Names match the checkpoint.** Attributes such as `self_attn.q_proj` use the
names in the safetensors file. Loading only strips the `model.` prefix.

**Loading is strict.** A missing, unexpected or wrongly shaped tensor is an
error. So is a config option we do not implement, such as an untied output head.
Otherwise the model would run and quietly give wrong logits.

**Loading uses little extra memory.** The model is created on PyTorch's meta
device, which allocates no storage. Tensors are then converted one at a time.

**RoPE pairs dimension `i` with `i + d/2`.** The original paper pairs neighbours.
The choice must match the one used in training.

**Attention is written out by hand.** PyTorch's `scaled_dot_product_attention`
can use faster kernels, but the explicit version shows every step. Switching is a
possible optimization, to be justified by a measurement.

**RMSNorm and softmax run in float32**, even if the weights are fp16. Squaring
can overflow fp16, whose largest value is 65504.

## Results

Compared with transformers 5.27.1 at every token position.
Model: `Qwen/Qwen2.5-0.5B-Instruct`. Settings: float32, CPU (Intel Core Ultra 5
125H), PyTorch 2.16.0, Python 3.14.6, Windows 11.

| Prompt | Tokens | Max absolute logit difference | Same top token everywhere |
|---|---|---|---|
| single_token | 1 | 0.00e+00 | yes |
| english | 5 | 3.24e-05 | yes |
| code | 17 | 2.10e-05 | yes |
| non_english | 34 | 6.33e-05 | yes |
| long | 424 | 3.81e-05 | yes |

The limit is 1e-3, and the largest logits are between 15 and 33. Differences this
small are consistent with float32 rounding: the two implementations do the same
math with operations in a different order.

## Limitations

- The 1.5B model and fp16 on CUDA were first tested in Phase 5, which found and fixed
  an fp16 overflow in the attention scores. See `phase5-quantization.md`.
- All sequences in a batch must have the same length, since there is no padding
  mask. Phase 4 adds per-request positions and masks.
- Every call recomputes the whole sequence. Phase 2 fixes this with a KV cache.
- Logits are computed for every position, although generation needs only the last.

## Running the tests

```text
python -m venv .venv
.venv\Scripts\activate            (Linux/macOS: source .venv/bin/activate)
pip install -e ".[test]"
pytest -m "not parity"            fast layer tests, no download
pytest -m parity -s               downloads about 1 GB, prints the differences
```

Set `MINI_INFER_TEST_MODEL=Qwen/Qwen2.5-1.5B-Instruct` to test the larger model.
