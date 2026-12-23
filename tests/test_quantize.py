"""Tests of int8 quantization and of the perplexity measurement."""

import math

import pytest
import torch
from torch import nn

from benchmarks.quantization import window_losses
from engine.generate import generate_greedy
from engine.model import load_model
from engine.quantize import Int8Linear, quantize_model, quantize_per_channel, weight_bytes
from engine.scheduler import Request, Scheduler
from tests.conftest import PROMPTS


def restore(q, scale):
    return q.float() * scale[:, None]


def test_matches_hand_calculation():
    weight = torch.tensor([[1.27, -0.50, 0.004], [-2.54, 0.03, 1.00]])
    q, scale = quantize_per_channel(weight)
    # Row scales are 1.27 / 127 = 0.01 and 2.54 / 127 = 0.02.
    torch.testing.assert_close(scale, torch.tensor([0.01, 0.02]))
    # 0.004 / 0.01 = 0.4 -> 0;  0.03 / 0.02 = 1.5 -> 2
    assert q.tolist() == [[127, -50, 0], [-127, 2, 50]]
    assert q.dtype == torch.int8


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_error_is_at_most_half_a_step(dtype):
    torch.manual_seed(0)
    weight = (torch.randn(64, 256) * torch.logspace(-4, 1, 64)[:, None]).to(dtype)
    q, scale = quantize_per_channel(weight)
    error = (restore(q, scale) - weight.float()).abs()
    assert (error <= scale[:, None] * 0.5001).all()
    assert (q.abs().amax(dim=1) == 127).all()  # every row uses the full range


def test_zero_row_stays_zero():
    weight = torch.tensor([[0.0, 0.0], [1.0, -1.0]])
    q, scale = quantize_per_channel(weight)
    assert torch.equal(restore(q, scale)[0], torch.zeros(2))
    # A zero scale would mean 0 / 0 = NaN, and converting NaN to int8 is undefined:
    # it gives 0 on some hardware and garbage on other.
    assert (scale > 0).all()


def test_per_channel_beats_one_scale_when_a_row_has_large_weights():
    torch.manual_seed(0)
    weight = torch.randn(8, 512) * 0.01
    weight[0] *= 100
    q, scale = quantize_per_channel(weight)
    one_scale = weight.abs().max() / 127
    error = (restore(q, scale) - weight)[1:].pow(2).mean()
    one_scale_error = ((weight / one_scale).round() * one_scale - weight)[1:].pow(2).mean()
    assert error * 100 < one_scale_error


@pytest.mark.parametrize("bias", [True, False])
def test_layer_equals_a_normal_layer_with_restored_weights(bias):
    torch.manual_seed(0)
    linear = nn.Linear(16, 32, bias=bias)
    layer = Int8Linear(linear)
    x = torch.randn(2, 5, 16)
    linear.weight.data = restore(layer.weight, layer.scale)
    torch.testing.assert_close(layer(x), linear(x))


def test_fp16_layer_does_not_overflow():
    """Raw integers times these inputs would exceed the fp16 maximum of 65504."""
    linear = nn.Linear(1024, 4, bias=False)
    nn.init.constant_(linear.weight, 0.01)
    layer = Int8Linear(linear.half())
    out = layer(torch.full((1, 1024), 10.0, dtype=torch.float16))
    assert out.dtype == torch.float16
    torch.testing.assert_close(out, torch.full_like(out, 102.4), rtol=5e-3, atol=0)


def test_model_replaces_every_linear_layer_but_not_the_embedding(tiny_model):
    c = tiny_model.config
    linears = [m for m in tiny_model.modules() if isinstance(m, nn.Linear)]
    assert len(linears) == c.num_hidden_layers * 7
    weights = sum(m.weight.numel() for m in linears)
    rows = sum(m.out_features for m in linears)
    before = weight_bytes(tiny_model)
    tokens = torch.tensor([[1, 2, 3, 4]])
    expected = tiny_model(tokens)

    assert quantize_model(tiny_model) is tiny_model
    assert not any(isinstance(m, nn.Linear) for m in tiny_model.modules())
    assert sum(isinstance(m, Int8Linear) for m in tiny_model.modules()) == len(linears)
    assert tiny_model.embed_tokens.weight.dtype == torch.float32
    # Each weight shrinks from 4 bytes to 1; each row gains a 4-byte scale.
    assert weight_bytes(tiny_model) == before - 3 * weights + 4 * rows
    # Close to the original, but not identical, or nothing was quantized.
    difference = (tiny_model(tokens) - expected).abs().max()
    assert 0 < difference < 0.05 * expected.abs().max()


def test_window_losses_of_a_model_that_knows_nothing(tiny_model):
    """If every token is equally likely, perplexity is the vocabulary size."""
    nn.init.zeros_(tiny_model.embed_tokens.weight)
    losses = window_losses(tiny_model, torch.randint(0, 50, (3, 16)))
    assert [math.exp(loss) for loss in losses] == pytest.approx([50.0] * 3)


def test_window_losses_score_the_next_token(tiny_model):
    tokens = torch.tensor([[4, 9, 2, 33, 7]])
    log_probs = tiny_model(tokens)[0].log_softmax(dim=-1)
    by_hand = -sum(log_probs[i, tokens[0, i + 1]].item() for i in range(4)) / 4
    assert window_losses(tiny_model, tokens) == pytest.approx([by_hand])


def test_window_losses_refuse_nan(tiny_model):
    tiny_model.norm.weight.data[0] = float("nan")
    with pytest.raises(RuntimeError, match="overflowed"):
        window_losses(tiny_model, torch.tensor([[1, 2, 3]]))


@pytest.mark.parity
def test_int8_real_model_batched_equals_single(model_dir, token_ids):
    model = load_model(model_dir, torch.device("cpu"), torch.float32)
    prompts = {name: ids[0].tolist() for name, ids in token_ids.items()}
    original = {name: generate_greedy(model, p, 24) for name, p in prompts.items()}
    quantize_model(model)
    scheduler = Scheduler(model, max_slots=3, max_len=512, max_queue=10)
    outputs = {name: [] for name in PROMPTS}
    for name, prompt in prompts.items():
        scheduler.submit(Request(prompt, 24, on_event=outputs[name].append))
    while scheduler.unfinished:
        scheduler.step()
    print()
    for name, prompt in prompts.items():
        single = generate_greedy(model, prompt, 24)
        assert [e.token for e in outputs[name][:-1]] == single, name
        same = sum(a == b for a, b in zip(single, original[name]))
        print(f"{name}: {same} of 24 int8 tokens equal the float32 ones")
