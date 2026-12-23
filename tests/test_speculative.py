"""Speculative decoding must change the speed, never the output."""

import copy
import itertools
import logging
import os

import pytest
import torch

from engine.generate import generate_greedy, prefill
from engine.kv_cache import KVCache
from engine.model import Model, ModelConfig, load_model
from engine.quantize import quantize_model
from engine.sampling import SamplingParams, probabilities
from engine.speculative import (
    SpeculativeStats,
    accept_greedy,
    accept_sampled,
    generate_speculative,
)
from tests.conftest import PROMPTS
from tests.test_kv_cache import assert_same_logits

NEW_TOKENS = 30


def make_model(config, seed):
    torch.manual_seed(seed)
    return Model(config).eval().requires_grad_(False)


def with_noise(model, scale):
    """A copy that agrees with model only some of the time."""
    noisy = copy.deepcopy(model)
    torch.manual_seed(1)
    for weight in noisy.parameters():
        weight += scale * weight.std() * torch.randn_like(weight)
    return noisy


@pytest.fixture
def target(tiny_config):
    """A random model mostly repeats one token, which would hide wrong positions
    and bad rollbacks. Larger layer outputs and sharper attention make its output
    varied and dependent on the context."""
    model = make_model(tiny_config, 0)
    for layer in model.layers:
        layer.self_attn.q_proj.weight *= 20
        layer.self_attn.o_proj.weight *= 300
        layer.mlp.down_proj.weight *= 300
    return model


def test_target_output_is_varied(target):
    assert len(set(generate_greedy(target, [3], NEW_TOKENS))) > 15


# --- cache rollback ---


def test_truncated_cache_continues_like_a_fresh_one(tiny_model):
    device, dtype = torch.device("cpu"), torch.float32
    cache = KVCache(tiny_model.config, 1, 12, device, dtype)
    prefill(tiny_model, torch.tensor([[5, 6, 7, 8, 9, 10]]), cache)
    cache.truncate(3)
    assert cache.lengths.tolist() == [3]
    actual = tiny_model(torch.tensor([[20, 21]]), cache)
    expected = tiny_model(torch.tensor([[5, 6, 7, 20, 21]]))[:, 3:]
    assert_same_logits(actual, expected)


def test_truncate_never_makes_a_row_longer(tiny_model):
    cache = KVCache(tiny_model.config, 2, 8, torch.device("cpu"), torch.float32)
    cache.lengths[:] = torch.tensor([2, 6])
    cache.truncate(4)
    assert cache.lengths.tolist() == [2, 4]


# --- greedy ---


@pytest.mark.parametrize(
    "drafts, expected",
    [
        ([1, 2, 3], (3, 0)),  # all kept: the extra token comes from the last row
        ([1, 9, 3], (1, 2)),  # the third guess does not count after a miss
        ([9, 2, 3], (0, 1)),
        ([], (0, 1)),
    ],
)
def test_accept_greedy(drafts, expected):
    choices = [1, 2, 3, 0][: len(drafts) + 1]
    logits = torch.nn.functional.one_hot(torch.tensor(choices), 10).float()
    assert accept_greedy(logits, torch.tensor(drafts, dtype=torch.long)) == expected


@pytest.mark.parametrize("num_draft", [1, 2, 4, 7, 50])
@pytest.mark.parametrize("noise", [0.0, 0.05, 5.0])
def test_greedy_equals_normal_decoding(target, noise, num_draft):
    draft = with_noise(target, noise)
    for prompt in ([3], [1, 2, 3, 4], list(range(20))):
        for limit in (1, 2, 5, NEW_TOKENS):
            stats = SpeculativeStats()
            tokens = generate_speculative(
                target, draft, prompt, limit, num_draft=num_draft, stats=stats
            )
            assert list(tokens) == generate_greedy(target, prompt, limit)
            assert stats.accepted + stats.rounds + 1 == limit
            if noise == 0:
                assert stats.accepted == stats.drafted


def test_drafts_cover_good_partial_and_bad_acceptance(target):
    """Makes sure that the test above exercises all three cases."""
    rates = []
    for noise in (0.0, 0.05, 5.0):
        stats = SpeculativeStats()
        draft = with_noise(target, noise)
        for start in range(10):
            list(generate_speculative(target, draft, [start], NEW_TOKENS, stats=stats))
        rates.append(stats.acceptance_rate)
    assert rates[0] == 1
    assert 0.2 < rates[1] < 0.95
    assert rates[2] < 0.2


@pytest.mark.parametrize("noise", [0.0, 0.05, 5.0])
def test_stops_at_every_possible_end_token(target, noise):
    draft = with_noise(target, noise)
    full = generate_greedy(target, [1, 2, 3], NEW_TOKENS)
    for eos in set(full):
        tokens = generate_speculative(target, draft, [1, 2, 3], NEW_TOKENS, {eos})
        assert list(tokens) == full[: full.index(eos)]


def test_target_runs_once_per_round(target):
    """The point of the method: 1 prefill, then 3 rounds of 4 guesses + 1 token."""
    calls = []
    target.register_forward_pre_hook(lambda _, args: calls.append(args[0].shape[1]))
    list(generate_speculative(target, copy.deepcopy(target), [1, 2], 16, num_draft=4))
    # The deepcopy has the hook too, so keep only passes with several tokens:
    # the target's prefill, the draft's first pass and the rounds.
    assert calls.count(5) == 3


def test_acceptance_rate_is_logged(target, caplog):
    with caplog.at_level(logging.INFO, logger="engine.speculative"):
        list(generate_speculative(target, target, [1], 11, num_draft=4))
    assert "kept 8 of 8 guesses (100.0%) in 2 rounds" in caplog.text


@pytest.mark.parametrize(
    "change", [{"prompt": []}, {"max_new_tokens": 0}, {"num_draft": 0}]
)
def test_invalid_input_is_rejected(target, change):
    options = {"prompt": [1], "max_new_tokens": 5, **change}
    with pytest.raises(ValueError):
        next(generate_speculative(target, target, **options))


# --- sampling ---

P = torch.tensor([0.5, 0.3, 0.2, 0.0])


@pytest.mark.parametrize(
    "q",
    [
        [0.1, 0.2, 0.3, 0.4],  # often proposes a token that p never allows
        [0.5, 0.3, 0.2, 0.0],  # equal to p
        [0.0, 0.0, 1.0, 0.0],  # misses most of p
    ],
)
def test_rejection_sampling_follows_p(q):
    q = torch.tensor(q)
    after = torch.tensor([0.0, 0.0, 0.0, 1.0])  # follows a kept guess
    generator = torch.Generator().manual_seed(0)
    n, kept = 10_000, 0
    counts = torch.zeros(4)
    drafts = torch.multinomial(q, n, replacement=True, generator=generator)
    for draft in drafts:
        accepted, token = accept_sampled(
            torch.stack([P, after]), q[None], draft[None], generator
        )
        kept += accepted
        if accepted:
            assert token == 3
        counts[draft if accepted else token] += 1
    # One standard deviation is at most sqrt(0.25 / 10000) = 0.005.
    torch.testing.assert_close(counts / n, P, atol=0.02, rtol=0)
    assert kept / n == pytest.approx(torch.minimum(P, q).sum().item(), abs=0.02)


def test_equal_up_to_rounding_does_not_crash():
    p = torch.tensor([[0.5, 0.5], [0.5, 0.5]])
    q = torch.tensor([[0.5 + 1e-3, 0.5]])
    generator = torch.Generator().manual_seed(0)
    for _ in range(5000):  # about 10 of these reject with nothing missing from p
        assert accept_sampled(p, q, torch.tensor([0]), generator)[1] in (0, 1)


@pytest.mark.parametrize("top_p", [1.0, 0.8])
def test_sampled_text_follows_the_targets_distribution(top_p):
    """Compare whole outputs of 3 tokens with their exact probabilities."""
    config = ModelConfig(4, 16, 16, 1, 2, 1, 1e-6, 1e4)
    target, draft = make_model(config, 0), make_model(config, 1)
    temperature, prompt, runs = 8.0, [1, 2], 3000
    outputs = list(itertools.product(range(4), repeat=3))
    logits = target(torch.tensor([[*prompt, *o] for o in outputs]))[:, 1:4]
    probs = probabilities(logits.reshape(-1, 4), temperature, top_p).view(-1, 3, 4)
    exact = probs.gather(2, torch.tensor(outputs)[..., None]).prod(dim=1)[:, 0]

    counts, stats = dict.fromkeys(outputs, 0), SpeculativeStats()
    for seed in range(runs):
        sampling = SamplingParams(temperature, top_p, seed)
        tokens = generate_speculative(
            target, draft, prompt, 3, sampling=sampling, num_draft=2, stats=stats
        )
        counts[tuple(tokens)] += 1
    observed = torch.tensor(list(counts.values()), dtype=torch.float)
    assert 0.2 < stats.acceptance_rate < 0.95  # both outcomes are exercised
    assert observed[exact == 0].sum() == 0
    expected = exact[exact > 0] * runs
    chi_square = ((observed[exact > 0] - expected) ** 2 / expected).sum().item()
    # Its mean is the number of outputs - 1, and its variance twice that.
    freedom = len(expected) - 1
    assert chi_square < freedom + 4 * (2 * freedom) ** 0.5


def test_same_seed_repeats(target):
    def run(seed):
        params = SamplingParams(temperature=5.0, seed=seed)
        draft = with_noise(target, 0.05)
        return list(generate_speculative(target, draft, [1], 20, sampling=params))

    assert run(7) == run(7)
    assert run(7) != run(8)


# --- real models ---


@pytest.mark.parity
def test_real_models_equal_normal_decoding(model_dir, token_ids):
    """Float32 on CPU. The draft is an int8 copy, or MINI_INFER_TEST_DRAFT."""
    cpu = torch.device("cpu")
    target = load_model(model_dir, cpu, torch.float32)
    if name := os.environ.get("MINI_INFER_TEST_DRAFT"):
        draft = load_model(name, cpu, torch.float32)
    else:
        draft = load_model(model_dir, cpu, torch.float32)
        quantize_model(draft)
    print()
    for name in PROMPTS:
        prompt, stats = token_ids[name][0].tolist(), SpeculativeStats()
        tokens = list(generate_speculative(target, draft, prompt, 32, stats=stats))
        print(f"{name}: kept {stats.accepted} of {stats.drafted} guesses")
        assert tokens == generate_greedy(target, prompt, 32), name
