"""Tests of greedy, temperature and top-p sampling."""

import pytest
import torch

from engine.generate import generate_greedy, generate_tokens
from engine.sampling import (
    GREEDY,
    SamplingParams,
    make_generator,
    probabilities,
    sample,
)

CPU = torch.device("cpu")
PROBS = torch.tensor([[0.15, 0.5, 0.05, 0.3]])
LOGITS = PROBS.log()


def test_temperature_zero_is_greedy():
    assert sample(LOGITS, GREEDY, make_generator(GREEDY, CPU)).tolist() == [1]


def test_temperature_one_keeps_the_model_probabilities():
    torch.testing.assert_close(probabilities(LOGITS, 1.0, 1.0), PROBS)


def test_temperature_matches_hand_calculation():
    # Dividing logits by 0.5 squares the probabilities before normalizing.
    expected = PROBS**2 / (PROBS**2).sum()
    torch.testing.assert_close(probabilities(LOGITS, 0.5, 1.0), expected)


def test_tiny_temperature_is_greedy_not_nan():
    probs = probabilities(LOGITS * 1000, 1e-30, 1.0)
    torch.testing.assert_close(probs, torch.tensor([[0.0, 1.0, 0.0, 0.0]]))


@pytest.mark.parametrize(
    "top_p, expected",
    [
        (0.01, [0, 1, 0, 0]),  # always keeps at least one token
        (0.6, [0, 0.5, 0, 0.3]),  # 0.5 is not enough, so 0.3 is added
        (0.9, [0.15, 0.5, 0, 0.3]),
        (1.0, [0.15, 0.5, 0.05, 0.3]),
    ],
)
def test_top_p_keeps_the_smallest_sufficient_set(top_p, expected):
    expected = torch.tensor([expected]) / sum(expected)
    torch.testing.assert_close(probabilities(LOGITS, 1.0, top_p), expected)


def test_top_p_treats_each_row_separately():
    both = torch.cat([LOGITS, LOGITS.flip(-1)])
    one = probabilities(LOGITS, 1.0, 0.6)
    torch.testing.assert_close(
        probabilities(both, 1.0, 0.6), torch.cat([one, one.flip(-1)])
    )


def test_sampled_frequencies_match_probabilities():
    params = SamplingParams(temperature=1.0, top_p=0.9, seed=0)
    n = 20_000
    tokens = sample(LOGITS.expand(n, -1), params, make_generator(params, CPU))
    frequencies = torch.bincount(tokens, minlength=4) / n
    # One standard deviation is at most sqrt(0.25 / 20000) = 0.0035.
    expected = probabilities(LOGITS, 1.0, 0.9)[0]
    torch.testing.assert_close(frequencies, expected, atol=0.015, rtol=0)
    assert frequencies[2] == 0


def test_same_seed_repeats_and_other_seeds_differ(tiny_model):
    # The tiny model is almost certain of its next token, so flatten it.
    def run(seed):
        params = SamplingParams(temperature=20.0, seed=seed)
        return list(generate_tokens(tiny_model, [1, 2], 20, sampling=params))

    assert run(7) == run(7)
    assert run(7) != run(8)
    assert run(None) != run(None)
    assert run(7) != generate_greedy(tiny_model, [1, 2], 20)


@pytest.mark.parametrize("bad", [{"temperature": -1}, {"top_p": 0}, {"top_p": 1.1}])
def test_invalid_parameters_are_rejected(bad):
    with pytest.raises(ValueError):
        SamplingParams(**bad)
