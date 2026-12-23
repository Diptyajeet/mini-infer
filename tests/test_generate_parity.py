"""Greedy output must be identical with and without the cache.

Real weights, float32 on CPU. Run with -s to see the output and timings.
"""

import time

import pytest
import torch

from engine.generate import generate_greedy
from engine.model import load_model
from tests.conftest import PROMPTS

NEW_TOKENS = 32

pytestmark = pytest.mark.parity


@pytest.fixture(scope="module")
def model(model_dir):
    model = load_model(model_dir, device=torch.device("cpu"), dtype=torch.float32)
    generate_greedy(model, [1, 2, 3], 3)  # warm-up, so the timings are fair
    return model


@pytest.mark.parametrize("name", PROMPTS)
def test_greedy_output_is_identical_with_and_without_cache(name, model, token_ids):
    prompt = token_ids[name][0].tolist()
    outputs, seconds = {}, {}
    for use_cache in (True, False):
        start = time.perf_counter()
        # No end-of-sequence token, so every prompt is compared at full length.
        outputs[use_cache] = generate_greedy(model, prompt, NEW_TOKENS, use_cache=use_cache)
        seconds[use_cache] = time.perf_counter() - start
    print(
        f"\n{name}: {len(prompt)} prompt + {NEW_TOKENS} new tokens, "
        f"cached {seconds[True]:.2f}s, uncached {seconds[False]:.2f}s"
    )
    assert len(outputs[True]) == NEW_TOKENS
    assert outputs[True] == outputs[False]
