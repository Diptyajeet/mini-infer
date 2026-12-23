"""Fast tests of the KV cache and the generation loop on a tiny model."""

import pytest
import torch

from engine.generate import decode, generate_greedy, prefill
from engine.kv_cache import KVCache

TOKENS = torch.tensor([[3, 14, 15, 9, 26, 5, 35, 8], [2, 7, 18, 28, 1, 8, 2, 8]])


def make_cache(model, max_len=16, batch_size=2):
    return KVCache(model.config, batch_size, max_len, torch.device("cpu"), torch.float32)


def assert_same_logits(actual, expected):
    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=0)


def test_prefill_then_decode_matches_full_pass(tiny_model):
    full = tiny_model(TOKENS)
    cache = make_cache(tiny_model)
    assert_same_logits(prefill(tiny_model, TOKENS[:, :3], cache), full[:, 2])
    for i in range(3, TOKENS.shape[1]):
        assert cache.length == i
        assert_same_logits(decode(tiny_model, TOKENS[:, i], cache), full[:, i])


@pytest.mark.parametrize("split", range(1, TOKENS.shape[1]))
def test_prompt_can_be_split_anywhere(tiny_model, split):
    """The second chunk needs a mask that is causal but shows the whole cache."""
    cache = make_cache(tiny_model)
    first = tiny_model(TOKENS[:, :split], cache)
    second = tiny_model(TOKENS[:, split:], cache)
    assert_same_logits(torch.cat([first, second], dim=1), tiny_model(TOKENS))


def test_cache_is_never_reallocated(tiny_model):
    cache = make_cache(tiny_model)
    addresses = cache.keys.data_ptr(), cache.values.data_ptr()
    prefill(tiny_model, TOKENS[:, :3], cache)
    stored = cache.keys[..., :3, :].clone()
    decode(tiny_model, TOKENS[:, 3], cache)
    assert (cache.keys.data_ptr(), cache.values.data_ptr()) == addresses
    # Decoding appends; it must not touch what is already stored.
    assert torch.equal(cache.keys[..., :3, :], stored)
    # update() must return views, or every step would copy the whole cache.
    k = torch.zeros(2, 2, 1, tiny_model.config.head_dim)
    keys, values = cache.update(0, k, k)
    assert (keys.data_ptr(), values.data_ptr()) == addresses


def test_overflow_raises_and_leaves_cache_unchanged(tiny_model):
    cache = make_cache(tiny_model, max_len=4)
    prefill(tiny_model, TOKENS[:, :3], cache)
    keys, values = cache.keys.clone(), cache.values.clone()
    with pytest.raises(ValueError, match="cache is full: need 5 positions, have 4"):
        tiny_model(TOKENS[:, 3:5], cache)
    assert cache.length == 3
    assert torch.equal(cache.keys, keys) and torch.equal(cache.values, values)
    # The one remaining position is still usable.
    decode(tiny_model, TOKENS[:, 3], cache)
    assert cache.length == 4


def test_prefill_rejects_used_cache(tiny_model):
    cache = make_cache(tiny_model)
    prefill(tiny_model, TOKENS, cache)
    with pytest.raises(ValueError, match="empty cache"):
        prefill(tiny_model, TOKENS, cache)


def test_num_bytes_matches_formula(tiny_model):
    c = tiny_model.config
    per_token = c.num_hidden_layers * 2 * c.num_key_value_heads * c.head_dim * 4
    assert make_cache(tiny_model, max_len=16, batch_size=2).num_bytes == 2 * 16 * per_token


# --- generation loop: the model is replaced by a script -----------------------


class ScriptedModel(torch.nn.Module):
    """Predicts token + 1, so that the expected output is obvious."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embed_tokens = torch.nn.Embedding(config.vocab_size, 1)
        self.calls = []

    def forward(self, token_ids, cache=None, last_only=False):
        self.calls.append(token_ids.tolist()[0])
        if cache is not None:
            cache.advance(token_ids.shape[1])
        return torch.nn.functional.one_hot(token_ids + 1, self.config.vocab_size).float()


@pytest.mark.parametrize("use_cache", [True, False])
def test_generation_stops_at_length_limit(tiny_config, use_cache):
    model = ScriptedModel(tiny_config)
    assert generate_greedy(model, [5, 6], 3, use_cache=use_cache) == [7, 8, 9]


@pytest.mark.parametrize("use_cache", [True, False])
def test_generation_stops_at_eos_and_leaves_it_out(tiny_config, use_cache):
    model = ScriptedModel(tiny_config)
    assert generate_greedy(model, [5, 6], 10, eos_ids={9}, use_cache=use_cache) == [7, 8]
    assert generate_greedy(model, [8], 10, eos_ids={9}, use_cache=use_cache) == []


def test_cached_generation_feeds_only_the_new_token(tiny_config):
    model = ScriptedModel(tiny_config)
    generate_greedy(model, [5, 6], 3)
    assert model.calls == [[5, 6], [7], [8]]


@pytest.mark.parametrize("prompt, limit", [([], 1), ([1], 0)])
def test_generation_rejects_invalid_input(tiny_model, prompt, limit):
    with pytest.raises(ValueError):
        generate_greedy(tiny_model, prompt, limit)


# --- rows with different lengths ----------------------------------------------


def fill_with_garbage(cache):
    cache.keys.uniform_(-100, 100)
    cache.values.uniform_(-100, 100)


@pytest.mark.parametrize("garbage", [False, True])
def test_rows_of_different_lengths_match_separate_passes(tiny_model, garbage):
    """Unused positions may hold another request's data. It must never matter."""
    cache = make_cache(tiny_model, batch_size=3)
    if garbage:
        fill_with_garbage(cache)
    sequences = [[3, 14, 15, 9, 26], [2], [7, 18, 28]]
    for row, tokens in enumerate(sequences):
        logits = prefill(tiny_model, torch.tensor([tokens]), cache.rows(row, row + 1))
        assert_same_logits(logits, tiny_model(torch.tensor([tokens]))[:, -1])
    assert cache.lengths.tolist() == [5, 1, 3]
    for new_tokens in ([5, 6, 7], [8, 9, 10], [11, 12, 13]):
        logits = decode(tiny_model, torch.tensor(new_tokens), cache)
        for row, token in enumerate(new_tokens):
            sequences[row].append(token)
            alone = tiny_model(torch.tensor([sequences[row]]))[:, -1]
            assert_same_logits(logits[row : row + 1], alone)


def test_move_keeps_the_sequence_and_empties_the_source(tiny_model):
    cache = make_cache(tiny_model)
    fill_with_garbage(cache)
    prefill(tiny_model, TOKENS[:1, :6], cache.rows(0, 1))  # longer: leaves data behind
    prefill(tiny_model, TOKENS[1:, :3], cache.rows(1, 2))
    cache.move(1, 0)
    assert cache.lengths.tolist() == [3, 0]
    logits = decode(tiny_model, TOKENS[1:, 3], cache.rows(0, 1))
    assert_same_logits(logits, tiny_model(TOKENS[1:, :4])[:, -1])
