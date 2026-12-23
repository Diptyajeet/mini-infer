"""Token generation, with separate prefill and decode steps."""

from collections.abc import Collection, Iterator

import torch
from torch import Tensor

from engine.kv_cache import KVCache
from engine.model import Model
from engine.sampling import GREEDY, SamplingParams, make_generator, sample


@torch.inference_mode()
def prefill(model: Model, prompt_ids: Tensor, cache: KVCache) -> Tensor:
    """Process a whole prompt (B, T) and return the next-token logits (B, V)."""
    if cache.length:
        raise ValueError("prefill needs an empty cache")
    return model(prompt_ids, cache, last_only=True)[:, -1]


@torch.inference_mode()
def decode(model: Model, token_ids: Tensor, cache: KVCache) -> Tensor:
    """Process one new token per sequence (B,) and return the logits (B, V)."""
    return model(token_ids[:, None], cache)[:, -1]


def generate_tokens(
    model: Model,
    prompt: list[int],
    max_new_tokens: int,
    eos_ids: Collection[int] = (),
    sampling: SamplingParams = GREEDY,
    use_cache: bool = True,
) -> Iterator[int]:
    """Yield new tokens one by one, as soon as each is known.

    Stops after max_new_tokens or at an end-of-sequence token, which is not
    yielded. use_cache=False recomputes the whole sequence at every step; it
    exists as the reference for tests and timing.
    """
    if not prompt:
        raise ValueError("prompt must contain at least one token")
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be at least 1")

    weight = model.embed_tokens.weight
    generator = make_generator(sampling, weight.device)
    prompt_ids = torch.tensor([prompt], device=weight.device)
    if use_cache:
        # The last generated token is never fed back in, hence the -1.
        max_len = len(prompt) + max_new_tokens - 1
        cache = KVCache(model.config, 1, max_len, weight.device, weight.dtype)
        logits = prefill(model, prompt_ids, cache)
    else:
        logits = model(prompt_ids, last_only=True)[:, -1]

    sequence = list(prompt)
    for remaining in reversed(range(max_new_tokens)):
        token = sample(logits, sampling, generator)  # (1,)
        if token.item() in eos_ids:
            return
        sequence.append(token.item())
        yield token.item()
        if remaining == 0:
            return  # do not compute logits that nobody will use
        if use_cache:
            logits = decode(model, token, cache)
        else:
            ids = torch.tensor([sequence], device=weight.device)
            logits = model(ids, last_only=True)[:, -1]


def generate_greedy(
    model: Model,
    prompt: list[int],
    max_new_tokens: int,
    eos_ids: Collection[int] = (),
    use_cache: bool = True,
) -> list[int]:
    """Extend prompt with the most likely token at each step."""
    return list(
        generate_tokens(model, prompt, max_new_tokens, eos_ids, use_cache=use_cache)
    )
