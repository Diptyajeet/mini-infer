"""Speculative decoding: a small draft model guesses, the target model checks.

One round:
    1. The draft model guesses the next few tokens, one at a time.
    2. The target model scores all the guesses in a single pass.
    3. Guesses are kept up to the first rejected one. The target then adds one
       token of its own, so every round produces at least one token.

The draft model affects only the speed, never which output is correct.
"""

import logging
from collections.abc import Collection, Iterator
from dataclasses import dataclass

import torch
from torch import Tensor

from engine.generate import prefill
from engine.kv_cache import KVCache
from engine.model import Model
from engine.sampling import GREEDY, SamplingParams, make_generator, probabilities, sample

logger = logging.getLogger(__name__)


@dataclass
class SpeculativeStats:
    rounds: int = 0
    drafted: int = 0  # tokens guessed by the draft model
    accepted: int = 0  # guesses the target model kept

    @property
    def acceptance_rate(self) -> float:
        return self.accepted / self.drafted if self.drafted else 0.0


def accept_greedy(logits: Tensor, drafts: Tensor) -> tuple[int, int]:
    """Keep guesses while they are the target's own most likely token.

    logits: (n + 1, V), the target's logits before each guess and after the last.
    drafts: (n,), the guessed tokens.
    Returns how many guesses are kept, and the token that follows them.
    """
    choices = logits.argmax(dim=-1)
    # cumprod turns 1, 1, 0, 1 into 1, 1, 0, 0: nothing counts after a miss.
    accepted = int((choices[:-1] == drafts).long().cumprod(dim=0).sum())
    return accepted, int(choices[accepted])


def accept_sampled(
    p: Tensor, q: Tensor, drafts: Tensor, generator: torch.Generator
) -> tuple[int, int]:
    """Rejection sampling: the kept tokens follow p, although q proposed them.

    p: (n + 1, V), the target's probabilities. q: (n, V), the draft's.

    A guess x is kept with probability min(1, p(x) / q(x)), so x is proposed and
    kept with probability min(p(x), q(x)). What is missing to reach p(x) is
    max(0, p(x) - q(x)), so that is what we sample from after a rejection.
    """
    n = len(drafts)
    guess = torch.arange(n, device=drafts.device)
    ratio = p[guess, drafts] / q[guess, drafts]
    keep = torch.rand(n, generator=generator, device=drafts.device) < ratio
    accepted = int(keep.long().cumprod(dim=0).sum())
    rest = p[accepted]
    if accepted < n:
        missing = (rest - q[accepted]).clamp(min=0)
        # If p and q are equal up to rounding, nothing may be left. Then use p.
        if missing.sum() > 0:
            rest = missing
    # multinomial rescales its weights to a sum of 1.
    return accepted, int(torch.multinomial(rest, 1, generator=generator))


@torch.inference_mode()
def draft_tokens(
    draft: Model,
    sequence: list[int],
    cache: KVCache,
    count: int,
    eos_ids: Collection[int],
    sampling: SamplingParams,
    generator: torch.Generator,
) -> tuple[list[int], list[Tensor]]:
    """Guess up to count tokens after sequence, stopping after an end token.

    Returns the tokens and, when sampling, the probabilities (1, V) each one was
    drawn from.
    """
    # The cache may be behind: by the whole prompt in the first round, and by two
    # tokens after a round in which every guess was kept.
    new = sequence[cache.length :]
    tokens, probs = [], []
    for _ in range(count):
        ids = torch.tensor([new], device=cache.keys.device)
        logits = draft(ids, cache, last_only=True)[:, -1]
        if sampling.temperature == 0:
            token = logits.argmax(dim=-1)
        else:
            probs.append(probabilities(logits, sampling.temperature, sampling.top_p))
            token = torch.multinomial(probs[-1], 1, generator=generator)[:, 0]
        new = [token.item()]
        tokens += new
        if new[0] in eos_ids:
            break
    return tokens, probs


@torch.inference_mode()
def check_drafts(
    target: Model,
    last_token: int,
    tokens: list[int],
    probs: list[Tensor],
    cache: KVCache,
    sampling: SamplingParams,
    generator: torch.Generator,
) -> tuple[int, int]:
    """Score all guesses in one pass. Returns the same as the accept functions."""
    ids = torch.tensor([[last_token, *tokens]], device=cache.keys.device)
    logits = target(ids, cache)[0]  # (n + 1, V)
    if sampling.temperature == 0:
        return accept_greedy(logits, ids[0, 1:])
    p = probabilities(logits, sampling.temperature, sampling.top_p)
    q = torch.cat(probs) if probs else p[:0]
    return accept_sampled(p, q, ids[0, 1:], generator)


def generate_speculative(
    target: Model,
    draft: Model,
    prompt: list[int],
    max_new_tokens: int,
    eos_ids: Collection[int] = (),
    sampling: SamplingParams = GREEDY,
    num_draft: int = 4,
    stats: SpeculativeStats | None = None,
) -> Iterator[int]:
    """Like generate_tokens, but with a draft model guessing num_draft tokens.

    Greedy output equals normal decoding. Sampled output follows the same
    distribution, but a given seed produces different text.
    """
    if not prompt:
        raise ValueError("prompt must contain at least one token")
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be at least 1")
    if num_draft < 1:
        raise ValueError("num_draft must be at least 1")
    if target.config.vocab_size != draft.config.vocab_size:
        raise ValueError("the two models must have the same vocabulary")

    stats = stats if stats is not None else SpeculativeStats()
    limit = len(prompt) + max_new_tokens
    caches = []
    for model in (target, draft):
        weight = model.embed_tokens.weight
        caches.append(KVCache(model.config, 1, limit - 1, weight.device, weight.dtype))
    target_cache, draft_cache = caches
    device = target.embed_tokens.weight.device
    generator = make_generator(sampling, device)

    sequence = list(prompt)
    logits = prefill(target, torch.tensor([prompt], device=device), target_cache)
    new = sample(logits, sampling, generator).tolist()
    try:
        while True:
            for token in new:
                if token in eos_ids:
                    return
                sequence.append(token)
                yield token
            remaining = limit - len(sequence)
            if remaining == 0:
                return
            # The target adds one token, so the draft guesses at most the others.
            tokens, probs = draft_tokens(
                draft,
                sequence,
                draft_cache,
                min(num_draft, remaining - 1),
                eos_ids,
                sampling,
                generator,
            )
            accepted, next_token = check_drafts(
                target, sequence[-1], tokens, probs, target_cache, sampling, generator
            )
            # Forget the rejected guesses. next_token is in neither cache yet.
            target_cache.truncate(len(sequence) + accepted)
            draft_cache.truncate(len(sequence) + accepted)
            new = [*tokens[:accepted], next_token]
            stats.rounds += 1
            stats.drafted += len(tokens)
            stats.accepted += accepted
    finally:  # also when the caller stops early
        logger.info(
            "speculative decoding: kept %d of %d guesses (%.1f%%) in %d rounds",
            stats.accepted,
            stats.drafted,
            100 * stats.acceptance_rate,
            stats.rounds,
        )
