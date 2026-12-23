"""Turn logits into the next token: greedy, temperature and top-p."""

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class SamplingParams:
    temperature: float = 1.0  # 0 means greedy; higher means more random
    top_p: float = 1.0  # sample only from the most likely tokens
    seed: int | None = None  # None means different results every time

    def __post_init__(self):
        if self.temperature < 0:
            raise ValueError("temperature must be at least 0")
        if not 0 < self.top_p <= 1:
            raise ValueError("top_p must be above 0 and at most 1")


GREEDY = SamplingParams(temperature=0.0)


def make_generator(params: SamplingParams, device: torch.device) -> torch.Generator:
    """A private random source, so that requests cannot affect each other."""
    generator = torch.Generator(device)
    if params.seed is None:
        generator.seed()
    else:
        generator.manual_seed(params.seed)
    return generator


def probabilities(logits: Tensor, temperature: float, top_p: float) -> Tensor:
    """(B, V) logits -> (B, V) probabilities. temperature must be above 0."""
    # Subtracting the maximum does not change the softmax, but it keeps a tiny
    # temperature from producing +inf, which would turn into NaN.
    logits = logits.float()
    logits = (logits - logits.max(dim=-1, keepdim=True).values) / temperature
    probs = logits.softmax(dim=-1)
    if top_p < 1:
        # Keep the smallest set of top tokens whose total reaches top_p: drop a
        # token if those before it already do. The first is always kept.
        ordered, index = probs.sort(dim=-1, descending=True)
        total_before = ordered.cumsum(dim=-1) - ordered
        ordered = ordered.masked_fill(total_before >= top_p, 0.0)
        probs = torch.zeros_like(probs).scatter(-1, index, ordered)
        probs = probs / probs.sum(dim=-1, keepdim=True)
    return probs


def sample(logits: Tensor, params: SamplingParams, generator: torch.Generator) -> Tensor:
    """(B, V) logits -> (B,) token IDs."""
    if params.temperature == 0:
        return logits.argmax(dim=-1)
    probs = probabilities(logits, params.temperature, params.top_p)
    return torch.multinomial(probs, num_samples=1, generator=generator)[:, 0]
