"""Batched greedy output must equal single-request output.

Real weights, float32 on CPU. Run with -s to see the workload.
"""

import pytest
import torch

from engine.generate import generate_greedy
from engine.model import load_model
from engine.scheduler import Request, Scheduler
from tests.conftest import PROMPTS

pytestmark = pytest.mark.parity

NEW_TOKENS = 32


@pytest.fixture(scope="module")
def model(model_dir):
    return load_model(model_dir, device=torch.device("cpu"), dtype=torch.float32)


@pytest.fixture(scope="module")
def alone(model, token_ids):
    """Every prompt generated on its own. Shorter limits are prefixes of this."""
    return {
        name: generate_greedy(model, ids[0].tolist(), NEW_TOKENS)
        for name, ids in token_ids.items()
    }


@pytest.mark.parametrize(
    "max_slots, steps_between",
    [
        (8, 0),  # all together: the shortest prompt is padded to the longest
        (3, 0),  # more requests than slots
        (4, 3),  # a request joins every third step
    ],
)
def test_batched_output_equals_single_output(
    model, alone, token_ids, max_slots, steps_between
):
    scheduler = Scheduler(model, max_slots, max_len=512, max_queue=100)
    jobs = []
    # Every prompt appears twice, with different limits, so slots free up at
    # different times.
    limits = [32, 9, 20, 14, 26, 5, 32, 17, 11, 23]
    for limit, name in zip(limits, [*PROMPTS, *reversed(PROMPTS)]):
        output = []
        request = Request(token_ids[name][0].tolist(), limit, on_event=output.append)
        jobs.append((name, limit, output))
        scheduler.submit(request)
        for _ in range(steps_between):
            scheduler.step()
    batch_sizes = []
    while scheduler.unfinished:
        batch_sizes.append(len(scheduler.active))
        scheduler.step()
    print(f"\nslots={max_slots}: {len(jobs)} requests, active per step: {batch_sizes}")
    for name, limit, output in jobs:
        assert output[-1].finish_reason == "length"
        assert [e.token for e in output[:-1]] == alone[name][:limit], name
