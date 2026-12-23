"""Fast tests of continuous batching on a tiny model, mostly one step at a time."""

import random
import threading

import pytest
import torch

from engine.generate import generate_tokens
from engine.sampling import GREEDY, SamplingParams
from engine.scheduler import Event, QueueFull, Request, Scheduler


class Recorder(torch.nn.Module):
    """Passes calls on to a model, recording their shapes. Can be told to fail."""

    def __init__(self, model):
        super().__init__()
        self.config, self.embed_tokens, self.model = model.config, model.embed_tokens, model
        self.shapes = []
        self.fail_on = None

    def forward(self, token_ids, cache=None, last_only=False):
        shape = tuple(token_ids.shape)
        self.shapes.append(shape)
        if self.fail_on and self.fail_on(shape):
            raise RuntimeError("injected failure")
        return self.model(token_ids, cache, last_only)


@pytest.fixture
def model(tiny_model):
    return Recorder(tiny_model)


def make_request(prompt, max_new_tokens, **options):
    """A request that collects its own events."""
    events = []
    request = Request(prompt, max_new_tokens, on_event=events.append, **options)
    request.events = events
    return request


def tokens_of(request):
    return [e.token for e in request.events if e.token is not None]


def reason_of(request):
    """The finish reason, checking that it came once and last."""
    reasons = [e.finish_reason for e in request.events if e.finish_reason]
    if reasons:
        assert len(reasons) == 1 and request.events[-1].finish_reason
    return reasons[0] if reasons else None


def run(scheduler, max_steps=500):
    for _ in range(max_steps):
        if not scheduler.unfinished:
            assert not scheduler.active and not scheduler.waiting
            assert scheduler.cache.length == 0
            return
        scheduler.step()
    raise AssertionError("the scheduler did not finish")


@pytest.mark.parametrize("seed", range(5))
def test_random_workload_matches_single_requests(model, seed):
    """Requests of random sizes join at random steps, over a dirty cache."""
    rng = random.Random(seed)
    scheduler = Scheduler(model, max_slots=3, max_len=40, max_queue=100)
    scheduler.cache.keys.uniform_(-100, 100)
    scheduler.cache.values.uniform_(-100, 100)
    requests = []
    for i in range(12):
        prompt = [rng.randrange(50) for _ in range(rng.randint(1, 20))]
        # The tiny model is almost certain of its next token. A high temperature
        # makes the output depend on all of its logits.
        sampling = GREEDY if i % 4 == 0 else SamplingParams(10.0, 0.95, seed=i)
        eos_ids = {rng.randrange(50) for _ in range(6)}
        requests.append(
            make_request(prompt, rng.randint(1, 20), sampling=sampling, eos_ids=eos_ids)
        )
    for request in requests:
        scheduler.submit(request)
        for _ in range(rng.randint(0, 4)):
            scheduler.step()
    run(scheduler)
    for r in requests:
        alone = list(
            generate_tokens(model, r.prompt, r.max_new_tokens, r.eos_ids, r.sampling)
        )
        assert tokens_of(r) == alone
        assert reason_of(r) == ("length" if len(alone) == r.max_new_tokens else "stop")
    assert {reason_of(r) for r in requests} == {"length", "stop"}


def test_requests_start_in_order_and_reuse_slots_at_once(model):
    scheduler = Scheduler(model, max_slots=2, max_len=40, max_queue=10)
    # Prompt lengths identify the requests in the recorded shapes.
    for prompt_len, new_tokens in [(5, 2), (6, 4), (7, 3)]:
        scheduler.submit(make_request([1] * prompt_len, new_tokens))
    run(scheduler)
    assert model.shapes == [
        (1, 5), (1, 6), (2, 1),  # A and B join; A finishes
        (1, 7), (2, 1),  # C takes the free slot in the very next step
        (2, 1),  # B and C finish together
    ]  # fmt: skip


def test_never_more_than_max_slots_and_no_empty_rows(model):
    scheduler = Scheduler(model, max_slots=3, max_len=40, max_queue=100)
    for i in range(10):
        scheduler.submit(make_request([1, 2], 1 + i % 5))
    for _ in range(50):
        model.shapes.clear()
        waiting = len(scheduler.waiting)
        scheduler.step()
        assert len(scheduler.active) <= 3
        for rows, tokens in model.shapes:
            assert (rows, tokens) == (1, 2) or 1 <= rows <= 3
        # Slots may only stay empty when nobody is waiting for them.
        if scheduler.waiting:
            assert model.shapes[-1] == (3, 1)
    assert waiting == 0 and not scheduler.unfinished


def test_one_token_request_never_occupies_a_slot(model):
    scheduler = Scheduler(model, max_slots=1, max_len=40, max_queue=10)
    requests = [make_request([1, 2, 3], 1) for _ in range(3)]
    for request in requests:
        scheduler.submit(request)
    scheduler.step()
    assert [reason_of(r) for r in requests] == ["length"] * 3
    assert model.shapes == [(1, 3)] * 3


@pytest.mark.parametrize("victim", [0, 1, 2, 3])
def test_cancelling_leaves_the_others_unchanged(model, victim):
    """Slots 0 to 2 are running, request 3 is still waiting."""

    def workload(cancel):
        scheduler = Scheduler(model, max_slots=3, max_len=40, max_queue=10)
        requests = [
            make_request([i + 1, 5, 9], 10, sampling=SamplingParams(10.0, seed=i))
            for i in range(4)
        ]
        for request in requests:
            scheduler.submit(request)
        for _ in range(3):
            scheduler.step()
        requests[victim].cancelled = cancel
        before = len(requests[victim].events)
        scheduler.step()
        if cancel:
            assert requests[victim].events[before:] == [Event(finish_reason="cancelled")]
        run(scheduler)
        return requests

    cancelled, normal = workload(True), workload(False)
    for i in range(4):
        if i != victim:
            assert cancelled[i].events == normal[i].events
            assert reason_of(cancelled[i]) == "length"


def test_cancelling_everything_at_once(model):
    scheduler = Scheduler(model, max_slots=3, max_len=40, max_queue=10)
    requests = [make_request([1, 2], 10) for _ in range(5)]
    for request in requests:
        scheduler.submit(request)
    scheduler.step()
    for request in requests:
        request.cancelled = True
    scheduler.step()
    assert [reason_of(r) for r in requests] == ["cancelled"] * 5
    run(scheduler)


def test_full_queue_is_rejected_and_recovers(model):
    scheduler = Scheduler(model, max_slots=1, max_len=40, max_queue=2)
    for _ in range(3):  # one to run and two to wait
        scheduler.submit(make_request([1], 3))
    with pytest.raises(QueueFull):
        scheduler.submit(make_request([1], 3))
    run(scheduler)
    late = make_request([1], 3)
    scheduler.submit(late)
    run(scheduler)
    assert reason_of(late) == "length"


@pytest.mark.parametrize("prompt, limit", [([], 1), ([1], 0), ([1] * 30, 12)])
def test_impossible_requests_are_rejected(model, prompt, limit):
    scheduler = Scheduler(model, max_slots=1, max_len=40, max_queue=2)
    with pytest.raises(ValueError):
        scheduler.submit(make_request(prompt, limit))
    scheduler.submit(make_request([1] * 30, 11))  # uses every position
    run(scheduler)


def test_failed_prefill_ends_only_that_request(model):
    scheduler = Scheduler(model, max_slots=3, max_len=40, max_queue=10)
    model.fail_on = lambda shape: shape == (1, 7)
    good, bad, late = (make_request([1] * n, 5) for n in (3, 7, 4))
    for request in (good, bad, late):
        scheduler.submit(request)
    run(scheduler)
    assert [reason_of(r) for r in (good, bad, late)] == ["length", "error", "length"]
    assert tokens_of(bad) == []


def test_failed_decode_ends_the_batch_and_the_next_requests_run(model):
    scheduler = Scheduler(model, max_slots=2, max_len=40, max_queue=10)
    model.fail_on = lambda shape: shape == (2, 1)
    first, second, late = (make_request([1] * 3, 5) for _ in range(3))
    for request in (first, second, late):
        scheduler.submit(request)
    scheduler.step()
    assert [reason_of(r) for r in (first, second, late)] == ["error", "error", None]
    run(scheduler)
    assert reason_of(late) == "length"


def test_engine_thread_runs_requests_and_stops(model):
    scheduler = Scheduler(model, max_slots=2, max_len=2000, max_queue=10)
    scheduler.start()
    done = threading.Event()
    quick = Request([1, 2], 3, on_event=lambda e: e.finish_reason and done.set())
    scheduler.submit(quick)
    assert done.wait(timeout=10)
    # Stopping must end requests that are still running, not leave them hanging.
    endless = [make_request([1, 2], 1900) for _ in range(3)]
    for request in endless:
        scheduler.submit(request)
    scheduler.stop()
    assert not scheduler.thread.is_alive()
    assert [reason_of(r) for r in endless] == ["error"] * 3
    with pytest.raises(RuntimeError, match="stopped"):
        scheduler.submit(make_request([1], 1))
