"""Tests of the HTTP API, over real connections to a local server.

The fast tests replace the model with a script, so that the expected text and
the time per token are known.
"""

import asyncio
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

import httpx
import pytest
import torch
import uvicorn
from tokenizers import Tokenizer

from benchmarks.load_test import percentiles, run_level, summarize
from engine.generate import generate_greedy
from engine.model import Model, ModelConfig, load_model
from engine.scheduler import Scheduler
from server.app import create_app
from tests.conftest import PROMPTS

SCRIPT = "नमस्ते 🙂 ok"
EOS = 256


@contextmanager
def serve(app):
    """Run app on a free local port and yield a client connected to it."""
    server = uvicorn.Server(uvicorn.Config(app, port=0, log_level="warning"))
    thread = threading.Thread(target=server.run)
    thread.start()
    try:
        deadline = time.monotonic() + 10
        while not server.started:
            assert thread.is_alive() and time.monotonic() < deadline
            time.sleep(0.01)
        port = server.servers[0].sockets[0].getsockname()[1]
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=30) as client:
            yield client
    finally:
        server.should_exit = True
        thread.join(timeout=10)


class ScriptedModel(torch.nn.Module):
    """Continues the prompt "hi" with SCRIPT and then EOS. Records who runs when."""

    def __init__(self, tokenizer):
        super().__init__()
        self.config = ModelConfig(257, 8, 8, 1, 1, 1, 1e-6, 1e4)
        self.embed_tokens = torch.nn.Embedding(257, 8)
        self.script = tokenizer.encode(SCRIPT).ids + [EOS]
        self.delay = 0.0
        self.calls = []  # the cache of every pass; in naive mode, one per request
        self.active = 0
        self.max_active = 0
        self.fail = False

    def forward(self, token_ids, cache=None, last_only=False):
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        cache.advance(token_ids.shape[1])
        self.calls.append(cache)
        time.sleep(self.delay)
        logits = torch.zeros(token_ids.shape[0], 1, 257)
        for row, length in enumerate(cache.lengths.tolist()):
            step = length - len("hi")
            logits[row, 0, self.script[step % len(self.script)]] = 1.0
        self.active -= 1
        if self.fail:
            raise RuntimeError("injected failure")
        return logits


def tiny_app(model, tokenizer, mode, max_slots=4, max_queue=8):
    scheduler = None
    if mode == "batched":
        scheduler = Scheduler(model, max_slots, 1000, max_queue)
    return create_app(model, tokenizer, "tiny", {EOS}, 1000, scheduler)


@pytest.fixture(scope="module", params=["naive", "batched"])
def running(request, byte_tokenizer):
    model = ScriptedModel(byte_tokenizer)
    with serve(tiny_app(model, byte_tokenizer, request.param)) as client:
        yield model, client


# For behaviour that only one mode has.
naive_only = pytest.mark.parametrize("running", ["naive"], indirect=True)


@pytest.fixture
def model(running):
    model = running[0]
    model.delay, model.calls, model.max_active, model.fail = 0.0, [], 0, False
    return model


@pytest.fixture
def client(running, model):
    return running[1]


def complete(client, **body):
    body = {"prompt": "hi", "max_tokens": 100, "temperature": 0, **body}
    return client.post("/v1/completions", json=body)


def read_stream(client, **body):
    body = {"prompt": "hi", "max_tokens": 100, "temperature": 0, "stream": True, **body}
    with client.stream("POST", "/v1/completions", json=body) as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        events = [line.removeprefix("data: ") for line in response.iter_lines() if line]
    assert events[-1] == "[DONE]"
    return [json.loads(event)["choices"][0] for event in events[:-1]]


def test_complete_response(client):
    body = complete(client).json()
    assert body["object"] == "text_completion" and body["model"] == "tiny"
    assert body["choices"][0]["text"] == SCRIPT
    assert body["choices"][0]["finish_reason"] == "stop"
    n = len(SCRIPT.encode())
    assert body["usage"] == {
        "prompt_tokens": 2,
        "completion_tokens": n,
        "total_tokens": 2 + n,
    }


def test_stream_has_the_same_text_in_whole_characters(client):
    choices = read_stream(client)
    assert [c["text"] for c in choices] == [*SCRIPT, ""]
    assert [c["finish_reason"] for c in choices] == [None] * len(SCRIPT) + ["stop"]


def test_max_tokens_and_ignore_eos(client):
    n = len(SCRIPT.encode())
    # Reaching the limit just before the end token still counts as "length".
    for limit in (1, n):
        body = complete(client, max_tokens=limit).json()
        assert body["usage"]["completion_tokens"] == limit
        assert body["choices"][0]["finish_reason"] == "length"
    body = complete(client, max_tokens=n + 5, ignore_eos=True).json()
    assert body["usage"]["completion_tokens"] == n + 5


@pytest.mark.parametrize(
    "change, status",
    [
        ({"prompt": ""}, 422),
        ({"prompt": ["a", "b"]}, 422),
        ({"max_tokens": 0}, 422),
        ({"temperature": -1}, 422),
        ({"top_p": 0}, 422),
        ({"n": 2}, 422),  # an option we do not support
        ({"model": "other"}, 404),
        ({"max_tokens": 999}, 400),  # 2 prompt tokens + 999 > 1000
    ],
)
def test_invalid_requests_are_rejected(client, model, change, status):
    response = complete(client, **change)
    assert response.status_code == status
    assert response.json()["detail"]
    assert not model.calls


@naive_only
def test_simultaneous_requests_run_one_at_a_time(client, model):
    model.delay = 0.002
    with ThreadPoolExecutor(4) as pool:
        futures = [pool.submit(read_stream, client) for _ in range(4)]
        texts = ["".join(c["text"] for c in f.result()) for f in futures]
    assert texts == [SCRIPT] * 4
    assert model.max_active == 1
    # The passes of one request must be consecutive, not mixed with others.
    order = [id(cache) for cache in model.calls]
    switches = sum(a != b for a, b in zip(order, order[1:]))
    assert len(set(order)) == 4 and switches == 3


def test_batched_requests_share_steps_and_stay_separate(byte_tokenizer):
    model = ScriptedModel(byte_tokenizer)
    model.delay = 0.02
    limits = [3, 25, 12, 6, 18, 9]  # more requests than slots
    with serve(tiny_app(model, byte_tokenizer, "batched")) as client:
        with ThreadPoolExecutor(6) as pool:
            jobs = [pool.submit(complete, client, max_tokens=n) for n in limits]
            texts = [job.result().json()["choices"][0]["text"] for job in jobs]
    script = SCRIPT.encode()
    assert texts == [script[:n].decode(errors="replace") for n in limits]
    assert model.max_active == 1
    assert len(model.calls) < sum(min(n, len(script)) for n in limits)


def test_batched_tokens_arrive_as_soon_as_they_are_computed(byte_tokenizer):
    model = ScriptedModel(byte_tokenizer)
    model.delay = 0.03
    model.script = [ord("a") - ord("!")]
    body = {"prompt": "hi", "max_tokens": 15, "temperature": 0, "stream": True}
    arrivals = []
    with serve(tiny_app(model, byte_tokenizer, "batched")) as client:
        with client.stream("POST", "/v1/completions", json=body) as response:
            for line in response.iter_lines():
                if "choices" in line:
                    arrivals.append(time.monotonic())
    gaps = sorted(b - a for a, b in zip(arrivals[:15], arrivals[1:15]))
    # Evenly spaced, not in clumps (which would show up as gaps near zero).
    assert len(gaps) == 14 and gaps[3] > 0.015 and gaps[7] < 0.06


def test_full_queue_returns_429_and_recovers(byte_tokenizer):
    model = ScriptedModel(byte_tokenizer)
    model.delay = 0.1
    app = tiny_app(model, byte_tokenizer, "batched", max_slots=1, max_queue=1)
    with serve(app) as client, ThreadPoolExecutor(6) as pool:
        jobs = [
            pool.submit(complete, client, max_tokens=5, stream=i % 2 == 0)
            for i in range(6)
        ]
        responses = [job.result() for job in jobs]
        assert sorted(r.status_code for r in responses) == [200] * 2 + [429] * 4
        rejected = next(r for r in responses if r.status_code == 429)
        assert "full" in rejected.json()["detail"] and rejected.headers["retry-after"]
        assert complete(client, max_tokens=1).status_code == 200


def test_model_failure_is_reported_and_the_server_survives(client, model):
    model.fail = True
    response = complete(client)
    assert response.status_code == 500
    assert "generation failed" in response.json()["detail"]
    body = {"prompt": "hi", "stream": True}
    lines = client.post("/v1/completions", json=body).text.split("\n\n")
    assert "generation failed" in json.loads(lines[0].removeprefix("data: "))["error"]["message"]
    assert lines[1] == "data: [DONE]"
    model.fail = False
    assert complete(client).json()["choices"][0]["text"] == SCRIPT


def test_health_responds_while_generating(client, model):
    model.delay = 0.5
    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(complete, client, max_tokens=2)
        while not model.active:
            time.sleep(0.001)
        start = time.monotonic()
        assert client.get("/health").json()["status"] == "ok"
        assert time.monotonic() - start < 0.25  # less than one model step
        assert not future.done()


@pytest.mark.parametrize("stream", [True, False])
def test_disconnect_stops_generation(client, model, stream):
    model.delay = 0.02
    body = {
        "prompt": "hi",
        "max_tokens": 900,
        "temperature": 0,
        "ignore_eos": True,
        "stream": stream,
    }
    if stream:
        with client.stream("POST", "/v1/completions", json=body) as response:
            next(response.iter_lines())
    else:
        with pytest.raises(httpx.ReadTimeout):
            client.post("/v1/completions", json=body, timeout=0.2)
    # 900 tokens would take 18 s. The next request must not wait for them.
    start = time.monotonic()
    assert complete(client, max_tokens=1).status_code == 200
    assert time.monotonic() - start < 2
    assert model.max_active == 1
    # In batched mode the next request may use another slot, so also check that
    # the abandoned one has stopped using the model.
    time.sleep(0.3)
    calls = len(model.calls)
    time.sleep(model.delay * 5)
    assert len(model.calls) == calls < 100


def test_disconnect_never_lets_the_next_request_overlap(client, model):
    """The model may be mid-step when a client leaves. The next request, already
    waiting for the lock, must not start until that step has finished."""
    model.delay = 0.2
    body = {"prompt": "hi", "max_tokens": 900, "temperature": 0, "stream": True}
    with ThreadPoolExecutor(1) as pool:
        with client.stream("POST", "/v1/completions", json=body) as response:
            waiting = pool.submit(complete, client, max_tokens=2)
            next(response.iter_lines())
            time.sleep(model.delay / 2)  # leave in the middle of the next step
            assert model.active == 1
        assert waiting.result().status_code == 200
    assert model.max_active == 1


@naive_only
def test_client_that_leaves_the_queue_is_skipped(client, model):
    model.delay = 0.05
    with ThreadPoolExecutor(1) as pool:
        first = pool.submit(complete, client, max_tokens=10)
        while not model.calls:
            time.sleep(0.001)
        with pytest.raises(httpx.ReadTimeout):  # leaves while still waiting
            client.post("/v1/completions", json={"prompt": "hi"}, timeout=0.1)
        assert first.result().status_code == 200
    assert complete(client, max_tokens=1).status_code == 200
    assert len({id(cache) for cache in model.calls}) == 2


@naive_only
def test_load_generator_measures_a_known_server(client, model):
    model.delay = 0.02
    settings = {"max_tokens": 5, "temperature": 0, "ignore_eos": True, "stream": True}
    model.script, script = [ord("a") - ord("!")] * 10, model.script

    async def measure():
        async with httpx.AsyncClient(base_url=client.base_url, timeout=30) as c:
            return await run_level(c, settings, concurrency=2, num_requests=4)

    try:
        run = asyncio.run(measure())
    finally:
        model.script = script
    assert len(run["requests"]) == 4
    assert all(len(r["arrivals"]) == 5 for r in run["requests"])
    summary = summarize([run])
    # 20 tokens, one at a time, at 20 ms or more each.
    assert run["seconds"] >= 0.4
    assert summary["tokens_per_second"]["mean"] == pytest.approx(20 / run["seconds"])
    assert 0.015 < summary["inter_token_latency"]["p50"] < 0.06
    # The second client waits for the first one's 5 tokens.
    assert summary["time_to_first_token"]["p95"] > 0.1


def test_speculative_server_gives_the_same_text(byte_tokenizer, caplog):
    config = ModelConfig(256, 16, 16, 1, 2, 1, 1e-6, 1e4)
    torch.manual_seed(0)
    model, draft = (Model(config).eval().requires_grad_(False) for _ in range(2))
    options = {"prompt": "hi there", "max_tokens": 20, "temperature": 0}
    texts = []
    for extra in ({}, {"draft_model": draft, "num_draft": 3}):
        app = create_app(model, byte_tokenizer, "tiny", set(), 100, **extra)
        with caplog.at_level("INFO", logger="engine.speculative"), serve(app) as client:
            texts.append(complete(client, **options).json()["choices"][0]["text"])
            assert client.get("/health").json()["num_draft"] == extra.get("num_draft", 0)
    assert texts[0] == texts[1]
    assert len(caplog.records) == 1  # only the second server used the draft model


def test_speculative_decoding_needs_naive_mode(byte_tokenizer, tiny_model):
    scheduler = Scheduler(tiny_model, 2, 100, 2)
    with pytest.raises(ValueError, match="naive"):
        create_app(
            tiny_model, byte_tokenizer, "tiny", set(), 100, scheduler, tiny_model
        )


def test_percentiles():
    values = [float(i) for i in range(101)]
    assert percentiles(values) == {"p50": 50.0, "p95": 95.0}
    assert percentiles([3.0]) == {"p50": 3.0, "p95": 3.0}


@pytest.mark.parity
def test_real_model_matches_generate_greedy(model_dir):
    model = load_model(model_dir, torch.device("cpu"), torch.float32)
    tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    prompt = PROMPTS["non_english"]
    expected = tokenizer.decode(generate_greedy(model, tokenizer.encode(prompt).ids, 24))
    options = {"prompt": prompt, "max_tokens": 24, "ignore_eos": True}
    print(f"\n{expected!r}")
    for scheduler in (None, Scheduler(model, 2, 128, 8)):
        with serve(create_app(model, tokenizer, "real", set(), 128, scheduler)) as client:
            whole = complete(client, **options).json()["choices"][0]["text"]
            streamed = "".join(c["text"] for c in read_stream(client, **options))
        assert whole == streamed == expected
