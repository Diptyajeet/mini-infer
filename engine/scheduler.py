"""Continuous batching: requests join and leave the batch at every step."""

import logging
import threading
from collections import deque
from collections.abc import Callable, Collection
from dataclasses import dataclass, field
from typing import NamedTuple

import torch

from engine.generate import decode, prefill
from engine.kv_cache import KVCache
from engine.model import Model
from engine.sampling import GREEDY, SamplingParams, make_generator, sample

logger = logging.getLogger(__name__)


class QueueFull(Exception):
    """The server has as many requests as it is allowed to hold."""


class Event(NamedTuple):
    """Either a new token or, as the last event of a request, why it ended."""

    token: int | None = None
    finish_reason: str | None = None  # "stop", "length", "cancelled" or "error"


@dataclass(eq=False)
class Request:
    prompt: list[int]
    max_new_tokens: int
    sampling: SamplingParams = GREEDY
    eos_ids: Collection[int] = ()
    # Called from the engine thread, so it must be quick and thread-safe.
    on_event: Callable[[Event], None] = lambda event: None
    # Any thread may set this; the engine drops the request at its next step.
    cancelled: bool = False

    # Used only by the scheduler
    num_generated: int = field(default=0, init=False)
    last_token: int = field(default=-1, init=False)
    generator: torch.Generator | None = field(default=None, init=False)


class Scheduler:
    """Owns the model and the cache, and decides what runs at each step.

    active[i] uses cache row i. Active requests always fill the first rows, so
    the model never computes an empty one.
    """

    def __init__(self, model: Model, max_slots: int, max_len: int, max_queue: int):
        weight = model.embed_tokens.weight
        self.model = model
        self.device = weight.device
        self.max_slots = max_slots
        self.max_queue = max_queue
        self.cache = KVCache(model.config, max_slots, max_len, weight.device, weight.dtype)
        self.active: list[Request] = []  # touched only by the engine thread
        # The rest is shared between threads and protected by this lock, which
        # also wakes the engine thread when there is something to do.
        self.changed = threading.Condition()
        self.waiting: deque[Request] = deque()
        self.unfinished = 0  # waiting and active requests
        self.stopping = False
        self.thread: threading.Thread | None = None

    # --- called from any thread ----------------------------------------------

    def submit(self, request: Request) -> None:
        """Add a request to the queue, or raise QueueFull."""
        if not request.prompt or request.max_new_tokens < 1:
            raise ValueError("need at least one prompt token and one new token")
        # The last generated token is never fed back in, hence the -1.
        if len(request.prompt) + request.max_new_tokens - 1 > self.cache.max_len:
            raise ValueError(f"request does not fit in {self.cache.max_len} positions")
        with self.changed:
            if self.stopping:
                raise RuntimeError("the scheduler has stopped")
            if self.unfinished >= self.max_slots + self.max_queue:
                raise QueueFull(f"server is full: {self.unfinished} unfinished requests")
            self.unfinished += 1
            self.waiting.append(request)
            self.changed.notify()

    def start(self) -> None:
        """Run the engine in its own thread."""
        self.thread = threading.Thread(target=self._run, name="engine", daemon=True)
        self.thread.start()

    def stop(self) -> None:
        """Stop after the current step. Unfinished requests end with an error."""
        with self.changed:
            self.stopping = True
            self.changed.notify()
        if self.thread:
            self.thread.join()

    # --- called only from the engine thread ----------------------------------

    def _run(self) -> None:
        while True:
            with self.changed:
                self.changed.wait_for(lambda: self.stopping or self.waiting or self.active)
                if self.stopping:
                    break
            self.step()
        for request in [*self.active, *self.waiting]:
            self._finish(request, "error")

    def step(self) -> None:
        """Drop cancelled requests, admit waiting ones, then decode one token each."""
        self._drop_cancelled()
        while request := self._next_waiting():
            self._admit(request)
        if self.active:
            self._decode()

    def _drop_cancelled(self) -> None:
        # From the last slot to the first: _free_slot fills a hole with the last
        # request, which this loop has then already checked.
        for slot in reversed(range(len(self.active))):
            if self.active[slot].cancelled:
                self._finish(self.active[slot], "cancelled")
                self._free_slot(slot)
        with self.changed:
            cancelled = [r for r in self.waiting if r.cancelled]
            self.waiting = deque(r for r in self.waiting if not r.cancelled)
        for request in cancelled:
            self._finish(request, "cancelled")

    def _next_waiting(self) -> Request | None:
        """The oldest waiting request, if a slot is free."""
        with self.changed:
            if self.waiting and len(self.active) < self.max_slots:
                return self.waiting.popleft()
        return None

    def _admit(self, request: Request) -> None:
        """Prefill a request in the first free slot. The others wait meanwhile."""
        slot = len(self.active)
        try:
            request.generator = make_generator(request.sampling, self.device)
            prompt = torch.tensor([request.prompt], device=self.device)
            logits = prefill(self.model, prompt, self.cache.rows(slot, slot + 1))
            token = sample(logits, request.sampling, request.generator).item()
        except Exception:
            logger.exception("prefill failed")
            self.cache.clear(slot)
            self._finish(request, "error")
            return
        if self._accept(request, token):
            self.cache.clear(slot)
        else:
            self.active.append(request)

    def _decode(self) -> None:
        """One forward pass that produces a token for every active request."""
        try:
            last_tokens = torch.tensor([r.last_token for r in self.active], device=self.device)
            logits = decode(self.model, last_tokens, self.cache.rows(0, len(self.active)))
            # Greedy tokens for all rows in one operation, then replace those of
            # requests that sample with their own settings and generator.
            tokens = logits.argmax(dim=-1).tolist()
            for slot, r in enumerate(self.active):
                if r.sampling != GREEDY:
                    tokens[slot] = sample(logits[slot : slot + 1], r.sampling, r.generator).item()
        except Exception:
            # The failed pass was shared, so no active request can continue.
            logger.exception("decode failed")
            for slot in reversed(range(len(self.active))):
                self._finish(self.active[slot], "error")
                self._free_slot(slot)
            return
        for slot in reversed(range(len(self.active))):
            if self._accept(self.active[slot], tokens[slot]):
                self._free_slot(slot)

    def _accept(self, request: Request, token: int) -> bool:
        """Deliver a new token. Returns True if the request is finished."""
        if token in request.eos_ids:
            self._finish(request, "stop")
            return True
        request.last_token = token
        request.num_generated += 1
        request.on_event(Event(token=token))
        if request.num_generated == request.max_new_tokens:
            self._finish(request, "length")
            return True
        return False

    def _finish(self, request: Request, reason: str) -> None:
        with self.changed:
            self.unfinished -= 1
        request.on_event(Event(finish_reason=reason))

    def _free_slot(self, slot: int) -> None:
        """Remove a request, moving the last active one into its slot."""
        last = len(self.active) - 1
        if slot == last:
            self.cache.clear(slot)
        else:
            self.cache.move(last, slot)
            self.active[slot] = self.active[last]
        self.active.pop()
