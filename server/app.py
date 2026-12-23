"""An OpenAI-style completions API with two modes.

    batched  the scheduler runs many requests together (the default)
    naive    one request at a time, kept as the baseline for benchmarks

Run it with:  python -m server.app
"""

import argparse
import asyncio
import json
import logging
import platform
import time
import uuid
from collections.abc import AsyncIterator, Collection
from contextlib import asynccontextmanager
from typing import NamedTuple

import anyio.to_thread
import torch
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field
from tokenizers import Tokenizer

from engine.generate import generate_tokens
from engine.model import Model, find_model_dir, load_model, pick_device
from engine.quantize import Int8Linear, quantize_model
from engine.sampling import SamplingParams
from engine.scheduler import Event, QueueFull, Request as EngineRequest, Scheduler
from engine.speculative import generate_speculative
from server.text_stream import TextStream

logger = logging.getLogger(__name__)

END_TOKENS = ("<|im_end|>", "<|endoftext|>")
GENERATION_FAILED = "generation failed, see the server log"


class CompletionRequest(BaseModel):
    """The supported part of OpenAI's format. Any other field is an error."""

    model_config = ConfigDict(extra="forbid")

    prompt: str = Field(min_length=1)
    model: str | None = None
    max_tokens: int = Field(default=16, ge=1)
    temperature: float = Field(default=1.0, ge=0, le=2)
    top_p: float = Field(default=1.0, gt=0, le=1)
    seed: int | None = Field(default=None, ge=0, lt=2**63)
    stream: bool = False
    # Not in OpenAI's format, but vLLM has it too. Benchmarks need it so that
    # every request generates the same number of tokens.
    ignore_eos: bool = False


class Piece(NamedTuple):
    text: str
    finish_reason: str | None  # None until the last piece
    num_tokens: int  # generated so far


def create_app(
    model: Model,
    tokenizer: Tokenizer,
    model_name: str,
    eos_ids: Collection[int],
    max_len: int = 1024,
    scheduler: Scheduler | None = None,
    draft_model: Model | None = None,
    num_draft: int = 4,
) -> FastAPI:
    """Build the API. Without a scheduler it runs in naive mode.

    A draft model turns on speculative decoding, in naive mode only.
    """
    if scheduler and draft_model:
        raise ValueError("speculative decoding needs naive mode")

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if scheduler:
            scheduler.start()
        yield
        if scheduler:
            await anyio.to_thread.run_sync(scheduler.stop)

    app = FastAPI(title="mini-infer", lifespan=lifespan)
    # Naive mode: only the request holding this lock may use the model.
    # asyncio.Lock is fair, so requests are served in order of arrival.
    engine_lock = asyncio.Lock()

    async def naive_events(request: EngineRequest, http: Request) -> AsyncIterator[Event]:
        async with engine_lock:
            options = (
                request.prompt,
                request.max_new_tokens,
                request.eos_ids,
                request.sampling,
            )
            if draft_model:
                tokens = generate_speculative(model, draft_model, *options, num_draft)
            else:
                tokens = generate_tokens(model, *options)
            count = 0
            # Checking before every token frees the model soon after a client
            # leaves, and skips clients that left while waiting for the lock.
            while not await http.is_disconnected():
                # Compute one token in a worker thread, so the event loop can
                # answer other connections meanwhile. If this task is cancelled,
                # anyio still waits for the thread, so the lock is never
                # released while the model is running.
                try:
                    token = await anyio.to_thread.run_sync(next, tokens, None)
                except Exception:
                    logger.exception("generation failed")
                    yield Event(finish_reason="error")
                    return
                if token is None:
                    reason = "length" if count == request.max_new_tokens else "stop"
                    yield Event(finish_reason=reason)
                    return
                count += 1
                yield Event(token=token)

    def submit(request: EngineRequest) -> asyncio.Queue[Event]:
        """Batched mode: hand a request to the engine thread.

        Returns the queue on which its events will arrive. asyncio queues are
        not thread-safe, so the engine asks the event loop to do the put.
        """
        loop = asyncio.get_running_loop()
        events: asyncio.Queue[Event] = asyncio.Queue()
        request.on_event = lambda e: loop.call_soon_threadsafe(events.put_nowait, e)
        scheduler.submit(request)
        return events

    async def batched_events(
        request: EngineRequest, events: asyncio.Queue[Event], http: Request
    ) -> AsyncIterator[Event]:
        try:
            while not await http.is_disconnected():
                try:
                    # Wake up now and then to notice a client that has left.
                    event = await asyncio.wait_for(events.get(), timeout=0.1)
                except TimeoutError:
                    continue
                yield event
                if event.finish_reason:
                    return
        finally:
            request.cancelled = True  # no effect if it has already finished

    async def to_pieces(events: AsyncIterator[Event]) -> AsyncIterator[Piece]:
        text = TextStream(tokenizer)
        count = 0
        async for event in events:
            if event.finish_reason:
                yield Piece(text.finish(), event.finish_reason, count)
            else:
                count += 1
                if new_text := text.push(event.token):
                    yield Piece(new_text, None, count)

    @app.get("/health")
    async def health() -> dict:
        weight = model.embed_tokens.weight
        return {
            "status": "ok",
            "mode": "batched" if scheduler else "naive",
            "num_draft": num_draft if draft_model else 0,
            "max_slots": scheduler.max_slots if scheduler else 1,
            "max_len": max_len,
            "model": model_name,
            "device": str(weight.device),
            "dtype": str(weight.dtype).removeprefix("torch."),
            "int8_layers": sum(isinstance(m, Int8Linear) for m in model.modules()),
            "torch": torch.__version__,
            "torch_threads": torch.get_num_threads(),
            "python": platform.python_version(),
            "os": platform.platform(),
        }

    @app.post("/v1/completions")
    async def completions(body: CompletionRequest, http: Request):
        if body.model not in (None, model_name):
            raise HTTPException(404, f"model {body.model!r} not found, use {model_name!r}")
        prompt = tokenizer.encode(body.prompt).ids
        if len(prompt) + body.max_tokens > max_len:
            raise HTTPException(
                400,
                f"{len(prompt)} prompt tokens + max_tokens {body.max_tokens} "
                f"exceed the limit of {max_len}",
            )

        request = EngineRequest(
            prompt=prompt,
            max_new_tokens=body.max_tokens,
            sampling=SamplingParams(body.temperature, body.top_p, body.seed),
            eos_ids=() if body.ignore_eos else eos_ids,
        )
        if scheduler:
            # Submit before the response starts, while we can still send a 429.
            try:
                queue = submit(request)
            except QueueFull as error:
                raise HTTPException(429, str(error), headers={"Retry-After": "1"})
            events = batched_events(request, queue, http)
        else:
            events = naive_events(request, http)
        pieces = to_pieces(events)

        header = {
            "id": f"cmpl-{uuid.uuid4().hex}",
            "object": "text_completion",
            "created": int(time.time()),
            "model": model_name,
        }

        def response(text: str, finish_reason: str | None) -> dict:
            choice = {
                "index": 0,
                "text": text,
                "logprobs": None,
                "finish_reason": finish_reason,
            }
            return {**header, "choices": [choice]}

        if body.stream:

            async def lines() -> AsyncIterator[str]:
                async for piece in pieces:
                    if piece.finish_reason == "error":
                        data = {"error": {"message": GENERATION_FAILED}}
                    else:
                        data = response(piece.text, piece.finish_reason)
                    yield f"data: {json.dumps(data)}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(lines(), media_type="text/event-stream")

        text, piece = "", Piece("", None, 0)
        async for piece in pieces:
            text += piece.text
        if piece.finish_reason == "error":
            raise HTTPException(500, GENERATION_FAILED)
        usage = {
            "prompt_tokens": len(prompt),
            "completion_tokens": piece.num_tokens,
            "total_tokens": len(prompt) + piece.num_tokens,
        }
        return {**response(text, piece.finish_reason), "usage": usage}

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the mini-infer server.")
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--dtype", choices=["float32", "float16"])
    parser.add_argument("--quantize", choices=["int8"], help="less memory, but slower")
    parser.add_argument("--mode", choices=["batched", "naive"], default="batched")
    parser.add_argument("--max-len", type=int, default=1024, help="tokens per request")
    parser.add_argument("--max-slots", type=int, default=8, help="requests run together")
    parser.add_argument("--max-queue", type=int, default=64, help="requests waiting")
    parser.add_argument("--draft-model", help="speculative decoding, naive mode only")
    parser.add_argument("--num-draft", type=int, default=4, help="guesses per round")
    args = parser.parse_args()
    if args.draft_model and args.mode != "naive":
        parser.error("--draft-model needs --mode naive")
    if args.num_draft < 1:
        parser.error("--num-draft must be at least 1")
    logging.basicConfig(level=logging.WARNING)
    logging.getLogger("engine").setLevel(logging.INFO)  # shows acceptance rates

    device = pick_device()
    # CPUs are slow at fp16, and float32 is what the exact-match tests use.
    dtype = args.dtype or ("float16" if device.type == "cuda" else "float32")
    model_dir = find_model_dir(args.model)
    model = load_model(model_dir, device, getattr(torch, dtype))
    if args.quantize:
        quantize_model(model)
    draft_model = None
    if args.draft_model:
        draft_model = load_model(args.draft_model, device, getattr(torch, dtype))
        if draft_model.config.vocab_size != model.config.vocab_size:
            parser.error("the draft model has a different vocabulary")
    tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    eos_ids = {tokenizer.token_to_id(token) for token in END_TOKENS}
    scheduler = None
    if args.mode == "batched":
        scheduler = Scheduler(model, args.max_slots, args.max_len, args.max_queue)
        print(f"KV cache: {scheduler.cache.num_bytes / 1e6:.0f} MB")
    app = create_app(
        model,
        tokenizer,
        args.model,
        eos_ids,
        args.max_len,
        scheduler,
        draft_model,
        args.num_draft,
    )
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
