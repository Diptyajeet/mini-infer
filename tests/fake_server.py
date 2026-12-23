"""A stand-in completions server with known timing, started as its own process."""

import argparse
import asyncio
import json
import os

import uvicorn
from fastapi import FastAPI
from fastapi.responses import Response, StreamingResponse

parser = argparse.ArgumentParser()
parser.add_argument("--port", type=int, required=True)
parser.add_argument("--delay", type=float, default=0.01, help="seconds per message")
parser.add_argument("--per-message", type=int, default=1, help="tokens per message")
parser.add_argument("--crash-after", type=int, default=10**9, help="requests")
parser.add_argument("--version")
parser.add_argument("--letter", default="x")
args = parser.parse_args()
app = FastAPI()
count = 0


@app.get("/health")
def health():
    return Response()  # empty, like vLLM's


if args.version:

    @app.get("/version")
    def version():
        return {"version": args.version}


@app.post("/v1/completions")
async def completions(body: dict):
    global count
    count += 1
    if count > args.crash_after:
        print("fake crash", flush=True)
        os._exit(3)

    async def lines():
        messages = body["max_tokens"] // args.per_message
        for i in range(messages):
            await asyncio.sleep(args.delay)
            reason = "length" if i == messages - 1 else None
            choice = {"text": args.letter * args.per_message, "finish_reason": reason}
            yield f"data: {json.dumps({'choices': [choice]})}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(lines(), media_type="text/event-stream")


uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")
