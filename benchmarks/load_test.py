"""Load generator for any OpenAI-style /v1/completions server.

It keeps a fixed number of requests in flight: each simulated client sends its
next request as soon as the previous one finishes. All raw timings are saved.

    python benchmarks/load_test.py --label naive --hardware "Intel Core Ultra 5 125H"
"""

import argparse
import asyncio
import json
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx

PROMPTS = [
    "The capital of France is",
    "Write a short story about a robot who learns to paint.",
    "Explain in simple terms why the sky is blue during the day.",
    "def quicksort(items):\n    ",
    "The three most important ideas in computer science are",
    "Dear team,\n\nI am writing to let you know that",
    "A good recipe for tomato soup starts with",
    "In 1969, the first humans landed on the Moon. After that,",
]


def long_prompt(number: int) -> str:
    """A made-up report of a few hundred tokens, different for every number."""
    lines = [
        f"Day {day}: station {number} measured {(day * 37 + number * 11) % 50} mm of rain "
        f"and a high of {10 + (day * number) % 25} degrees."
        for day in range(1, 13)
    ]
    return "Weather report.\n" + "\n".join(lines) + "\nIn summary, this period was"


# Short and long prompts take turns, as real traffic has both.
MIXED_PROMPTS = [
    prompt
    for number, short in enumerate(PROMPTS, start=1)
    for prompt in (short, long_prompt(number))
]
PROMPT_SETS = {"short": PROMPTS, "mixed": MIXED_PROMPTS}


async def send(client: httpx.AsyncClient, body: dict) -> dict:
    """Stream one completion. Times are seconds since the request was sent."""
    start = time.perf_counter()
    arrivals, text, finish_reason = [], "", None
    async with client.stream("POST", "/v1/completions", json=body) as response:
        if response.status_code != 200:
            detail = (await response.aread()).decode()
            raise RuntimeError(f"server returned {response.status_code}: {detail}")
        async for line in response.aiter_lines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            data = json.loads(line.removeprefix("data: "))
            if "error" in data:
                raise RuntimeError(f"server error: {data['error']}")
            choice = data["choices"][0]
            if choice["text"]:
                arrivals.append(time.perf_counter() - start)
                text += choice["text"]
            finish_reason = choice["finish_reason"] or finish_reason
    # With ignore_eos every request must run to its limit. If it did not, the
    # token count, and so the throughput, would be wrong.
    if finish_reason != "length" or not arrivals:
        raise RuntimeError(f"incomplete response, finish_reason={finish_reason!r}")
    return {
        "prompt": body["prompt"],
        "text": text,
        "tokens": body["max_tokens"],
        "arrivals": arrivals,
        "latency": time.perf_counter() - start,
    }


async def run_level(
    client: httpx.AsyncClient,
    settings: dict,
    concurrency: int,
    num_requests: int,
    prompts: list[str] = PROMPTS,
) -> dict:
    """Send num_requests requests, with at most `concurrency` in flight."""
    todo = iter([prompts[i % len(prompts)] for i in range(num_requests)])
    results = []

    async def simulated_client():
        for prompt in todo:  # all clients take from the same iterator
            results.append(await send(client, {**settings, "prompt": prompt}))

    start = time.perf_counter()
    await asyncio.gather(*(simulated_client() for _ in range(concurrency)))
    return {"seconds": time.perf_counter() - start, "requests": results}


def percentiles(values: list[float]) -> dict:
    if len(values) < 2:
        return {"p50": values[0], "p95": values[0]}
    cuts = statistics.quantiles(values, n=20, method="inclusive")
    return {"p50": cuts[9], "p95": cuts[18]}


def summarize(runs: list[dict]) -> dict:
    """Combine the repeated runs of one concurrency level."""
    requests = [request for run in runs for request in run["requests"]]
    gaps = [
        later - earlier
        for request in requests
        for earlier, later in zip(request["arrivals"], request["arrivals"][1:])
    ]
    throughput = [sum(r["tokens"] for r in run["requests"]) / run["seconds"] for run in runs]
    return {
        "tokens_per_second": {
            "mean": statistics.mean(throughput),
            "min": min(throughput),
            "max": max(throughput),
        },
        "time_to_first_token": percentiles([r["arrivals"][0] for r in requests]),
        "inter_token_latency": percentiles(gaps) if gaps else None,
        "request_latency": percentiles([r["latency"] for r in requests]),
        # Above 1 the server sends several tokens at once, or holds back part of
        # a character. Then the gaps above are between messages, not tokens.
        "tokens_per_message": sum(r["tokens"] for r in requests)
        / sum(len(r["arrivals"]) for r in requests),
    }


async def benchmark(args: argparse.Namespace) -> dict:
    settings = {
        "model": args.model,
        "max_tokens": args.max_tokens,
        "temperature": 0,
        "seed": 0,
        "ignore_eos": True,
        "stream": True,
    }
    # Waiting in the server's queue is part of what we measure, so no timeout.
    async with httpx.AsyncClient(base_url=args.url, timeout=None) as client:
        health = await client.get("/health")
        health.raise_for_status()
        prompts = PROMPT_SETS[args.prompts]
        # Warm-up, discarded: a few tokens at the highest load.
        most = max(args.concurrency)
        await run_level(client, {**settings, "max_tokens": 8}, most, most, prompts)
        runs = {level: [] for level in args.concurrency}
        # Finish one round of all levels before starting the next, so a slow
        # moment on the machine does not hit all runs of the same level.
        for _ in range(args.repeats):
            for level in args.concurrency:
                runs[level].append(
                    await run_level(client, settings, level, args.requests, prompts)
                )
    return {
        "label": args.label,
        "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "hardware": args.hardware,
        "server": health.json() if health.content else None,
        "settings": {
            **settings,
            "prompts": args.prompts,
            "requests_per_run": args.requests,
            "repeats": args.repeats,
        },
        "summary": {level: summarize(level_runs) for level, level_runs in runs.items()},
        "runs": runs,
    }


def print_table(result: dict) -> None:
    print("concurrency  tokens/s (min-max)    TTFT p50/p95 s   ITL p50/p95 ms")
    for level, s in result["summary"].items():
        speed, ttft = s["tokens_per_second"], s["time_to_first_token"]
        itl = s["inter_token_latency"]
        print(
            f"{level:>11}  {speed['mean']:6.2f} ({speed['min']:.2f}-{speed['max']:.2f})"
            f"   {ttft['p50']:6.2f} / {ttft['p95']:<6.2f}"
            f"  {itl['p50'] * 1000:6.1f} / {itl['p95'] * 1000:.1f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--label", required=True, help="name of the results file")
    parser.add_argument("--hardware", required=True, help="CPU or GPU name, for the record")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--prompts", choices=PROMPT_SETS, default="short")
    parser.add_argument("--requests", type=int, default=16, help="per run")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--max-tokens", type=int, default=16)
    args = parser.parse_args()

    result = asyncio.run(benchmark(args))
    path = Path(__file__).parent / "results" / f"{args.label}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print_table(result)
    print(f"saved {path}")


if __name__ == "__main__":
    main()
