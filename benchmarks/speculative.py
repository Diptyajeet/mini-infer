"""Compare normal and speculative decoding: speed, acceptance rate and output.

    python -m benchmarks.speculative --label speculative-t4 --hardware "Google Colab T4"
"""

import argparse
import json
import platform
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from tokenizers import Tokenizer

from benchmarks.load_test import PROMPTS
from engine.generate import generate_tokens
from engine.model import find_model_dir, load_model, pick_device
from engine.quantize import quantize_model
from engine.sampling import SamplingParams
from engine.speculative import SpeculativeStats, generate_speculative


def run(target, draft, num_draft: int, prompt: list[int], new_tokens: int, sampling) -> dict:
    """Time one generation. num_draft 0 is normal decoding.

    Every token is copied to the CPU before it is yielded, so the clock is only
    read once the GPU has finished.
    """
    stats = SpeculativeStats()
    if num_draft:
        tokens = generate_speculative(
            target, draft, prompt, new_tokens, (), sampling, num_draft, stats
        )
    else:
        tokens = generate_tokens(target, prompt, new_tokens, (), sampling)
    start = time.perf_counter()
    output = [next(tokens)]
    first = time.perf_counter()
    output += tokens
    return {
        "first_token_seconds": first - start,
        "decode_seconds": time.perf_counter() - first,
        "tokens": output,
        "rounds": stats.rounds,
        "drafted": stats.drafted,
        "accepted": stats.accepted,
    }


def summarize(runs: list[list[dict]], normal: list[list[dict]], greedy: bool) -> dict:
    """runs[repeat][prompt]. Speed counts all prompts of a repeat together."""
    speeds = [
        sum(len(r["tokens"]) - 1 for r in repeat) / sum(r["decode_seconds"] for r in repeat)
        for repeat in runs
    ]
    flat = [r for repeat in runs for r in repeat]
    drafted = sum(r["drafted"] for r in flat)
    summary = {
        "decode_tokens_per_second": {
            "median": statistics.median(speeds),
            "min": min(speeds),
            "max": max(speeds),
        },
        "acceptance_rate": sum(r["accepted"] for r in flat) / drafted if drafted else None,
    }
    if greedy:
        summary["prompts_equal_to_normal"] = sum(
            a["tokens"] == b["tokens"] for a, b in zip(runs[0], normal[0])
        )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--label", required=True, help="name of the results file")
    parser.add_argument("--hardware", required=True, help="CPU or GPU name, for the record")
    parser.add_argument("--target", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--draft", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--dtype", choices=["float32", "float16"])
    parser.add_argument("--quantize-draft", action="store_true")
    parser.add_argument("--num-draft", type=int, nargs="+", default=[2, 4, 8])
    parser.add_argument("--temperatures", type=float, nargs="+", default=[0.0, 0.8])
    parser.add_argument("--prompts", type=int, default=len(PROMPTS))
    parser.add_argument("--new-tokens", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if min(args.num_draft) < 1 or args.new_tokens < 2:
        parser.error("--num-draft must be at least 1 and --new-tokens at least 2")

    device = pick_device()
    dtype = args.dtype or ("float16" if device.type == "cuda" else "float32")
    target_dir = find_model_dir(args.target)
    target = load_model(target_dir, device, getattr(torch, dtype))
    draft = load_model(args.draft, device, getattr(torch, dtype))
    if args.quantize_draft:
        quantize_model(draft)
    tokenizer = Tokenizer.from_file(str(target_dir / "tokenizer.json"))
    prompts = [tokenizer.encode(p).ids for p in PROMPTS[: args.prompts]]
    settings = [0, *args.num_draft]
    result = {
        "label": args.label,
        "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "hardware": args.hardware,
        "device": torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
        "torch": torch.__version__,
        "torch_threads": torch.get_num_threads(),
        "python": platform.python_version(),
        "os": platform.platform(),
        "settings": {**vars(args), "dtype": dtype, "prompts": PROMPTS[: args.prompts]},
        "results": [],
    }
    print(f"{args.target} + {args.draft} in {dtype} on {result['device']}", flush=True)
    for temperature in args.temperatures:
        for k in settings:  # warm-up
            run(target, draft, k, prompts[0], 16, SamplingParams(temperature, seed=0))
        runs = {k: [] for k in settings}
        for repeat in range(args.repeats):
            sampling = SamplingParams(temperature, seed=repeat)
            # Take turns, so that a slow phase of the machine hits every setting.
            for k in settings:
                runs[k].append(
                    [run(target, draft, k, p, args.new_tokens, sampling) for p in prompts]
                )
        for k in settings:
            summary = summarize(runs[k], runs[0], greedy=temperature == 0)
            result["results"].append(
                {"temperature": temperature, "num_draft": k, **summary, "runs": runs[k]}
            )
            speed = summary["decode_tokens_per_second"]
            line = f"temperature {temperature}  k={k}  {speed['median']:6.2f} tok/s "
            line += f"({speed['min']:.2f} to {speed['max']:.2f})"
            if k:
                line += f"  accepted {summary['acceptance_rate']:.1%}"
                if temperature == 0:
                    line += f"  equal {summary['prompts_equal_to_normal']}/{len(prompts)}"
            print(line, flush=True)
    path = Path(__file__).parent / "results" / f"{args.label}.json"
    path.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"saved {path}")


if __name__ == "__main__":
    main()
