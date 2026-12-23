"""Compare weight formats: memory, speed and perplexity.

    python benchmarks/quantization.py --label quantization-cpu --hardware "your CPU"
"""

import argparse
import gc
import json
import math
import platform
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

from engine.generate import decode, generate_greedy, prefill
from engine.kv_cache import KVCache
from engine.model import Model, find_model_dir, load_model, pick_device
from engine.quantize import quantize_model, weight_bytes

WINDOW = 512  # tokens the model reads at a time when measuring perplexity
PROMPT_LEN = 64  # tokens in the cache before decoding is timed
SAMPLE_PROMPT = "The capital of France is"


def load_wikitext(tokenizer: Tokenizer, max_windows: int | None) -> torch.Tensor:
    """The WikiText-2 test set as (windows, WINDOW) token IDs."""
    import pyarrow.parquet as parquet

    path = hf_hub_download(
        "Salesforce/wikitext",
        "wikitext-2-raw-v1/test-00000-of-00001.parquet",
        repo_type="dataset",
    )
    lines = parquet.read_table(path)["text"].to_pylist()
    ids = torch.tensor(tokenizer.encode("\n\n".join(lines)).ids)
    windows = ids[: len(ids) // WINDOW * WINDOW].view(-1, WINDOW)
    return windows[:max_windows]


@torch.inference_mode()
def window_losses(model: Model, windows: torch.Tensor) -> list[float]:
    """Mean negative log-likelihood of each window's tokens, except its first.

    Windows are independent: the model sees nothing from the previous one.
    """
    device = model.embed_tokens.weight.device
    losses = []
    for window in windows.to(device):
        logits = model(window[None])[0, :-1]
        loss = F.cross_entropy(logits.float(), window[1:]).item()
        if not math.isfinite(loss):
            raise RuntimeError(f"loss is {loss}: the model's math has overflowed")
        losses.append(loss)
    return losses


def wait_for(device: torch.device) -> None:
    """GPU work is asynchronous, so wait for it before reading the clock."""
    if device.type == "cuda":
        torch.cuda.synchronize()


def measure_speed(
    model: Model, windows: torch.Tensor, batch: int, new_tokens: int, repeats: int
) -> dict:
    """Time prefill and decoding, with fixed input tokens for every format."""
    weight = model.embed_tokens.weight
    device = weight.device
    tokens = windows[0].to(device).expand(batch, -1)
    cache = KVCache(model.config, batch, PROMPT_LEN + new_tokens, device, weight.dtype)
    prefill_seconds, decode_seconds = [], []
    for _ in range(repeats + 1):
        cache.lengths.zero_()
        wait_for(device)
        start = time.perf_counter()
        prefill(model, tokens[:, :PROMPT_LEN], cache)
        wait_for(device)
        middle = time.perf_counter()
        for i in range(PROMPT_LEN, PROMPT_LEN + new_tokens):
            decode(model, tokens[:, i], cache)
        wait_for(device)
        prefill_seconds.append(middle - start)
        decode_seconds.append(time.perf_counter() - middle)
    speeds = [batch * new_tokens / s for s in decode_seconds[1:]]  # [0] is a warm-up
    return {
        "prefill_seconds": statistics.median(prefill_seconds[1:]),
        "decode_tokens_per_second": {
            "median": statistics.median(speeds),
            "min": min(speeds),
            "max": max(speeds),
        },
    }


def measure(name: str, model_dir: Path, tokenizer: Tokenizer, windows, args) -> dict:
    device = pick_device()
    # Int8 weights are converted back to the device's usual dtype for the math.
    int8_dtype = torch.float16 if device.type == "cuda" else torch.float32
    dtype = int8_dtype if name == "int8" else getattr(torch, name)
    model = load_model(model_dir, device, dtype)
    if name == "int8":
        quantize_model(model)
    gc.collect()
    result = {"compute_dtype": str(dtype).removeprefix("torch."), "speed": {}}
    result["weight_bytes"] = weight_bytes(model)
    if device.type == "cuda":
        torch.cuda.empty_cache()
        result["cuda_bytes_after_loading"] = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
    for batch in args.batch_sizes:
        result["speed"][batch] = measure_speed(
            model, windows, batch, args.new_tokens, args.repeats
        )
    if device.type == "cuda":
        result["cuda_peak_bytes_generating"] = torch.cuda.max_memory_allocated()
    result["window_losses"] = window_losses(model, windows)
    result["perplexity"] = math.exp(statistics.mean(result["window_losses"]))
    sample = generate_greedy(model, tokenizer.encode(SAMPLE_PROMPT).ids, 24)
    result["sample"] = tokenizer.decode(sample)
    return result


def print_row(name: str, result: dict) -> None:
    speeds = "  ".join(
        f"batch {batch}: {s['decode_tokens_per_second']['median']:7.2f} tok/s, "
        f"prefill {s['prefill_seconds'] * 1000:6.1f} ms"
        for batch, s in result["speed"].items()
    )
    print(
        f"{name:8} {result['weight_bytes'] / 1e6:7.1f} MB  "
        f"perplexity {result['perplexity']:.4f}  {speeds}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--label", required=True, help="name of the results file")
    parser.add_argument("--hardware", required=True, help="CPU or GPU name, for the record")
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument(
        "--formats", nargs="+", default=["float32", "float16", "int8"],
        choices=["float32", "float16", "int8"],
    )  # fmt: skip
    parser.add_argument("--windows", type=int, help=f"use only this many {WINDOW}-token windows")
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 8])
    parser.add_argument("--new-tokens", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if PROMPT_LEN + args.new_tokens > WINDOW:
        parser.error(f"--new-tokens must be at most {WINDOW - PROMPT_LEN}")

    model_dir = find_model_dir(args.model)
    tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    windows = load_wikitext(tokenizer, args.windows)
    device = pick_device()
    result = {
        "label": args.label,
        "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "hardware": args.hardware,
        "device": torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
        "torch": torch.__version__,
        "torch_threads": torch.get_num_threads(),
        "python": platform.python_version(),
        "os": platform.platform(),
        "settings": {
            "model": args.model,
            "dataset": "WikiText-2 raw, test set",
            "windows": len(windows),
            "window_tokens": WINDOW,
            "prompt_tokens": PROMPT_LEN,
            "new_tokens": args.new_tokens,
            "repeats": args.repeats,
        },
        "formats": {},
    }
    print(f"{args.model} on {result['device']}, {len(windows)} windows of {WINDOW} tokens")
    for name in args.formats:
        result["formats"][name] = measure(name, model_dir, tokenizer, windows, args)
        print_row(name, result["formats"][name])
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    path = Path(__file__).parent / "results" / f"{args.label}.json"
    path.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"saved {path}")


if __name__ == "__main__":
    main()
