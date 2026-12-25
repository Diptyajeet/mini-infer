"""Compare the naive server, our batched server and vLLM with one command.

    python -m benchmarks.run_all --label t4 --hardware "Google Colab T4" --vllm vllm

Each server is started, warmed up, measured and stopped before the next one.
Results are saved after every server, and a finished server is not measured again,
so an interrupted run can be continued with the same command. At the end it prints a
table and draws a plot.
"""

import argparse
import asyncio
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import httpx

from benchmarks.load_test import PROMPT_SETS, benchmark
from benchmarks.plots import save_plot

SERVERS = ("naive", "batched", "vllm")
RESULTS = Path(__file__).parent / "results"


def server_command(name: str, args: argparse.Namespace) -> list[str]:
    if name == "vllm":
        return [
            args.vllm, "serve", args.model,
            "--port", str(args.port),
            "--dtype", args.dtype,
            "--max-model-len", str(args.max_len),
            "--max-num-seqs", str(args.max_slots),
            "--gpu-memory-utilization", str(args.vllm_memory),
            # The prompts repeat, and our server cannot reuse earlier work.
            "--no-enable-prefix-caching",
            # By default vLLM applies the model's generation_config.json. Qwen's has
            # a repetition penalty, which changes even greedy output.
            "--generation-config", "vllm",
        ]  # fmt: skip
    return [
        sys.executable, "-m", "server.app",
        "--mode", name,
        "--model", args.model,
        "--port", str(args.port),
        "--dtype", args.dtype,
        "--max-len", str(args.max_len),
        "--max-slots", str(args.max_slots),
    ]  # fmt: skip


def amd_memory_used(cards: Path = Path("/sys/class/drm")) -> int | None:
    """The same as gpu_memory_used, from the files of AMD's driver on native Linux."""
    totals = list(cards.glob("card*/device/mem_info_vram_total"))
    if not totals:
        return None  # no AMD GPU, or WSL2 or Windows, which do not have these files
    # Integrated graphics are a card too, but with less memory.
    largest = max(totals, key=lambda file: int(file.read_text()))
    used = largest.with_name("mem_info_vram_used")
    return int(used.read_text()) // 2**20  # bytes to MiB


def gpu_memory_used() -> int | None:
    """Memory in use on the GPU in MiB, by all programs; None if it cannot be read."""
    if not shutil.which("nvidia-smi"):
        return amd_memory_used()
    query = ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
    output = subprocess.run(query, capture_output=True, text=True, check=True).stdout
    return int(output.split()[0])


@contextmanager
def watch_gpu_memory(interval: float = 2.0) -> Iterator[dict]:
    """Sample the GPU's memory in the background and keep the highest value."""
    memory = {"peak_mib": gpu_memory_used()}
    done = threading.Event()

    def watch():
        while not done.wait(interval):
            memory["peak_mib"] = max(memory["peak_mib"], gpu_memory_used())

    thread = threading.Thread(target=watch, daemon=True)
    if memory["peak_mib"] is not None:
        thread.start()
    try:
        yield memory
    finally:
        done.set()
        if thread.is_alive():
            thread.join()


def is_ready(url: str) -> bool:
    # Connecting to this machine is instant, but Windows retries a closed port.
    timeout = httpx.Timeout(5, connect=0.5)
    try:
        return httpx.get(f"{url}/health", timeout=timeout).status_code == 200
    except httpx.TransportError:
        return False


@contextmanager
def running_server(
    command: list[str], url: str, log_path: Path, timeout: float
) -> Iterator[None]:
    """Start a server, wait until it answers, and always stop it afterwards."""
    if is_ready(url):
        # Otherwise we would silently measure whatever is already running there.
        raise RuntimeError(f"another server is already running at {url}")
    with open(log_path, "wb") as log:
        # A process group of its own lets us stop the server's children too.
        process = subprocess.Popen(
            command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
        )
    try:
        deadline = time.monotonic() + timeout
        while not is_ready(url):
            if process.poll() is not None:
                raise RuntimeError(f"the server stopped with code {process.returncode}")
            if time.monotonic() > deadline:
                raise RuntimeError(f"the server was not ready after {timeout:.0f} s")
            time.sleep(0.5)
        yield
    finally:
        stop(process)


def stop(process: subprocess.Popen) -> None:
    """Ask the server to stop, and force it if it does not."""
    if os.name == "nt":
        process.terminate()
        process.wait()
        return
    for sign in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(process.pid, sign)
        except ProcessLookupError:
            break  # the whole group is gone
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            pass


def measure(name: str, args: argparse.Namespace, path: Path) -> dict:
    """Measure one server, or return its saved result if nothing has changed."""
    command = server_command(name, args)
    load = {
        key: getattr(args, key)
        for key in ("model", "concurrency", "prompts", "requests", "repeats", "max_tokens")
    }
    if path.exists() and not args.force:
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved["command"][1:] == command[1:] and saved["load"] == load:
            print(f"{name}: using the saved result {path}", flush=True)
            return saved
    url = f"http://127.0.0.1:{args.port}"
    log_path = path.with_suffix(".log")
    print(f"{name}: starting, log in {log_path}", flush=True)
    start = time.monotonic()
    before = gpu_memory_used()
    options = argparse.Namespace(
        **load, label=f"{args.label}-{name}", hardware=args.hardware, url=url
    )
    with watch_gpu_memory() as memory:
        with running_server(command, url, log_path, args.start_timeout):
            version = httpx.get(f"{url}/version")  # only vLLM has this
            result = asyncio.run(benchmark(options))
    result["command"], result["load"] = command, load
    result["gpu_memory_mib"] = {"before": before, "peak": memory["peak_mib"]}
    if version.status_code == 200:
        result["server"] = version.json()
    # Rename at the end, so an interrupted run never leaves half a file.
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=1), encoding="utf-8")
    temporary.replace(path)
    print(f"{name}: done in {time.monotonic() - start:.0f} s", flush=True)
    return result


def texts(result: dict) -> dict[str, str]:
    """The text of every prompt, from the first run at the lowest concurrency."""
    level = min(result["runs"], key=int)
    return {r["prompt"]: r["text"] for r in result["runs"][level][0]["requests"]}


def comparison_table(results: dict[str, dict]) -> str:
    lines = [
        "| Clients | Server | Tokens/s (min to max) | TTFT p50 / p95 | ITL p50 / p95 |",
        "|---|---|---|---|---|",
    ]
    levels = next(iter(results.values()))["load"]["concurrency"] if results else []
    for level in levels:
        for name, result in results.items():
            # JSON turns the keys of a saved result into text.
            s = result["summary"].get(level) or result["summary"][str(level)]
            speed, ttft = s["tokens_per_second"], s["time_to_first_token"]
            itl = s["inter_token_latency"]
            lines.append(
                f"| {level} | {name} "
                f"| {speed['mean']:.1f} ({speed['min']:.1f} to {speed['max']:.1f}) "
                f"| {ttft['p50']:.2f} / {ttft['p95']:.2f} s "
                f"| {itl['p50'] * 1000:.0f} / {itl['p95'] * 1000:.0f} ms |"
            )
    for name, result in results.items():
        # All servers run the same model greedily, so most texts should be equal.
        # Rounding in fp16 can change a few of them.
        first, own = texts(next(iter(results.values()))), texts(result)
        same = sum(own[prompt] == text for prompt, text in first.items())
        memory = result["gpu_memory_mib"]
        used = "not measured"
        if memory["peak"] is not None:
            used = f"{memory['peak']} MiB ({memory['before']} before)"
        most = max(s["tokens_per_message"] for s in result["summary"].values())
        lines.append(
            f"\n{name}: peak GPU memory {used}, "
            f"up to {most:.2f} tokens per message, "
            f"same text as {next(iter(results))} for {same} of {len(first)} prompts"
        )
    return "\n".join(lines)


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--label", required=True, help="start of the result files' names")
    parser.add_argument("--hardware", required=True, help="CPU or GPU name, for the record")
    parser.add_argument("--servers", nargs="+", choices=SERVERS, default=list(SERVERS))
    parser.add_argument("--vllm", default="vllm", help="path of the vllm program")
    parser.add_argument("--vllm-memory", type=float, default=0.9, help="share of the GPU")
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--dtype", choices=["float32", "float16"], default="float16")
    parser.add_argument("--max-len", type=int, default=1024)
    parser.add_argument("--max-slots", type=int, default=32)
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 4, 8, 16, 32])
    parser.add_argument("--prompts", choices=PROMPT_SETS, default="mixed")
    parser.add_argument("--requests", type=int, default=64, help="per run")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--port", type=int, default=8100)
    parser.add_argument("--start-timeout", type=float, default=900, help="seconds")
    parser.add_argument("--force", action="store_true", help="ignore saved results")
    args = parser.parse_args(arguments)

    RESULTS.mkdir(exist_ok=True)
    results, failed = {}, []
    for name in args.servers:
        path = RESULTS / f"{args.label}-{name}.json"
        try:
            results[name] = measure(name, args, path)
        except (RuntimeError, OSError, httpx.HTTPError) as error:
            # One broken server must not cost us the results of the others.
            failed.append(name)
            print(f"{name}: FAILED, {type(error).__name__}: {error}", flush=True)
            log_path = path.with_suffix(".log")
            if log_path.exists():
                log = log_path.read_text(encoding="utf-8", errors="replace")
                print("\n".join(log.splitlines()[-20:]), flush=True)
    print(comparison_table(results))
    if results:
        save_plot(results, RESULTS / f"{args.label}-servers.png")
    if failed:
        print(f"\nnot measured: {', '.join(failed)}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
