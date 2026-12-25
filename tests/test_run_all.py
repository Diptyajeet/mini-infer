"""The benchmark runner, against fake servers in real processes."""

import json
import socket
import sys
import time
from pathlib import Path

import pytest

from benchmarks import run_all
from benchmarks.load_test import MIXED_PROMPTS, PROMPTS
from benchmarks.plots import SERVERS, draw

FAKE = [sys.executable, str(Path(__file__).parent / "fake_server.py")]


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def bench(tmp_path, monkeypatch):
    """Run the benchmark with fake servers. Returns (exit code, commands started)."""
    port = free_port()
    fakes, started = {}, []
    real = run_all.running_server

    def recording(command, *args):
        started.append(command)
        return real(command, *args)

    monkeypatch.setattr(run_all, "RESULTS", tmp_path)
    monkeypatch.setattr(run_all, "running_server", recording)
    monkeypatch.setattr(run_all, "gpu_memory_used", lambda: None)
    monkeypatch.setattr(
        run_all,
        "server_command",
        lambda name, args: [*FAKE, "--port", str(args.port), *fakes[name]],
    )

    def run(servers, *extra):
        fakes.update(servers)
        started.clear()
        options = ["--label", "t", "--hardware", "none", "--port", str(port)]
        options += ["--concurrency", "1", "2", "--requests", "4", "--repeats", "2"]
        options += ["--max-tokens", "6", "--start-timeout", "20", *extra]
        code = run_all.main([*options, "--servers", *servers])
        assert not run_all.is_ready(f"http://127.0.0.1:{port}")  # always stopped
        return code, len(started)

    return run


def saved(tmp_path, name):
    return json.loads((tmp_path / f"t-{name}.json").read_text(encoding="utf-8"))


def test_measures_every_server_with_known_timing(bench, tmp_path, capsys):
    servers = {
        "naive": ["--delay", "0.08"],
        "vllm": ["--delay", "0.08", "--per-message", "2", "--version", "9.9"],
    }
    assert bench(servers) == (0, 2)
    naive, vllm = saved(tmp_path, "naive"), saved(tmp_path, "vllm")
    for result, messages in ((naive, 6), (vllm, 3)):
        for level, runs in result["runs"].items():
            assert len(runs) == 2
            assert all(len(run["requests"]) == 4 for run in runs)
            # 4 requests at 80 ms per message, shared by `level` clients.
            shortest = 4 * messages * 0.08 / int(level)
            for run in runs:
                assert shortest <= run["seconds"] < shortest * 2, (level, shortest)
        assert {r["prompt"] for run in runs for r in run["requests"]} == set(MIXED_PROMPTS[:4])
    assert naive["summary"]["1"]["tokens_per_message"] == 1
    assert vllm["summary"]["1"]["tokens_per_message"] == 2
    assert vllm["server"] == {"version": "9.9"}
    table = capsys.readouterr().out
    assert table.count("| naive |") == table.count("| vllm |") == 2
    assert table.count("same text as naive for 4 of 4 prompts") == 2
    assert table.count("peak GPU memory not measured,") == 2


def test_measured_memory_is_in_the_summary(bench, monkeypatch, capsys):
    monkeypatch.setattr(run_all, "gpu_memory_used", lambda: 700)
    assert bench({"naive": ["--delay", "0.001"]}) == (0, 1)
    assert "peak GPU memory 700 MiB (700 before)," in capsys.readouterr().out


def test_plot_shows_the_measured_values(bench, tmp_path):
    servers = {"naive": ["--delay", "0.001"], "vllm": ["--delay", "0.002"]}
    assert bench(servers) == (0, 2)
    assert (tmp_path / "t-servers.png").read_bytes().startswith(b"\x89PNG")

    results = {name: saved(tmp_path, name) for name in servers}
    speed, first_token, gap = draw(results).axes
    for i, name in enumerate(servers):
        summary = [results[name]["summary"][level] for level in ("1", "2")]
        for axes, expected in (
            (speed, [s["tokens_per_second"]["mean"] for s in summary]),
            (first_token, [s["time_to_first_token"]["p50"] for s in summary]),
            (gap, [s["inter_token_latency"]["p50"] * 1000 for s in summary]),
        ):
            assert axes.lines[i].get_label() == SERVERS[name][0]
            assert list(axes.lines[i].get_ydata()) == expected


def test_different_text_is_reported(bench, capsys):
    servers = {"naive": ["--delay", "0.001"], "vllm": ["--delay", "0.001", "--letter", "y"]}
    assert bench(servers) == (0, 2)
    assert "same text as naive for 0 of 4 prompts" in capsys.readouterr().out


def test_finished_servers_are_not_measured_again(bench, tmp_path):
    fast = {"naive": ["--delay", "0.001"]}
    assert bench(fast) == (0, 1)
    before = (tmp_path / "t-naive.json").read_bytes()
    assert bench(fast) == (0, 0)
    assert (tmp_path / "t-naive.json").read_bytes() == before
    assert bench(fast, "--force") == (0, 1)
    assert bench(fast, "--prompts", "short") == (0, 1)  # other load
    assert bench({"naive": ["--delay", "0.002"]}, "--prompts", "short") == (0, 1)


@pytest.mark.parametrize(
    "broken, message",
    [
        (["--no-such-option"], "stopped with code 2"),
        (["--delay", "0.001", "--crash-after", "9"], "fake crash"),
    ],
)
def test_a_broken_server_does_not_cost_the_other_results(
    bench, tmp_path, capsys, broken, message
):
    servers = {"naive": broken, "batched": ["--delay", "0.001"]}
    assert bench(servers) == (1, 2)
    output = capsys.readouterr().out
    assert "naive: FAILED" in output and message in output
    assert "not measured: naive" in output
    assert not (tmp_path / "t-naive.json").exists()
    assert saved(tmp_path, "batched")["summary"]


def test_refuses_to_measure_a_server_it_did_not_start(tmp_path):
    port = free_port()
    command, url = [*FAKE, "--port", str(port)], f"http://127.0.0.1:{port}"
    with run_all.running_server(command, url, tmp_path / "first.log", 20):
        with pytest.raises(RuntimeError, match="already running"):
            with run_all.running_server(command, url, tmp_path / "second.log", 20):
                pass
        assert run_all.is_ready(url)  # the first one is left alone
    assert not run_all.is_ready(url)


def test_missing_program_is_reported(bench, monkeypatch, capsys):
    monkeypatch.setattr(run_all, "server_command", lambda *_: ["no-such-program"])
    assert bench({"vllm": []})[0] == 1
    assert "vllm: FAILED, FileNotFoundError" in capsys.readouterr().out


def test_server_that_never_gets_ready_times_out(tmp_path):
    command = [sys.executable, "-c", "import time; time.sleep(60)"]
    start = time.monotonic()
    with pytest.raises(RuntimeError, match="not ready"):
        with run_all.running_server(
            command, f"http://127.0.0.1:{free_port()}", tmp_path / "log", 1
        ):
            pass
    assert time.monotonic() - start < 20


def test_peak_memory_is_the_highest_sample(monkeypatch):
    samples = iter([100, 500, 300])
    monkeypatch.setattr(run_all, "gpu_memory_used", lambda: next(samples, 200))
    with run_all.watch_gpu_memory(interval=0.01) as memory:
        time.sleep(0.3)
    assert memory["peak_mib"] == 500


def add_card(folder, name, total_mib, used_mib):
    """Imitate the files that AMD's Linux driver has for one GPU, in bytes."""
    device = folder / name / "device"
    device.mkdir(parents=True)
    (device / "mem_info_vram_total").write_text(f"{total_mib * 2**20}\n")
    (device / "mem_info_vram_used").write_text(f"{used_mib * 2**20}\n")


def test_amd_memory_of_one_card(tmp_path):
    add_card(tmp_path, "card1", total_mib=16304, used_mib=1234)
    assert run_all.amd_memory_used(tmp_path) == 1234


@pytest.mark.parametrize("integrated, real", [("card0", "card1"), ("card1", "card0")])
def test_amd_memory_ignores_integrated_graphics(tmp_path, integrated, real):
    add_card(tmp_path, integrated, total_mib=512, used_mib=400)
    add_card(tmp_path, real, total_mib=16304, used_mib=50)
    assert run_all.amd_memory_used(tmp_path) == 50


def test_amd_memory_without_the_files_is_none(tmp_path):
    (tmp_path / "card0" / "device").mkdir(parents=True)  # as in WSL2
    assert run_all.amd_memory_used(tmp_path) is None


def test_amd_files_are_used_only_without_nvidia_smi(monkeypatch):
    monkeypatch.setattr(run_all, "amd_memory_used", lambda: 42)
    monkeypatch.setattr(run_all.shutil, "which", lambda _: None)
    assert run_all.gpu_memory_used() == 42

    class Answer:
        stdout = "3300\n"

    monkeypatch.setattr(run_all.shutil, "which", lambda _: "/usr/bin/nvidia-smi")
    monkeypatch.setattr(run_all.subprocess, "run", lambda *_, **__: Answer)
    assert run_all.gpu_memory_used() == 3300


def test_all_servers_get_the_same_limits():
    parser_args = dict(vllm="vllm", model="m", port=1, dtype="float16", max_len=77)
    args = run_all.argparse.Namespace(**parser_args, max_slots=5, vllm_memory=0.9)
    for name in run_all.SERVERS:
        command = run_all.server_command(name, args)
        assert "m" in command and "77" in command and "float16" in command
        assert "5" in command
    assert command[command.index("--generation-config") + 1] == "vllm"


def test_mixed_prompts_are_all_different_and_half_long():
    assert len(set(MIXED_PROMPTS)) == 16
    assert MIXED_PROMPTS[::2] == PROMPTS
    assert min(map(len, MIXED_PROMPTS[1::2])) > 800
