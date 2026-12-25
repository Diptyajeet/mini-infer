"""The plot that compares two machines."""

import json

import pytest

from benchmarks import plots


def result(hardware, speeds, requests=64):
    """The parts of a saved result that the plot reads."""
    load = {"model": "org/m", "concurrency": [1, 4], "requests": requests}
    return {
        "hardware": hardware,
        "load": load | {"max_tokens": 6, "repeats": 2},
        "summary": {
            level: {"tokens_per_second": {"mean": speed}}
            for level, speed in zip(("1", "4"), speeds)
        },
    }


def test_comparison_shows_both_machines_per_server():
    old = {"naive": result("Old", [1, 2]), "vllm": result("Old", [3, 4])}
    new = {"naive": result("New", [5, 6]), "vllm": result("New", [7, 8])}
    figure = plots.draw_comparison(old, new)
    lines = [[list(line.get_ydata()) for line in axes.lines] for axes in figure.axes]
    assert lines == [[[1, 2], [5, 6]], [[3, 4], [7, 8]]]
    assert [text.get_text() for text in figure.legends[0].get_texts()] == ["Old", "New"]


def test_comparison_shows_only_servers_measured_on_both():
    old = {"naive": result("Old", [1, 2]), "vllm": result("Old", [3, 4])}
    figure = plots.draw_comparison(old, {"vllm": result("New", [7, 8])})
    assert len(figure.axes) == 1
    assert figure.axes[0].get_title("left").startswith("vLLM")
    with pytest.raises(ValueError, match="no server in common"):
        plots.draw_comparison({"naive": old["naive"]}, {"vllm": old["vllm"]})


def test_different_loads_are_not_compared():
    old, new = {"naive": result("Old", [1, 2])}, {"naive": result("New", [3, 4], requests=8)}
    with pytest.raises(ValueError, match="different loads"):
        plots.draw_comparison(old, new)


def test_command_saves_the_comparison_under_its_own_name(tmp_path, monkeypatch):
    monkeypatch.setattr(plots, "RESULTS", tmp_path)
    for label in ("a", "b"):
        saved = json.dumps(result(label, [1, 2]))
        (tmp_path / f"{label}-naive.json").write_text(saved, encoding="utf-8")
    plots.main(["--label", "a", "--compare", "b"])
    assert (tmp_path / "compare-a-b.png").read_bytes().startswith(b"\x89PNG")
    assert not (tmp_path / "a-servers.png").exists()
    with pytest.raises(SystemExit, match="no results called c-"):
        plots.main(["--label", "a", "--compare", "c"])
