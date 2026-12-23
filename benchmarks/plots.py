"""Draw the comparison of the servers from saved results.

    python -m benchmarks.plots --label t4

benchmarks.run_all does this at the end of every run.
"""

import argparse
import json
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter

RESULTS = Path(__file__).parent / "results"
# Name and colour of every server. The colours stay apart for colour-blind readers.
SERVERS = {
    "naive": ("Naive", "#257de0"),
    "batched": ("mini-infer", "#f47230"),
    "vllm": ("vLLM", "#00b894"),
}
# Title, how to read the value from a summary, and whether the axis is logarithmic.
PANELS = (
    ("Tokens per second\n(higher is better)", lambda s: s["tokens_per_second"]["mean"], False),
    (
        "Median time to first token, seconds\n(lower is better, log scale)",
        lambda s: s["time_to_first_token"]["p50"],
        True,
    ),
    (
        "Median time between tokens, ms\n(lower is better)",
        lambda s: s["inter_token_latency"]["p50"] * 1000,
        False,
    ),
)
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def draw(results: dict[str, dict]) -> Figure:
    """One panel per measurement and one line per server."""
    figure = Figure(figsize=(12, 4.4), layout="constrained", facecolor="white")
    load = next(iter(results.values()))["load"]
    levels = load["concurrency"]
    for axes, (title, value, logarithmic) in zip(figure.subplots(1, len(PANELS)), PANELS):
        for name, result in results.items():
            label, colour = SERVERS[name]
            # JSON turns the keys of a saved result into text.
            summary = {int(level): s for level, s in result["summary"].items()}
            values = [value(summary[level]) for level in levels]
            # Equal steps, as a true scale would crowd the low levels together.
            axes.plot(
                range(len(levels)), values, label=label, color=colour,
                linewidth=2, marker="o", markersize=7, markeredgecolor="white",
            )  # fmt: skip
            axes.annotate(
                f"{values[-1]:.3g}", (len(levels) - 1, values[-1]), xytext=(8, 0),
                textcoords="offset points", va="center", color=INK, fontsize=9,
            )  # fmt: skip
        if logarithmic:
            axes.set_yscale("log")
            axes.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))
        else:
            axes.set_ylim(bottom=0)
        axes.set_title(title, loc="left", fontsize=10, color=INK)
        axes.set_xlabel("Clients at the same time", color=MUTED)
        axes.set_xticks(range(len(levels)), levels)
        axes.margins(x=0.12)
        axes.grid(axis="y", color=GRID, linewidth=0.8)
        axes.set_axisbelow(True)
        axes.tick_params(colors=MUTED, length=0, which="both")
        axes.spines[:].set_visible(False)
    handles, labels = figure.axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside upper left", ncols=3, frameon=False)
    first = next(iter(results.values()))
    figure.supxlabel(
        f"{load['model'].split('/')[-1]}, {first['hardware']}, "
        f"{load['max_tokens']} new tokens per request, {load['repeats']} runs per point",
        fontsize=9, color=MUTED, x=0.01, ha="left",
    )  # fmt: skip
    return figure


def save_plot(results: dict[str, dict], path: Path) -> None:
    draw(results).savefig(path, dpi=150)
    print(f"plot saved as {path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--label", required=True, help="start of the result files' names")
    label = parser.parse_args().label
    paths = {name: RESULTS / f"{label}-{name}.json" for name in SERVERS}
    results = {
        name: json.loads(path.read_text(encoding="utf-8"))
        for name, path in paths.items()
        if path.exists()
    }
    if not results:
        parser.error(f"no results called {label}-*.json in {RESULTS}")
    save_plot(results, RESULTS / f"{label}-servers.png")


if __name__ == "__main__":
    main()
