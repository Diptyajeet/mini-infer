"""Draw the comparison of the servers from saved results.

    python -m benchmarks.plots --label t4
    python -m benchmarks.plots --label t4 --compare rx9070xt

benchmarks.run_all does the first at the end of every run. The second compares two
machines.
"""

import argparse
import json
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.lines import Line2D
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


def style(axes, levels: list[int], title: str) -> None:
    """What all panels have in common."""
    axes.set_title(title, loc="left", fontsize=10, color=INK)
    axes.set_xlabel("Clients at the same time", color=MUTED)
    axes.set_xticks(range(len(levels)), levels)
    axes.margins(x=0.12)
    axes.grid(axis="y", color=GRID, linewidth=0.8)
    axes.set_axisbelow(True)
    axes.tick_params(colors=MUTED, length=0, which="both")
    axes.spines[:].set_visible(False)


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
        style(axes, levels, title)
    handles, labels = figure.axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside upper left", ncols=3, frameon=False)
    first = next(iter(results.values()))
    figure.supxlabel(
        f"{load['model'].split('/')[-1]}, {first['hardware']}, "
        f"{load['max_tokens']} new tokens per request, {load['repeats']} runs per point",
        fontsize=9, color=MUTED, x=0.01, ha="left",
    )  # fmt: skip
    return figure


def draw_comparison(old: dict[str, dict], new: dict[str, dict]) -> Figure:
    """Tokens per second on two machines, with one panel per server."""
    names = [name for name in old if name in new]
    if not names:
        raise ValueError("the two machines have no server in common")
    if any(old[name]["load"] != new[name]["load"] for name in names):
        raise ValueError("the two machines were measured with different loads")
    load = old[names[0]]["load"]
    levels = load["concurrency"]
    figure = Figure(figsize=(12, 4.4), layout="constrained", facecolor="white")
    panels = figure.subplots(1, len(names), squeeze=False)[0]
    for axes, name in zip(panels, names):
        server, colour = SERVERS[name]
        # The colour is the server, as in the other plot. The line style is the machine.
        for result, line in ((old[name], "--"), (new[name], "-")):
            speeds = [result["summary"][str(n)]["tokens_per_second"]["mean"] for n in levels]
            axes.plot(
                range(len(levels)), speeds, line, color=colour,
                linewidth=2, marker="o", markersize=7, markeredgecolor="white",
            )  # fmt: skip
            axes.annotate(
                f"{speeds[-1]:.1f}", (len(levels) - 1, speeds[-1]), xytext=(8, 0),
                textcoords="offset points", va="center", color=INK, fontsize=9,
            )  # fmt: skip
        axes.set_ylim(bottom=0)
        style(axes, levels, f"{server}, tokens per second\n(higher is better)")
    machines = [
        Line2D([], [], color=MUTED, linewidth=2, linestyle=line, label=result["hardware"])
        for result, line in ((old[names[0]], "--"), (new[names[0]], "-"))
    ]
    figure.legend(handles=machines, loc="outside upper left", ncols=2, frameon=False)
    figure.supxlabel(
        f"{load['model'].split('/')[-1]}, {load['max_tokens']} new tokens per request, "
        f"{load['repeats']} runs per point. Every panel has its own scale.",
        fontsize=9, color=MUTED, x=0.01, ha="left",
    )  # fmt: skip
    return figure


def save_plot(results: dict[str, dict], path: Path) -> None:
    draw(results).savefig(path, dpi=150)
    print(f"plot saved as {path}", flush=True)


def load_results(label: str) -> dict[str, dict]:
    """The saved results of every server that was measured under this label."""
    paths = {name: RESULTS / f"{label}-{name}.json" for name in SERVERS}
    results = {
        name: json.loads(path.read_text(encoding="utf-8"))
        for name, path in paths.items()
        if path.exists()
    }
    if not results:
        raise SystemExit(f"no results called {label}-*.json in {RESULTS}")
    return results


def main(arguments: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--label", required=True, help="start of the result files' names")
    parser.add_argument("--compare", metavar="LABEL", help="results of a second machine")
    args = parser.parse_args(arguments)
    results = load_results(args.label)
    if args.compare is None:
        save_plot(results, RESULTS / f"{args.label}-servers.png")
        return
    path = RESULTS / f"compare-{args.label}-{args.compare}.png"
    draw_comparison(results, load_results(args.compare)).savefig(path, dpi=150)
    print(f"plot saved as {path}", flush=True)


if __name__ == "__main__":
    main()
