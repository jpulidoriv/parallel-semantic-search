from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RESULTS = Path(__file__).resolve().parents[1] / "results"
subset = pd.read_csv(RESULTS / "subset.csv", index_col="engine")
test = pd.read_csv(RESULTS / "test.csv", index_col="engine")
threads = [1, 2, 4, 8]
parallel = test.loc[[f"threads_{t}" for t in threads]]
engines = ["loop", "numpy", "sequential"] + list(parallel.index)
names = ["Loop", "NumPy", "Seq."] + [f"{t}T" for t in threads]
colors = ["#986044", "#137d76", "#324467"] + ["#417ab4"] * 4
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "figure.facecolor": "white"})


def dashboard(title):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), layout="constrained")
    fig.suptitle(title + "   |   Apple M3 · 57,638 documents · K = 10", fontsize=15)
    for ax in axes:
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
    return fig, axes


fig, axes = dashboard("Single-query search · 32 test queries")
for ax, column, title, unit in zip(
    axes, ["total_s", "median_ms", "qps"],
    ["Time per pass", "Median latency", "Throughput"],
    ["Seconds", "Milliseconds", "Queries / second"]
):
    values = subset.loc[engines, column]
    bars = ax.bar(names, values, color=colors)
    ax.set_yscale("log")
    ax.set_ylim(values.min() * 0.55, values.max() * 2.5)
    ax.bar_label(bars, labels=[f"{x:.3g}" for x in values], padding=3, fontsize=9)
    ax.set_title(title)
    ax.set_ylabel(unit + " (log scale)")
fig.savefig(RESULTS / "comparison.png", dpi=160)

fig, axes = dashboard(f"Strong scaling · {int(test.iloc[0]['queries'])} test queries")
for ax in axes:
    ax.set_xticks(threads)
    ax.set_xlabel("Worker threads")
    ax.set_ylim(bottom=0)
for ax, column, title, unit in zip(
    axes, ["mean_ms", "speedup_vs_sequential", "efficiency_pct"],
    ["Mean latency", "Speedup vs. sequential C++", "Parallel efficiency"],
    ["Milliseconds", "Speedup (×)", "Efficiency (%)"]
):
    values = parallel[column].to_numpy()
    ax.set_title(title)
    ax.set_ylabel(unit)
    ax.plot(threads, values, "o-", color="#137d76", linewidth=2, label="Measured")
    if column == "speedup_vs_sequential":
        ax.plot(threads, threads, "--", color="#986044", label="Ideal")
        ax.legend()
    ax.set_ylim(0, max(values.max(), 8 if column == "speedup_vs_sequential" else 0) * 1.18)
    for t, value in zip(threads, values):
        ax.annotate(f"{value:.2f}", (t, value), xytext=(0, 9), textcoords="offset points",
                    ha="center", fontsize=9)
fig.savefig(RESULTS / "scaling.png", dpi=160)
