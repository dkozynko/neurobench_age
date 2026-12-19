"""Plot the frozen aggregate HBN → LEMON transfer estimates."""

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def interval(ax, row, estimate, ci, marker, color):
    low, high = (100 * value for value in ci)
    ax.hlines(row, low, high, color=color, linewidth=2)
    ax.vlines([low, high], row - 0.06, row + 0.06, color=color, linewidth=1.5)
    ax.plot(100 * estimate, row, marker=marker, markersize=7, color=color)


def plot(metrics, output):
    baseline, adapted, delta = (metrics[k] for k in ("source_only", "adapted", "primary"))
    if delta["estimate"] is None:
        raise ValueError("the primary contrast is unavailable")
    fig, (absolute, difference) = plt.subplots(2, 1, figsize=(7.1, 4.65))
    fig.subplots_adjust(left=0.235, right=0.95, bottom=0.24, top=0.745, hspace=1.24)
    fig.text(0.055, 0.91, "Перенесення HBN → LEMON", fontsize=17, weight="bold")
    n = metrics["independent_people"]["LEMON_test"]
    fig.text(0.055, 0.846, f"Незалежна тестова група LEMON (n = {n})", fontsize=11)

    for ax, reference in ((absolute, 50), (difference, 0)):
        ax.axvline(reference, linestyle="--", linewidth=1.1, color="#666666", zorder=0)
        ax.spines[["top", "left", "right"]].set_visible(False)
        ax.spines["bottom"].set_color("#656565")
        ax.tick_params(axis="y", length=0, pad=10, labelsize=10)
        ax.tick_params(axis="x", labelsize=9)

    absolute.set_title("Збалансована точність, %", loc="left", fontsize=11, weight="bold")
    absolute.set(yticks=[1, 0], yticklabels=["Без адаптації", "З адаптацією"],
                 xlim=(0, 100), xticks=[0, 25, 50, 75, 100], ylim=(-0.45, 1.45))
    interval(absolute, 1, baseline["balanced_accuracy"], baseline["BA_CI95"], "o", "#415465")
    interval(absolute, 0, adapted["balanced_accuracy"], adapted["BA_CI95"], "s", "#007068")

    difference.set_title("Парна різниця точності, відсоткові пункти",
                         loc="left", fontsize=11, weight="bold")
    extent = max(10, 5 * math.ceil(100 * max(abs(x) for x in delta["CI95"]) / 5))
    # Keep both directions equally visible and leave room for the interval caps.
    difference.set(xlim=(-1.05 * extent, 1.05 * extent),
                   xticks=[-extent, -extent / 2, 0, extent / 2, extent],
                   yticks=[0], yticklabels=["Зміна після\nадаптації"], ylim=(-0.36, 0.36))
    interval(difference, 0, delta["estimate"], delta["CI95"], "D", "#007068")

    fig.text(0.055, 0.115, "Пунктир позначає випадковий рівень (50 %) та нульову різницю.",
             fontsize=9)
    fig.text(0.055, 0.055, "95 % ДІ отримано парним бутстрепом учасників за фіксованих навчання й калібрування.",
             fontsize=8.5)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=190, facecolor="white", metadata={"Title": "C2 · HBN → LEMON"})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(json.loads(args.metrics.read_text()), args.output)
