"""Plot paired LEMON score distributions before and after C2 recentering."""

import argparse
import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter


def number(x):
    return f"{x:+.3f}".replace(".", ",").replace("-", "−")


def plot(predictions: Path, output: Path):
    with predictions.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    arms = [("source_only", "До адаптації · G за 163 учасниками HBN"),
            ("adapted", "Після центрування · G за 40 учасниками LEMON")]
    scores = np.array([[float(r[f"{arm}_score"]) for r in rows] for arm, _ in arms])
    labels = np.array([r["true_label"] for r in rows])
    styles = [("F", "#0068A6", "-", "o"), ("M", "#B54A00", "--", "s")]
    low, high = min(0, scores.min()), max(0, scores.max())
    pad = 0.035 * (high - low)
    left, right = low - pad, high + pad

    fig, axes = plt.subplots(2, 1, figsize=(9.5, 7), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.105, right=0.715, top=0.785, bottom=0.17, hspace=0.44)
    fig.text(0.055, 0.935, "Оцінки моделі HBN на учасниках LEMON", fontsize=18, weight="bold")
    counts = "   ·   ".join(f"{c} = {sum(labels == c)}" for c in ("F", "M"))
    fig.text(0.055, 0.884, f"Ті самі {len(rows)} учасники   ·   {counts}   ·   Сіра вертикаль позначає поріг 0.",
             fontsize=11, color="#394757")
    fig.text(0.025, 0.49, "Частка класу з оцінкою ≤ s, %", rotation=90, va="center", fontsize=11)

    summaries = []
    for ax, values, (_, title) in zip(axes, scores, arms):
        ax.set_title(title, fontsize=12, weight="bold", loc="left", pad=10)
        ax.set(xlim=(left, right), ylim=(-20, 105), yticks=[0, 25, 50, 75, 100])
        ax.spines[["left", "right", "top"]].set_visible(False)
        ax.spines["bottom"].set_color("#AAB6C0")
        ax.tick_params(length=0, pad=6)
        ax.grid(axis="y", color="#DFE5EA", linewidth=0.8)
        ax.axvline(0, color="#637180", linewidth=1.3, linestyle=":", zorder=1)
        ax.text(1.06, 0.91, "Середні оцінки", transform=ax.transAxes, fontsize=11, weight="bold")
        means = []
        for i, (label, color, line, marker) in enumerate(styles):
            x = np.sort(values[labels == label])
            mean = x.mean()
            means.append(mean)
            # Extend the empirical CDF to both ends of the common scale.
            ax.step(np.r_[left, x, right], np.r_[0, 100 * np.arange(1, x.size + 1) / x.size, 100],
                    where="post", color=color, linestyle=line, linewidth=1.9)
            ax.plot(mean, -6 - 9 * i, marker=marker, color=color, markersize=6)
            y = 0.71 - i * 0.18
            ax.plot([1.06, 1.10, 1.14], [y] * 3, marker=marker, markevery=[1], linestyle=line,
                    color=color, transform=ax.transAxes, clip_on=False, linewidth=1.9)
            ax.text(1.17, y, label, color=color, weight="bold", va="center", transform=ax.transAxes)
            ax.text(1.40, y, number(mean), ha="right", va="center", fontsize=11, transform=ax.transAxes)
        d = means[0] - means[1]
        summaries.append([*means, d])
        ax.text(1.06, 0.24, "D (F − M)", fontsize=10, transform=ax.transAxes)
        ax.text(1.40, 0.24, number(d), fontsize=11, ha="right", weight="bold", transform=ax.transAxes)

    axes[-1].xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}".replace(".", ",").replace("-", "−")))
    axes[-1].set_xlabel("Оцінка s моделі для F", fontsize=11, labelpad=5)
    df, dm, dd = np.subtract(summaries[1], summaries[0])
    fig.text(0.055, 0.04, f"Зміна після центрування      Δ середнього F  {number(df)}"
             f"      Δ середнього M  {number(dm)}      ΔD  {number(dd)}", fontsize=11, weight="bold")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=190, facecolor="white", metadata={"Title": "C2 · HBN → LEMON"})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(args.predictions, args.output)
