"""Figures for the write-up. Run after run_analysis.py. Writes PNG and SVG to figures/."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from groove_surprisal import ngram as N
from groove_surprisal.neural import DrumLM
from groove_surprisal.paths import FIGURES, PROCESSED
from groove_surprisal.scoring import NEURAL_PATHS, load_grids

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]  # categorical slots 1-3 (validated palette)
BLUES = LinearSegmentedColormap.from_list("blues", ["#f0efec", "#9ec5f4", "#3987e5", "#1c5cab", "#0d366b"])
MEASURES = {"S_pos": "Metric position only", "S_both": "n-gram (corpus + within pattern)",
            "S_nn_large": "Transformer (large corpus)"}

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False,
})


def save(fig, name):
    FIGURES.mkdir(exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(FIGURES / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_delta_r2():
    res = pd.read_csv(PROCESSED / "results.csv")
    rows = [("LGL", "MOV", "Urge to move"), ("LGL", "PLE", "Pleasure"), ("LGL", "REG", "Regularity"),
            ("LGL", "INT", "Interest"), ("2018", "Groove", "Groove, 2018 study")]
    base = {"LGL": "logTempo + density + syncopation", "2018": "Syncopation + Event_Density + logTempo"}
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    h = 0.24
    for j, (m, label) in enumerate(MEASURES.items()):
        for i, (study, outcome, _) in enumerate(rows):
            r = res[(res.study == study) & (res.subset == "all") & (res.outcome == outcome)
                    & (res.baseline == base[study]) & (res.measure == m)].iloc[0]
            y = i + (j - 1) * h
            sig = r.p < 0.05
            ax.barh(y, r.delta_R2, height=h - 0.04, color=SERIES[j] if sig else SURFACE,
                    edgecolor=SERIES[j], linewidth=1.2, label=label if i == 0 else None)
    ax.set_yticks(range(len(rows)), [r[2] for r in rows])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Added R² beyond tempo, density and syncopation")
    ax.set_title("Surprisal predicts perceived regularity far more than urge to move", loc="left", pad=16)
    ax.text(0, 1.02, "Lucerne Groove Library, 387 patterns; 2018 study, 247 patterns. Hollow bar: p ≥ .05",
            transform=ax.transAxes, color=INK2, fontsize=8)
    ax.legend(loc="lower right")
    save(fig, "fig1_delta_r2")


def fig_scatter():
    s = pd.read_csv(PROCESSED / "scores_lgl.csv")
    s = s[s.off_grid <= 0.05]
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.0), sharex=True)
    for ax, (col, label) in zip(axes, [("REG", "Perceived regularity"), ("MOV", "Urge to move")]):
        d = s[["S_nn_large", col]].dropna()
        ax.scatter(d.S_nn_large, d[col], s=14, color=SERIES[0], alpha=0.55, edgecolors=SURFACE, linewidths=0.5)
        b = np.polyfit(d.S_nn_large, d[col], 1)
        xs = np.linspace(d.S_nn_large.min(), d.S_nn_large.max(), 50)
        ax.plot(xs, np.polyval(b, xs), color=INK, linewidth=2)
        r = np.corrcoef(d.S_nn_large, d[col])[0, 1]
        ax.set_title(f"{label}  (r = {r:+.2f})", loc="left")
        ax.set_xlabel("Mean surprisal, bits per 16th step")
    axes[0].set_ylabel("Mean rating")
    fig.suptitle("More surprising patterns are heard as less regular (387 patterns, raw means)",
                 x=0.01, ha="left", fontsize=9, color=INK2, y=0.98)
    fig.tight_layout()
    save(fig, "fig2_scatter")


def fig_heatmap():
    s = pd.read_csv(PROCESSED / "scores_lgl.csv")
    s = s[s.off_grid <= 0.05].sort_values("S_nn_large")
    grids = load_grids("lgl")
    model = DrumLM.load(NEURAL_PATHS["S_nn_large"])
    picks = [(s.iloc[0], "Least surprising"), (s.iloc[-1], "Most surprising")]
    fig, axes = plt.subplots(2, 1, figsize=(7.0, 2.9), sharex=True)
    for ax, (row, label) in zip(axes, picks):
        g = grids[row.Stimulus][:32]
        surp = N.instrument_surprisal(model.distributions(grids[row.Stimulus]), grids[row.Stimulus])[:32]
        im = ax.imshow(surp.T, aspect="auto", cmap=BLUES, vmin=0, vmax=4, interpolation="nearest")
        t, k = np.nonzero(g)
        ax.scatter(t, k, s=12, facecolors="none", edgecolors=INK, linewidths=0.8)
        ax.set_yticks(range(3), ["Bass drum", "Snare", "Hi-hat"])
        ax.set_title(f"{label}: {row.Title} ({row.Band}), {row.S_nn_large:.2f} bits/step", loc="left", fontsize=9)
        ax.grid(False)
        for x in range(4, 32, 4):
            ax.axvline(x - 0.5, color=SURFACE, linewidth=1.5 if x % 16 else 3)
    axes[1].set_xticks(range(0, 32, 4), [f"{1 + i // 4}" for i in range(0, 32, 4)])
    axes[1].set_xlabel("Beat (two bars shown; circles = onsets)")
    cb = fig.colorbar(im, ax=axes, shrink=0.9, pad=0.02)
    cb.set_label("Surprisal (bits)")
    cb.outline.set_visible(False)
    save(fig, "fig3_heatmap")


if __name__ == "__main__":
    fig_delta_r2()
    fig_scatter()
    fig_heatmap()
    print("wrote", sorted(p.name for p in FIGURES.glob("fig*")))
