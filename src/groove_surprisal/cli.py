"""groove-surprisal: score a MIDI drum loop.

    groove-surprisal loop.mid                  # summary table
    groove-surprisal loop.mid --heatmap h.png  # also save a per-step surprisal heatmap
    groove-surprisal a.mid b.mid --json        # machine-readable output

Short loops are repeated to 8 bars, the length of the rated Lucerne patterns, so scores
are comparable with the reference distribution. Surprisal comes from the transformer
trained on Groove MIDI, Loop Loft and Lakh MIDI (models/drum_lm_large.pt).
"""
import argparse
import json
import sys

import numpy as np

from . import features as F
from . import ngram as N
from .data import INSTRUMENTS, STEPS_PER_BAR
from .midi import Unusable, drum_grid
from .paths import PROCESSED
from .scoring import NEURAL_PATHS

REFERENCE_STEPS = 8 * STEPS_PER_BAR
NAMES = {"BD": "Bass drum", "SD": "Snare", "HH": "Hi-hat"}


def load_model(name: str = "S_nn_large"):
    from .neural import DrumLM
    path = NEURAL_PATHS[name]
    if not path.exists():
        sys.exit(f"model not found: {path}. Train it with scripts/train_neural.py")
    return DrumLM.load(path)


MAX_STEPS = 16 * STEPS_PER_BAR  # the transformer's context length


def to_reference_length(grid: np.ndarray) -> np.ndarray:
    """Repeat short loops to 8 bars; keep at most the first 16 bars of long files."""
    if len(grid) >= REFERENCE_STEPS:
        return grid[:MAX_STEPS]
    reps = -(-REFERENCE_STEPS // len(grid))
    return np.tile(grid, (reps, 1))[:REFERENCE_STEPS]


def reference_scores():
    """Mean surprisal and ratings of the rated on-grid Lucerne Groove Library patterns, if built."""
    path = PROCESSED / "scores_lgl.csv"
    if not path.exists():
        return None
    import pandas as pd
    s = pd.read_csv(path)
    return s[s.off_grid <= 0.05]


def analyse(grid: np.ndarray, model) -> dict:
    loop_steps = len(grid)
    grid = to_reference_length(grid)
    dist = model.distributions(grid)
    per_inst = N.instrument_surprisal(dist, grid)
    joint = N.surprisal(dist, grid)
    return {
        "bars": len(grid) // STEPS_PER_BAR,
        "density": float(F.event_density(grid)),
        "syncopation_per_bar": float(F.syncopation_witek(grid) / (len(grid) / STEPS_PER_BAR)),
        "surprisal_bits_per_step": float(joint.mean()),
        # the model learns a repeated loop quickly; this is the surprisal of hearing it once
        "surprisal_first_pass": float(joint[:min(loop_steps, len(grid))].mean()),
        "surprisal_by_instrument": {i: float(per_inst[:, k].mean()) for k, i in enumerate(INSTRUMENTS)},
        "_grid": grid, "_per_inst": per_inst,
    }


def place(result: dict, ref) -> dict:
    """Percentile among rated patterns and the nearest rated patterns by surprisal."""
    if ref is None:
        return {}
    s = result["surprisal_bits_per_step"]
    near = ref.iloc[(ref.S_nn_large - s).abs().argsort()[:3]]
    return {
        "percentile_among_rated": float((ref.S_nn_large < s).mean() * 100),
        "nearest_rated": [{"title": r.Title, "artist": r.Band, "surprisal": round(r.S_nn_large, 3),
                           "regularity": round(r.REG, 2), "urge_to_move": round(r.MOV, 2)}
                          for r in near.itertuples()],
    }


def heatmap(result: dict, path: str, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("blues", ["#f0efec", "#9ec5f4", "#3987e5", "#1c5cab", "#0d366b"])
    grid, surp = result["_grid"], result["_per_inst"]
    n = min(len(grid), 4 * STEPS_PER_BAR)
    fig, ax = plt.subplots(figsize=(max(4, n / 7), 1.8), facecolor="#fcfcfb")
    im = ax.imshow(surp[:n].T, aspect="auto", cmap=cmap, vmin=0, vmax=4, interpolation="nearest")
    t, k = np.nonzero(grid[:n])
    ax.scatter(t, k, s=12, facecolors="none", edgecolors="#0b0b0b", linewidths=0.8)
    for x in range(4, n, 4):
        ax.axvline(x - 0.5, color="#fcfcfb", linewidth=3 if x % STEPS_PER_BAR == 0 else 1.2)
    ax.set_yticks(range(3), [NAMES[i] for i in INSTRUMENTS])
    ax.set_xticks(range(0, n, 4), [str(1 + b // 4) for b in range(0, n, 4)])
    ax.set_xlabel("Beat (circles = onsets)")
    ax.set_title(title, loc="left", fontsize=9)
    for side in ax.spines.values():
        side.set_visible(False)
    fig.colorbar(im, ax=ax, pad=0.01).set_label("Surprisal (bits)")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="groove-surprisal", description=__doc__.split("\n")[0])
    ap.add_argument("midi", nargs="+", help="MIDI drum loop(s), 4/4, General MIDI drum notes")
    ap.add_argument("--heatmap", help="save a heatmap PNG (with several files, used as a name prefix)")
    ap.add_argument("--json", action="store_true", help="print JSON instead of a table")
    ap.add_argument("--any-channel", action="store_true", help="read drum notes on every MIDI channel")
    args = ap.parse_args(argv)

    model, ref = load_model(), reference_scores()
    out, status = {}, 0
    for path in args.midi:
        try:
            grid = drum_grid(path, min_onsets=1, any_channel=args.any_channel)
        except (Unusable, OSError, ValueError) as e:
            print(f"{path}: cannot read ({e})" + ("; try --any-channel" if str(e) == "no drum part" and not args.any_channel else ""), file=sys.stderr)
            status = 1
            continue
        r = analyse(grid, model)
        r.update(place(r, ref))
        if args.heatmap:
            target = args.heatmap if len(args.midi) == 1 else f"{args.heatmap}_{len(out)}.png"
            heatmap(r, target, f"{path}: {r['surprisal_bits_per_step']:.2f} bits/step")
            r["heatmap"] = target
        out[path] = {k: v for k, v in r.items() if not k.startswith("_")}

    if args.json:
        print(json.dumps(out, indent=2))
        return status
    for path, r in out.items():
        print(f"\n{path}  ({r['bars']} bars)")
        print(f"  surprisal       {r['surprisal_bits_per_step']:.3f} bits per 16th step"
              + (f"  (higher than {r['percentile_among_rated']:.0f}% of rated patterns)" if "percentile_among_rated" in r else ""))
        print(f"  first pass      {r['surprisal_first_pass']:.3f} bits per 16th step (the loop heard once)")
        print("  by instrument   " + ", ".join(f"{NAMES[i]} {v:.2f}" for i, v in r["surprisal_by_instrument"].items()))
        print(f"  syncopation     {r['syncopation_per_bar']:.1f} per bar (Witek index)")
        print(f"  density         {r['density']:.3f} onsets per 16th step")
        for n in r.get("nearest_rated", []):
            print(f"  similar         {n['title']} ({n['artist']}): {n['surprisal']:.2f} bits, "
                  f"regularity {n['regularity']}, urge to move {n['urge_to_move']} (0-6 scale)")
        if "heatmap" in r:
            print(f"  heatmap         {r['heatmap']}")
    return status


if __name__ == "__main__":
    sys.exit(main())
