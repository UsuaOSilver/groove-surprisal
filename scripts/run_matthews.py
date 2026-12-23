"""Head-to-head on the 60 rhythms of Matthews, Vuust & Cannon (2026): their syncopation
index and delta surprisal (hand-specified metrical templates) against surprisal from the
corpus-trained models, as predictors of mean wanting-to-move ratings.

The rhythms are one 4/4 bar on a 32nd-note grid (eighth-note hi-hat), played four times
at 96 BPM. Only 12 of the 60 fit a 16th-note grid, so our models cannot score them as
heard. This script uses a double-time reading instead: each 32nd becomes a 16th, so the
bar becomes two bars at 192 BPM with the hi-hat on quarter notes. That changes the metric
hierarchy the models apply (the original beat 3 becomes a downbeat), so results here are
exploratory only.
"""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from groove_surprisal.paths import PROCESSED, RAW
from groove_surprisal.scoring import Scorer

SRC = RAW / "matthews2026"
ROWS = {"kick": 0, "snare": 1, "hihat": 2}


def load_grid(path) -> np.ndarray:
    table = pd.read_csv(path, index_col=0)
    bar32 = np.zeros((32, 3), dtype=np.uint8)
    for name, col in ROWS.items():
        bar32[:, col] = table.loc[name].to_numpy()
    return np.tile(bar32, (4, 1))  # double-time reading: 32nds as 16ths, 8 bars


def main() -> None:
    info = pd.concat([pd.read_csv(SRC / f"{s}_rhythmInfo_30.csv").assign(set=s) for s in ("DS", "SI")])
    info = info.set_index("name")
    grids = {n: load_grid(SRC / f"CSVs_{r.set}_30" / f"{n}.csv") for n, r in info.iterrows()}
    ratings = pd.read_csv(SRC / "df_ratings.csv")
    data = info.join(Scorer().score_all(grids)).join(ratings.groupby("stims").move_ratings.mean().rename("move"))
    data.to_csv(PROCESSED / "scores_matthews.csv")

    measures = ["syncIndex", "deltaSurp"] + [c for c in data if c.startswith("S_")]
    print(f"n = {len(data)} rhythms, {ratings.ID.nunique()} raters")
    print(f"{'measure':12s} {'r':>6s} {'R2 lin':>7s} {'R2 quad':>8s} | added to syncIndex + deltaSurp: dR2, p")
    both = smf.ols("move ~ syncIndex + deltaSurp", data).fit()
    for m in measures:
        lin = smf.ols(f"move ~ {m}", data).fit()
        quad = smf.ols(f"move ~ {m} + I({m} ** 2)", data).fit()
        line = f"{m:12s} {data.move.corr(data[m]):+6.2f} {lin.rsquared:7.3f} {quad.rsquared:8.3f}"
        if m.startswith("S_"):
            full = smf.ols(f"move ~ syncIndex + deltaSurp + {m}", data).fit()
            line += f" | {full.rsquared - both.rsquared:+.3f}, p = {full.pvalues[m]:.3f}"
        print(line)
    print(f"syncIndex + deltaSurp together: R2 = {both.rsquared:.3f}")
    for m in [c for c in data if c.startswith("S_nn")]:
        alone = smf.ols(f"move ~ {m}", data).fit()
        plus = smf.ols(f"move ~ {m} + deltaSurp", data).fit()
        print(f"deltaSurp added to {m}: dR2 = {plus.rsquared - alone.rsquared:+.3f}, p = {plus.pvalues.deltaSurp:.3f}")
    print(data[measures].corr().round(2).loc[["syncIndex", "deltaSurp"]].to_string())
    for label, part in data.groupby("set"):
        print(f"set {label}: r(move, deltaSurp) = {part.move.corr(part.deltaSurp):+.2f}, "
              + ", ".join(f"r(move, {m}) = {part.move.corr(part[m]):+.2f}" for m in measures if m.startswith("S_nn")))


if __name__ == "__main__":
    main()
