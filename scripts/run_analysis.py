"""Score the rated patterns and test surprisal against the ratings.

Two rating studies:
  2018  Senn et al. 2018      247 drum-only patterns, Groove (z-scored)
  LGL   Bechtold et al. 2026  drum-and-bass patterns, urge to move (MOV), regularity (REG),
                              interest (INT), pleasure (PLE); patterns whose drum events
                              are more than 5% off the 16th-note grid are excluded

Each test adds one surprisal measure to a baseline regression on stimulus means and
reports the gain in R2. Writes data/processed/scores_2018.csv, scores_lgl.csv and
results.csv.
"""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from groove_surprisal.paths import PROCESSED
from groove_surprisal.scoring import Scorer, load_grids

MEASURES = ["S_pos", "S_ltm", "S_stm", "S_both", "S_nn_small", "S_nn_large"]
MAX_OFF_GRID = 0.05


def split_half(ratings: pd.DataFrame, stim: str, value: str, n: int = 200, seed: int = 0) -> float:
    """Spearman-Brown reliability of the stimulus means."""
    rng = np.random.default_rng(seed)
    rs = []
    for _ in range(n):
        half = rng.random(len(ratings)) < 0.5
        a = ratings[half].groupby(stim)[value].mean()
        b = ratings[~half].groupby(stim)[value].mean()
        rs.append(a.corr(b))
    r = float(np.mean(rs))
    return 2 * r / (1 + r)


def test(data: pd.DataFrame, study: str, subset: str, outcome: str, baseline: str, rows: list) -> None:
    base = smf.ols(f"{outcome} ~ {baseline}", data).fit()
    for x in [m for m in MEASURES if m in data and m not in baseline]:
        full = smf.ols(f"{outcome} ~ {baseline} + {x}", data).fit()
        quad = smf.ols(f"{outcome} ~ {baseline} + {x} + I({x} ** 2)", data).fit()
        rows.append({
            "study": study, "subset": subset, "n": len(data), "outcome": outcome, "baseline": baseline,
            "baseline_R2": base.rsquared, "measure": x, "r": data[outcome].corr(data[x]),
            "delta_R2": full.rsquared - base.rsquared, "beta_per_sd": full.params[x] * data[x].std(),
            "p": full.pvalues[x], "quadratic_p": quad.pvalues.iloc[-1], "quadratic_b": quad.params.iloc[-1],
        })


def main() -> None:
    scorer = Scorer()
    rows: list = []

    # --- Senn et al. 2018 -------------------------------------------------------------
    s18 = pd.read_csv(PROCESSED / "stimuli2018.csv").set_index("Stimulus")
    s18 = s18[s18.in_corpus]
    lucerne = load_grids("lucerne")
    s18 = s18.join(scorer.score_all({t: lucerne[t] for t in s18.index}))
    s18["logTempo"] = np.log(s18.Tempo)
    s18.to_csv(PROCESSED / "scores_2018.csv")
    r18 = pd.read_csv(PROCESSED / "ratings2018.csv")
    print(f"2018: n = {len(s18)}, reliability of mean Groove = {split_half(r18, 'Stimulus', 'Groove'):.2f}")
    test(s18, "2018", "all", "Groove", "Syncopation + Event_Density", rows)
    test(s18, "2018", "all", "Groove", "Syncopation + Event_Density + logTempo", rows)

    # --- Lucerne Groove Library 2026 ----------------------------------------------------
    lgl = pd.read_csv(PROCESSED / "stimuli_lgl.csv").set_index("Stimulus")
    grids = load_grids("lgl")
    lgl = lgl[lgl.has_grid].join(scorer.score_all(grids))
    lgl["logTempo"] = np.log(lgl.Tempo)
    lgl.to_csv(PROCESSED / "scores_lgl.csv")
    on_grid = lgl[lgl.off_grid <= MAX_OFF_GRID]
    rl = pd.read_csv(PROCESSED / "ratings_lgl.csv")
    rel = {y: split_half(rl, "Stimulus", y) for y in ("MOV", "REG", "INT", "PLE")}
    print(f"LGL:  n = {len(on_grid)} on-grid of {len(lgl)}; reliability of means: "
          + ", ".join(f"{k} {v:.2f}" for k, v in rel.items()))
    subsets = {"all": on_grid, "new in 2026": on_grid[on_grid.new_in_2026], "also in 2018": on_grid[~on_grid.new_in_2026]}
    for name, data in subsets.items():
        for outcome in ("MOV", "REG", "INT", "PLE"):
            test(data, "LGL", name, outcome, "logTempo + density + syncopation", rows)
    for outcome in ("MOV", "REG", "INT", "PLE"):
        test(on_grid, "LGL", "all", outcome, "logTempo + density + syncopation + C(Style)", rows)
        # does context matter beyond how unusual each step is for its metric position?
        test(on_grid, "LGL", "all", outcome, "logTempo + density + syncopation + S_pos", rows)

    results = pd.DataFrame(rows)
    results.to_csv(PROCESSED / "results.csv", index=False)
    show = results.assign(baseline=results.baseline.str.replace("logTempo + density + syncopation", "T+D+S")
                          .str.replace("Syncopation + Event_Density", "S+D"))
    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 500)
    print(show.drop(columns=["quadratic_b"]).round(3).to_string(index=False))

    # how well do the two studies agree on the patterns they share?
    shared = on_grid.join(s18[["Groove"]], how="inner")
    print(f"\npatterns rated in both studies: n = {len(shared)}, "
          f"r(Groove 2018, MOV 2026) = {shared.Groove.corr(shared.MOV):.2f}")


if __name__ == "__main__":
    main()
