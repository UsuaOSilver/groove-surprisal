"""Robustness checks on individual ratings and a mediation test (Lucerne Groove Library).

1. Rating-level regressions with participant fixed effects (absorbing each rater's
   scale use) and standard errors clustered by stimulus, so that the 20-odd ratings of
   one pattern are not treated as independent evidence.
2. Does surprisal act on urge to move through perceived regularity and interest (the two
   pathways of Senn et al. 2024)? Product-of-coefficients on stimulus means, with a
   percentile bootstrap over stimuli.
"""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from groove_surprisal.paths import PROCESSED

BASE = "logTempo + density + syncopation"
X = "S_nn_large"


def main() -> None:
    scores = pd.read_csv(PROCESSED / "scores_lgl.csv").set_index("Stimulus")
    scores = scores[scores.off_grid <= 0.05]
    z = lambda s: (s - s.mean()) / s.std()
    for c in ["logTempo", "density", "syncopation", "S_pos", "S_ltm", "S_nn_small", "S_nn_large"]:
        scores[c] = z(scores[c])

    ratings = pd.read_csv(PROCESSED / "ratings_lgl.csv")
    data = ratings.join(scores[[c for c in scores if c in BASE or c.startswith("S_")]], on="Stimulus", how="inner")
    print(f"1. rating level: {len(data)} ratings, {data.ParticipantID.nunique()} participants, "
          f"{data.Stimulus.nunique()} patterns (predictors in SD units)")
    for y in ("MOV", "REG", "INT", "PLE"):
        for x in ("S_ltm", "S_nn_small", "S_nn_large"):
            m = smf.ols(f"{y} ~ {BASE} + {x} + C(ParticipantID)", data).fit(
                cov_type="cluster", cov_kwds={"groups": pd.factorize(data.Stimulus)[0]})
            print(f"   {y}  {x:10s} b = {m.params[x]:+.3f}  95% CI [{m.conf_int().loc[x, 0]:+.3f}, "
                  f"{m.conf_int().loc[x, 1]:+.3f}]  p = {m.pvalues[x]:.2g}")

    print(f"\n2. mediation on stimulus means (n = {len(scores)}), X = {X}, controls: {BASE}")
    def paths(d):
        a_reg = smf.ols(f"REG ~ {BASE} + {X}", d).fit().params[X]
        a_int = smf.ols(f"INT ~ {BASE} + {X}", d).fit().params[X]
        out = smf.ols(f"MOV ~ {BASE} + {X} + REG + INT", d).fit().params
        total = smf.ols(f"MOV ~ {BASE} + {X}", d).fit().params[X]
        return {"via regularity": a_reg * out.REG, "via interest": a_int * out.INT, "direct": out[X], "total": total}
    est = paths(scores)
    rng = np.random.default_rng(0)
    boot = pd.DataFrame([paths(scores.iloc[rng.integers(0, len(scores), len(scores))]) for _ in range(2000)])
    for k, v in est.items():
        lo, hi = boot[k].quantile([0.025, 0.975])
        print(f"   {k:15s} {v:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]")


if __name__ == "__main__":
    main()
