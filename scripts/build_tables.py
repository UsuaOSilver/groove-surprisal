"""Build the processed tables in data/processed/ from data/raw/.

Outputs
  grids_lucerne.npz, grids_magenta.npz, grids_loop.npz   track -> (steps, 3) binary grid
  grids_stimuli40.npz                                    the 40 four-bar stimuli (65 steps)
  ratings2018.csv        one row per rating (Senn et al. 2018)
  stimuli2018.csv        one row per rated pattern: mean groove, n, published features
  ratings2024.csv        one row per rating (Senn et al. 2024)
  stimuli40.csv          one row per pattern: published indices, mean ratings
  grids_lgl.npz, stimuli_lgl.csv, ratings_lgl.csv   Lucerne Groove Library (Bechtold et al. 2026)
"""
import numpy as np

from groove_surprisal import data as D
from groove_surprisal.paths import PROCESSED

FEATURES_2018 = [
    "Pattern_Category", "Event_Density", "Syncopation", "Tempo_Instability", "Swing_8", "Swing_16",
    "Tempo", "Tempo_Change", "Pattern_Periodicity", "Pattern_Variability", "Residual_Microtiming",
    "Beat_Salience",
]
SCALES_2024 = ["MOV", "PLE", "REG", "INT", "ENE"]


def main() -> None:
    PROCESSED.mkdir(parents=True, exist_ok=True)

    corpus = D.load_corpora()
    grids = {name: D.corpus_grids(corpus, name) for name in ("Lucerne", "Magenta", "Loop")}
    for name, g in grids.items():
        np.savez_compressed(PROCESSED / f"grids_{name.lower()}.npz", **g)
        print(f"{name:8s} {len(g):5d} tracks {sum(x.shape[0] for x in g.values()) // 16:6d} bars")

    r18 = D.load_ratings_2018()
    r18.to_csv(PROCESSED / "ratings2018.csv", index=False)
    s18 = r18.groupby("Stimulus").agg(Groove=("Groove", "mean"), n=("Groove", "size"))
    s18 = s18.join(r18.groupby("Stimulus")[FEATURES_2018].first())
    s18["in_corpus"] = s18.index.isin(list(grids["Lucerne"]))
    s18.to_csv(PROCESSED / "stimuli2018.csv")
    print(f"2018: {len(r18)} ratings, {len(s18)} patterns, {int(s18.in_corpus.sum())} with onsets in the corpus")

    events = D.load_events40()
    g40 = D.grids40(events)
    np.savez_compressed(PROCESSED / "grids_stimuli40.npz", **g40)

    r24 = D.load_ratings_2024()
    keep = ["ID", "Track", "Group", "Age", "Gender", "MusicalExpertise", "MSITraining", "Familiarity"]
    genres = list(r24.columns[r24.columns.get_loc("Rock"): r24.columns.get_loc("PopularMusic") + 1])
    r24[keep + SCALES_2024 + genres].to_csv(PROCESSED / "ratings2024.csv", index=False)

    s40 = D.load_stimuli40().set_index("Track")
    s40 = s40.join(r24.groupby("Track")[SCALES_2024].mean()).join(r24.groupby("Track").size().rename("n"))
    s40.to_csv(PROCESSED / "stimuli40.csv")
    print(f"2024: {len(r24)} ratings, {r24.Track.nunique()} patterns rated, {r24.ID.nunique()} participants")

    lgl = D.load_lgl_stimuli()
    grids_lgl = D.lgl_grids(D.load_lgl_events())
    np.savez_compressed(PROCESSED / "grids_lgl.npz", **grids_lgl)
    lgl["has_grid"] = lgl.index.isin(list(grids_lgl))
    lgl.to_csv(PROCESSED / "stimuli_lgl.csv")
    ratings = D.load_lgl_ratings()
    ratings.loc[:, :"MSI_Training"].to_csv(PROCESSED / "ratings_lgl.csv", index=False)
    print(f"LGL:  {len(ratings)} ratings, {len(lgl)} patterns ({int(lgl.new_in_2026.sum())} new in 2026), "
          f"{int((lgl.off_grid <= 0.05).sum())} with at most 5% off-grid drum events")


if __name__ == "__main__":
    main()
