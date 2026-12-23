import numpy as np
import pytest

from groove_surprisal import data as D
from groove_surprisal.paths import RAW

needs_raw = pytest.mark.skipif(
    not (RAW / "senn2023" / "Drum_Pattern_Complexity" / "S.Rda").exists(),
    reason="raw data not downloaded (run scripts/download_data.py)",
)


def test_events_to_grid():
    grid = D.events_to_grid([0.0, 0.25, 1.0, 1.0], ["BD", "HH", "SD", "HH"], 8)
    assert grid.shape == (8, 3)
    assert grid[0].tolist() == [1, 0, 0]
    assert grid[1].tolist() == [0, 0, 1]
    assert grid[4].tolist() == [0, 1, 1]
    assert grid.sum() == 4


def test_events_outside_grid_are_dropped():
    assert D.events_to_grid([0.0, 16.0], ["BD", "BD"], 16).sum() == 1


@pytest.mark.parametrize("name", ["A_01_TayR_2", "01_TayR_2.mp3", "TayR_2"])
def test_stimulus_track(name):
    assert D.stimulus_track(name) == "TayR_2"


@needs_raw
def test_grids_match_published_matrices():
    """Our grids for the 40 stimuli reproduce the onset matrices published with Senn (2023)."""
    import rdata

    published = np.asarray(rdata.read_rda(RAW / "senn2023" / "Drum_Pattern_Complexity" / "S.Rda")["S"])
    stimuli = D.load_stimuli40()
    order = stimuli.assign(num=stimuli.Stimulus.astype(int)).sort_values("num").Track.tolist()
    grids = D.grids40(D.load_events40())
    mismatched_cells = [int((grids[t] != published[:, :, i]).sum()) for i, t in enumerate(order)]
    assert sum(m == 0 for m in mismatched_cells) >= 38
    assert max(mismatched_cells) <= 1


@needs_raw
def test_rated_patterns_have_onsets():
    rated = set(D.load_ratings_2018().Stimulus.unique())
    corpus = set(D.corpus_grids(D.load_corpora(), "Lucerne"))
    assert len(rated) == 248
    assert rated - corpus == {"GadS_7"}


@needs_raw
def test_lgl_grids_agree_with_corpus_on_shared_patterns():
    if not (RAW / "lgl" / "events.csv").exists():
        pytest.skip("LGL not downloaded")
    events = D.load_lgl_events()
    off = (np.abs(events.position * 4 - np.round(events.position * 4)) > 1e-6).groupby(events.siglum).mean()
    lgl = D.lgl_grids(events)
    corpus = D.corpus_grids(D.load_corpora(), "Lucerne")
    shared = [t for t in lgl if t in corpus and corpus[t].shape[0] >= 128 and off[t] <= 0.05]
    agreement = np.mean([(lgl[t] == corpus[t][:128]).mean() for t in shared])
    assert len(shared) > 200
    assert agreement > 0.995
