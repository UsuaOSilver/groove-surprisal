"""Loaders for the raw datasets and the common grid representation.

A pattern is a binary array of shape (steps, 3): 16th-note steps by instrument layer,
in the order given by INSTRUMENTS. This matches the representation in Senn (2023).
"""
import re

import numpy as np
import pandas as pd

from .paths import RAW
from .rda import read_rda_frame

INSTRUMENTS = ("BD", "SD", "HH")  # bass drum, snare drum, cymbals
STEPS_PER_BEAT = 4
STEPS_PER_BAR = 16

_FAMILY = {"BassDrum": "BD", "SnareDrum": "SD", "Cymbal": "HH"}
_STIM40 = RAW / "stimuli40" / "Data_LORY_MNS_240229"


def events_to_grid(beats, instruments, n_steps: int | None = None) -> np.ndarray:
    """Turn onset events (metric time in beats, instrument label) into a binary grid."""
    steps = np.rint(np.asarray(beats, dtype=float) * STEPS_PER_BEAT).astype(int)
    if n_steps is None:
        n_steps = int(steps.max()) + 1
    grid = np.zeros((n_steps, len(INSTRUMENTS)), dtype=np.uint8)
    cols = np.array([INSTRUMENTS.index(i) for i in instruments])
    keep = (steps >= 0) & (steps < n_steps)
    grid[steps[keep], cols[keep]] = 1
    return grid


def load_corpora() -> pd.DataFrame:
    """Drum Groove Corpora (Hosken et al. 2021): one row per onset."""
    df = pd.read_csv(RAW / "corpora" / "DrumGrooveCorpora.csv", low_memory=False)
    return df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])


def corpus_grids(corpus: pd.DataFrame, name: str) -> dict[str, np.ndarray]:
    """Grids for every track of one corpus ('Lucerne', 'Magenta' or 'Loop').

    Tracks are padded to a whole number of bars.
    """
    out = {}
    for track, ev in corpus[corpus.Corpus == name].groupby("Track", sort=True):
        last = int(np.rint(ev.MetricTime.max() * STEPS_PER_BEAT))
        n_steps = (last // STEPS_PER_BAR + 1) * STEPS_PER_BAR
        out[track] = events_to_grid(ev.MetricTime, ev.Instrument, n_steps)
    return out


def load_ratings_2018() -> pd.DataFrame:
    """Senn et al. (2018): 8,329 ratings of 248 patterns. Groove is z-scored."""
    return read_rda_frame(RAW / "senn2018" / "data_180409.Rda", "data")


def load_stimuli40() -> pd.DataFrame:
    """Senn et al. (2023) stimulus set: one row per pattern, with published indices."""
    df = read_rda_frame(_STIM40 / "Stimuli_Information" / "stimuli.Rda")
    df["Track"] = df.Audiofile.map(stimulus_track)
    return df


def load_events40() -> pd.DataFrame:
    """Onset events for the 40 patterns, with dynamics and microtiming."""
    df = read_rda_frame(_STIM40 / "Stimuli_Information" / "drumpatterns.Rda")
    df["Track"] = df.Audiofile.map(stimulus_track)
    df["Layer"] = df.InstrumentFamily.map(_FAMILY)
    return df


def grids40(events: pd.DataFrame) -> dict[str, np.ndarray]:
    """Grids for the 40 patterns: four bars plus the downbeat of bar five (65 steps)."""
    return {t: events_to_grid(ev.Beats, ev.Layer, 65) for t, ev in events.groupby("Track", sort=True)}


def load_ratings_2024() -> pd.DataFrame:
    """Senn et al. (2024): 1,743 ratings by 179 participants.

    The published file covers 39 of the 40 patterns: stimulus 28 (GroD_5) has no rows.
    """
    df = pd.read_excel(RAW / "senn2024" / "data_zenodo_240502.xlsx")
    return df.copy().assign(Track=df.Stimulus_Name.map(stimulus_track))


# Lucerne Groove Library (Bechtold et al. 2026) event names -> layers. This follows the
# convention of the Drum Groove Corpora used for training, where the third layer holds
# hi-hat strokes only (no ride or crash) and the snare layer includes cross-stick. With
# this mapping the grids agree 99.9% with the corpus on the patterns the two share.
_LGL_LAYERS = {
    "BD": "BD", "BD.txt": "BD",
    "SD": "SD", "SD.txt": "SD", "SDC": "SD",
    "HH": "HH", "HH.txt": "HH", "HHh": "HH", "HHo": "HH",
}
_LGL = RAW / "lgl"
LGL_STEPS = 128  # eight bars


def load_lgl_stimuli() -> pd.DataFrame:
    """One row per pattern: mean ratings (MOV, PLE, REG, INT, ENE), tempo, style, and
    `off_grid`, the share of drum events that do not fall on a 16th-note position."""
    stimuli = pd.read_csv(_LGL / "stimuli.csv").drop(columns="Unnamed: 0").set_index("Stimulus")
    events = load_lgl_events()
    off = (np.abs(events.position * 4 - np.round(events.position * 4)) > 1e-6).groupby(events.siglum).mean()
    stimuli["off_grid"] = off.reindex(stimuli.index)
    stimuli["has_bass_only_name"] = stimuli.index.str.contains("+", regex=False)  # '+' marks patterns new in 2026
    return stimuli.rename(columns={"has_bass_only_name": "new_in_2026"})


def load_lgl_events() -> pd.DataFrame:
    """Drum events only (bass notes dropped), with the layer each event maps to."""
    events = pd.read_csv(_LGL / "events.csv")
    events = events[~events.name.str.match(r"^[A-Ha-h][Bb#]?\d?$")].copy()
    events["Layer"] = events.name.map(_LGL_LAYERS)
    return events


def lgl_grids(events: pd.DataFrame) -> dict[str, np.ndarray]:
    used = events.dropna(subset=["Layer"])
    return {t: events_to_grid(ev.position, ev.Layer, LGL_STEPS) for t, ev in used.groupby("siglum", sort=True)}


def load_lgl_ratings() -> pd.DataFrame:
    """9,170 ratings by 917 participants (20 or more per pattern)."""
    return pd.read_csv(_LGL / "observations.csv", low_memory=False).drop(columns="Unnamed: 0")


def stimulus_track(name: str) -> str:
    """'A_01_TayR_2' or '01_TayR_2.mp3' -> 'TayR_2' (the Lucerne library track name)."""
    m = re.search(r"([A-Za-z]{4}_\d)(?:\.mp3)?$", str(name))
    if not m:
        raise ValueError(f"unrecognised stimulus name: {name!r}")
    return m.group(1)
