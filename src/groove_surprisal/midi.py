"""Read drum parts from General MIDI files into the common grid.

Layers follow the convention of the Drum Groove Corpora (Hosken et al. 2021), which the
rated patterns also use: bass drum, snare (including side stick), and hi-hat strokes
(closed and open; no pedal, ride or crash).
"""
import mido
import numpy as np

from .data import INSTRUMENTS, STEPS_PER_BAR, STEPS_PER_BEAT

GM_LAYERS = {35: "BD", 36: "BD", 37: "SD", 38: "SD", 40: "SD", 42: "HH", 46: "HH"}
DRUM_CHANNEL = 9


class Unusable(Exception):
    """The file has no drum part we can put on a 4/4 sixteenth-note grid."""


def drum_grid(path, max_off_grid: float = 0.10, tolerance: float = 1 / 6, min_onsets: int = 32,
              any_channel: bool = False) -> np.ndarray:
    """(steps, 3) grid for the whole file, padded to whole bars.

    Rejects files that are not in 4/4 throughout, and files where more than
    `max_off_grid` of the drum onsets lie further than `tolerance` of a 16th note from
    the grid (triplet and shuffle feels, or unquantised recordings with drifting tempo).
    `any_channel` reads drum notes on every channel, for loops exported from a DAW that do
    not use General MIDI channel 10.
    """
    mid = mido.MidiFile(path, clip=True)
    ticks, layers = [], []
    for track in mid.tracks:
        now = 0
        for msg in track:
            now += msg.time
            if msg.type == "time_signature" and (msg.numerator, msg.denominator) != (4, 4):
                raise Unusable("not 4/4")
            if msg.type == "note_on" and msg.velocity > 0 and (any_channel or msg.channel == DRUM_CHANNEL):
                layer = GM_LAYERS.get(msg.note)
                if layer is not None:
                    ticks.append(now)
                    layers.append(INSTRUMENTS.index(layer))
    if len(ticks) < max(min_onsets, 1):
        raise Unusable("no drum part")
    position = np.asarray(ticks) / (mid.ticks_per_beat / STEPS_PER_BEAT)
    step = np.rint(position).astype(int)
    if np.mean(np.abs(position - step) > tolerance) > max_off_grid:
        raise Unusable("off grid")
    n_steps = (step.max() // STEPS_PER_BAR + 1) * STEPS_PER_BAR
    grid = np.zeros((n_steps, len(INSTRUMENTS)), dtype=np.uint8)
    grid[step, np.asarray(layers)] = 1
    return grid


def segments(grid: np.ndarray, min_bars: int = 4, max_silent_bars: int = 1) -> list[np.ndarray]:
    """Split a song at stretches where the drums rest for more than `max_silent_bars`,
    so that silence does not dominate the training data. Short segments are dropped."""
    bars = grid.reshape(-1, STEPS_PER_BAR, grid.shape[1])
    active = bars.any(axis=(1, 2))
    out, start, silent = [], None, 0
    for i, on in enumerate(list(active) + [False] * (max_silent_bars + 1)):
        if on:
            start = i if start is None else start
            silent = 0
        elif start is not None:
            silent += 1
            if silent > max_silent_bars:
                end = i - silent + 1
                if end - start >= min_bars:
                    out.append(bars[start:end].reshape(-1, grid.shape[1]))
                start, silent = None, 0
    return out
