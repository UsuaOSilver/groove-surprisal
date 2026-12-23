import numpy as np
import pandas as pd
import pytest

from groove_surprisal import features as F
from groove_surprisal import ngram as N
from groove_surprisal.paths import PROCESSED


def pattern(bd, sd, hh, bars=1):
    grid = np.zeros((16, 3), dtype=np.uint8)
    for col, steps in enumerate((bd, sd, hh)):
        grid[list(steps), col] = 1
    return np.tile(grid, (bars, 1))


ROCK = dict(bd=[0, 8], sd=[4, 12], hh=range(0, 16, 2))


def test_density():
    assert F.event_density(pattern(**ROCK)) == 12 / 16


def test_syncopation_hand_worked():
    # one bar plus the next downbeat: only the snare on beat 4 is answered by a stronger
    # position (the downbeat, bass drum): 0 - (-1) + 1 = 2
    grid = np.vstack([pattern(**ROCK), pattern(**ROCK)[:1]])
    assert F.syncopation_witek(grid) == 2
    # add a bass drum on the "and" of 3 (step 10): answered by the snare on beat 4,
    # -1 - (-2) + 2 = 3
    grid[10, 0] = 1
    assert F.syncopation_witek(grid) == 5


def test_syncopation_matches_published():
    path = PROCESSED / "stimuli40.csv"
    if not path.exists():
        pytest.skip("processed data not built")
    grids = np.load(PROCESSED / "grids_stimuli40.npz")
    published = pd.read_csv(path).set_index("Track").SyncopationIndex
    ours = pd.Series({t: F.syncopation_witek(grids[t]) for t in published.index})
    assert np.corrcoef(ours, published)[0, 1] > 0.97
    assert (ours == published).sum() >= 30


def test_symbols_roundtrip():
    grid = pattern(**ROCK)
    sym = N.to_symbols(grid)
    assert sym[0] == 0b101 and sym[4] == 0b110 and sym[1] == 0
    assert (N._BITS[sym] == grid).all()


def test_distributions_are_normalised_and_learn_repetition():
    train = [pattern(**ROCK, bars=8)] * 5
    model = N.NGramModel(order=8).fit(train)
    dist = model.distributions(pattern(**ROCK, bars=2))
    assert np.allclose(dist.sum(axis=1), 1)
    familiar = N.surprisal(dist, pattern(**ROCK, bars=2)).mean()
    odd = pattern(bd=[1, 7, 11], sd=[3, 14], hh=[5], bars=2)
    assert familiar < 0.5 < N.surprisal(model.distributions(odd), odd).mean()


def test_online_model_adapts_within_pattern():
    odd = pattern(bd=[1, 7, 11], sd=[3, 14], hh=[5], bars=4)
    s = N.surprisal(N.NGramModel(order=8).distributions(odd, online=True), odd)
    assert s[48:].mean() < s[:16].mean()


def test_instrument_surprisal_and_combine():
    grid = pattern(**ROCK, bars=2)
    model = N.NGramModel(order=4).fit([grid] * 3)
    ltm = model.distributions(grid)
    stm = N.NGramModel(order=4).distributions(grid, online=True)
    assert N.instrument_surprisal(ltm, grid).shape == grid.shape
    mix = N.combine(ltm, stm)
    assert np.allclose(mix.sum(axis=1), 1)


def test_midi_segments_split_on_silence():
    from groove_surprisal import midi
    bar, rest = pattern(**ROCK), np.zeros((16, 3), dtype=np.uint8)
    song = np.vstack([bar] * 5 + [rest] * 3 + [bar] * 2 + [rest] + [bar] * 4)
    segs = midi.segments(song)
    assert [len(s) // 16 for s in segs] == [5, 7]  # a single silent bar does not split


def test_midi_drum_grid(tmp_path):
    import mido
    from groove_surprisal import midi
    mid = mido.MidiFile(ticks_per_beat=480)
    track = mido.MidiTrack()
    mid.tracks.append(track)
    for bar in range(4):
        for beat, note in enumerate((36, 38, 36, 38)):
            track.append(mido.Message("note_on", channel=9, note=note, velocity=100, time=0))
            track.append(mido.Message("note_on", channel=9, note=42, velocity=80, time=0))
            track.append(mido.Message("note_on", channel=9, note=42, velocity=80, time=240))
            track.append(mido.Message("note_on", channel=9, note=51, velocity=80, time=240))  # ride: ignored
    path = tmp_path / "rock.mid"
    mid.save(path)
    grid = midi.drum_grid(path)
    assert grid.shape == (64, 3)
    assert (grid == pattern(**ROCK, bars=4)).all()
