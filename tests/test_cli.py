import json

import mido
import pytest

from groove_surprisal import cli
from groove_surprisal.scoring import NEURAL_PATHS

pytestmark = pytest.mark.skipif(not NEURAL_PATHS["S_nn_large"].exists(), reason="trained model not present")


def write_loop(path, channel=9):
    mid = mido.MidiFile(ticks_per_beat=480)
    track = mido.MidiTrack()
    mid.tracks.append(track)
    events = sorted([(s * 120, 36) for s in (0, 8)] + [(s * 120, 38) for s in (4, 12)]
                    + [(s * 120, 42) for s in range(0, 16, 2)])
    now = 0
    for tick, note in events:
        track.append(mido.Message("note_on", channel=channel, note=note, velocity=100, time=tick - now))
        now = tick
    mid.save(path)


def test_cli_scores_one_bar_loop(tmp_path, capsys):
    loop = tmp_path / "rock.mid"
    write_loop(loop)
    assert cli.main([str(loop), "--json", "--heatmap", str(tmp_path / "h.png")]) == 0
    r = json.loads(capsys.readouterr().out)[str(loop)]
    assert r["bars"] == 8                      # repeated to the length of the rated patterns
    assert r["density"] == pytest.approx(12 / 16)
    assert 0 < r["surprisal_bits_per_step"] < 0.5  # a plain rock beat is highly predictable
    assert (tmp_path / "h.png").exists()


def test_cli_reports_unreadable(tmp_path, capsys):
    loop = tmp_path / "daw.mid"
    write_loop(loop, channel=0)
    assert cli.main([str(loop)]) == 1
    assert "--any-channel" in capsys.readouterr().err
    assert cli.main([str(loop), "--any-channel", "--json"]) == 0
