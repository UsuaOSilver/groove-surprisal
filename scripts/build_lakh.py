"""Build a drum corpus from the Lakh MIDI "clean" subset (Raffel 2016, CC BY 4.0):
pop and rock songs named by artist and title.

One version per song is kept. Songs that the rated patterns were transcribed from are
left out (matched on artist and title), so the model is never trained on a rated pattern.
Writes data/processed/grids_lakh.npz (one entry per song segment) and lakh_index.csv.
"""
import re
from multiprocessing import Pool

import numpy as np
import pandas as pd

from groove_surprisal import midi
from groove_surprisal.paths import PROCESSED, RAW

ROOT = RAW / "lakh" / "clean_midi"


def norm(text: str) -> str:
    text = re.sub(r"\(.*?\)|\[.*?\]", "", str(text).lower())
    text = re.sub(r"^the\s+", "", text.strip())
    return re.sub(r"[^a-z0-9]", "", text)


def song_key(path) -> tuple[str, str]:
    title = re.sub(r"\.\d+$", "", path.stem)  # "Song.1.mid" is another version of "Song.mid"
    return norm(path.parent.name), norm(title)


def read(path):
    try:
        return path, midi.segments(midi.drum_grid(path)), "ok"
    except midi.Unusable as why:
        return path, [], str(why)
    except Exception:
        return path, [], "unreadable"


def main() -> None:
    rated = pd.read_csv(RAW / "lgl" / "stimuli.csv")
    rated_songs = {(norm(b), norm(t)) for b, t in zip(rated.Band, rated.Title)}
    rated_titles_by_artist = {}
    for artist, title in rated_songs:
        rated_titles_by_artist.setdefault(artist, set()).add(title)

    by_song: dict = {}
    for path in sorted(ROOT.glob("*/*.mid")):
        by_song.setdefault(song_key(path), []).append(path)
    excluded = [k for k in by_song if k in rated_songs]
    print(f"{len(by_song)} songs, {sum(map(len, by_song.values()))} files; "
          f"{len(excluded)} songs excluded because a rated pattern comes from them")

    grids, index, reasons = {}, [], {}
    todo = {k: v for k, v in by_song.items() if k not in rated_songs}
    with Pool(6) as pool:
        # try the first version of every song; fall back to later versions only if needed
        pending = {k: list(v) for k, v in todo.items()}
        while pending:
            batch = {paths.pop(0): k for k, paths in pending.items()}
            for path, segs, status in pool.imap_unordered(read, list(batch), chunksize=16):
                key = batch[path]
                if segs:
                    for i, seg in enumerate(segs):
                        name = f"{key[0]}/{key[1]}/{i}"
                        grids[name] = seg
                        index.append({"segment": name, "artist": path.parent.name, "file": path.name,
                                      "bars": len(seg) // 16})
                    pending.pop(key)
                else:
                    reasons[key] = status
                    if not pending[key]:
                        pending.pop(key)
    used = {s["segment"].rsplit("/", 1)[0] for s in index}
    failed = pd.Series([r for k, r in reasons.items() if "/".join(k) not in used]).value_counts().to_dict()
    np.savez_compressed(PROCESSED / "grids_lakh.npz", **grids)
    pd.DataFrame(index).to_csv(PROCESSED / "lakh_index.csv", index=False)
    print(f"kept {len(used)} songs, {len(grids)} segments, {sum(len(g) for g in grids.values()) // 16} bars")
    print(f"songs not usable: {failed}")


if __name__ == "__main__":
    main()
