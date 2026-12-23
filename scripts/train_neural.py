"""Train the drum transformer. The rated Lucerne patterns are never used for training.

  --corpus small   Groove MIDI + Loop Loft (Drum Groove Corpora), about 17,500 bars
  --corpus large   the above plus the Lakh clean subset, about 640,000 bars
  --validate       (small only) hold out drummers H, I and Waronker and report bits per
                   step on them, next to the n-gram baselines; nothing is saved

During a normal run the log also shows bits per step on the Lucerne patterns. This uses
no ratings; it only tells us how well the model predicts the kind of pattern it will score.
Saves models/drum_lm_<corpus>.pt (with a seed suffix for seeds other than 0).
"""
import argparse

import numpy as np

from groove_surprisal import neural
from groove_surprisal import ngram as N
from groove_surprisal.paths import PROCESSED, ROOT

HELD_OUT = {"H", "I", "Waronker"}


def load(name: str) -> dict:
    return dict(np.load(PROCESSED / f"grids_{name}.npz"))


def ngram_baseline(train: list, valid: list, log) -> None:
    """Bits per step of the Markov models on the held-out drummers."""
    ltm = N.NGramModel(order=8, alpha=30).fit(train)
    corpus, combined = [], []
    for g in valid:
        d_ltm = ltm.distributions(g)
        d_stm = N.NGramModel(order=4, alpha=3).distributions(g, online=True)
        corpus.append(N.surprisal(d_ltm, g))
        combined.append(N.surprisal(N.combine(d_ltm, d_stm), g))
    log(f"held-out n-gram: corpus {np.concatenate(corpus).mean():.3f} bits, "
        f"combined {np.concatenate(combined).mean():.3f} bits")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", choices=["small", "large"], default="small")
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    log = lambda m: print(m, flush=True)

    tracks = {**load("magenta"), **load("loop")}
    if args.validate:
        drummer = lambda t: t.split("_")[0]
        train = [g for t, g in tracks.items() if drummer(t) not in HELD_OUT]
        valid = [g[:128] for t, g in tracks.items() if drummer(t) in HELD_OUT]
        ngram_baseline(train, valid, log)
        neural.train(train, steps=args.steps, seed=args.seed, valid=valid, log=log)
        return
    if args.corpus == "large":
        tracks.update(load("lakh"))
    lucerne = [g[:128] for g in load("lucerne").values()]
    print(f"{len(tracks)} tracks, {sum(len(g) for g in tracks.values()) // 16} bars", flush=True)
    model = neural.train(list(tracks.values()), steps=args.steps, seed=args.seed, valid=lucerne,
                         log_every=500, log=log)
    suffix = "" if args.seed == 0 else f"_seed{args.seed}"
    out = ROOT / "models" / f"drum_lm_{args.corpus}{suffix}.pt"
    model.save(out)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
