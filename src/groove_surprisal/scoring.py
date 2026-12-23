"""Pattern-level scores: hand-crafted descriptors and mean surprisal under each model."""
import numpy as np
import pandas as pd

from . import features as F
from . import ngram as N
from .paths import PROCESSED, ROOT

# transformer checkpoints, by training corpus (see scripts/train_neural.py)
NEURAL_PATHS = {"S_nn_small": ROOT / "models" / "drum_lm_small.pt", "S_nn_large": ROOT / "models" / "drum_lm_large.pt"}


def load_grids(name: str) -> dict[str, np.ndarray]:
    return dict(np.load(PROCESSED / f"grids_{name}.npz"))


def training_grids() -> list[np.ndarray]:
    """Groove MIDI and Loop Loft. The Lucerne patterns are never used for training."""
    return list(load_grids("magenta").values()) + list(load_grids("loop").values())


class Scorer:
    """Fits the n-gram models once and scores any number of patterns.

    Columns: density, syncopation (ours), S_pos (metric position only), S_ltm (corpus
    n-gram), S_stm (n-gram learned within the pattern), S_both (the two combined) and,
    for each trained transformer found in models/, S_nn_small and S_nn_large.
    """

    def __init__(self, use_neural: bool = True):
        train = training_grids()
        self.position_only = N.NGramModel(order=0).fit(train)
        self.ltm = N.NGramModel(order=8, alpha=30).fit(train)
        self.neural = {}
        if use_neural:
            from .neural import DrumLM
            self.neural = {name: DrumLM.load(path) for name, path in NEURAL_PATHS.items() if path.exists()}

    def score(self, grid: np.ndarray) -> dict:
        d_ltm = self.ltm.distributions(grid)
        d_stm = N.NGramModel(order=4, alpha=3).distributions(grid, online=True)
        out = {
            "density": F.event_density(grid),
            "syncopation": F.syncopation_witek(grid) / (grid.shape[0] / 16),  # per bar
            "S_pos": N.surprisal(self.position_only.distributions(grid), grid).mean(),
            "S_ltm": N.surprisal(d_ltm, grid).mean(),
            "S_stm": N.surprisal(d_stm, grid).mean(),
            "S_both": N.surprisal(N.combine(d_ltm, d_stm), grid).mean(),
        }
        for name, model in self.neural.items():
            out[name] = N.surprisal(model.distributions(grid), grid).mean()
        return out

    def score_all(self, grids: dict[str, np.ndarray]) -> pd.DataFrame:
        return pd.DataFrame({name: self.score(g) for name, g in grids.items()}).T
