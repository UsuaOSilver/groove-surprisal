"""Variable-order Markov model of drum patterns.

Each 16th-note step is one symbol: the 3-bit combination of bass drum, snare and cymbal
onsets (8 symbols). The model predicts the next symbol from the metric position and up
to `order` preceding symbols, blending orders by Witten-Bell style interpolation:

    P_k(s | ctx_k) = (count(ctx_k, s) + d * P_{k-1}(s)) / (count(ctx_k) + d),
    d = alpha * (number of distinct symbols seen after ctx_k)

The order-0 distribution depends on metric position only. Surprisal is -log2 P.
"""
from collections import defaultdict

import numpy as np

from .data import STEPS_PER_BAR

N_SYMBOLS = 8
_BITS = np.array([[(s >> i) & 1 for i in range(3)] for s in range(N_SYMBOLS)])  # symbol -> onsets


def to_symbols(grid: np.ndarray) -> np.ndarray:
    """(steps, 3) binary grid -> (steps,) symbols in 0..7."""
    return (grid.astype(np.int64) * (1 << np.arange(3))).sum(axis=1).astype(np.uint8)


class NGramModel:
    def __init__(self, order: int = 16, alpha: float = 1.0, beta: float = 1.0):
        self.order, self.alpha, self.beta = order, alpha, beta
        self.counts: dict[bytes, np.ndarray] = defaultdict(lambda: np.zeros(N_SYMBOLS))

    @staticmethod
    def _key(raw: bytes, t: int, k: int) -> bytes:
        # the metric position is part of every context, including the empty one
        return bytes([t % STEPS_PER_BAR]) + raw[t - k: t]

    def update(self, raw: bytes, t: int) -> None:
        """Count the symbol at step t under every available context order."""
        for k in range(min(self.order, t) + 1):
            self.counts[self._key(raw, t, k)][raw[t]] += 1

    def fit(self, grids) -> "NGramModel":
        for grid in grids:
            raw = to_symbols(grid).tobytes()
            for t in range(len(raw)):
                self.update(raw, t)
        return self

    def predict(self, raw: bytes, t: int) -> np.ndarray:
        """Distribution over the 8 symbols at step t given steps before t."""
        p = np.full(N_SYMBOLS, 1.0 / N_SYMBOLS)
        d = self.beta
        for k in range(min(self.order, t) + 1):
            c = self.counts.get(self._key(raw, t, k))
            if c is None:
                break  # longer contexts are unseen too
            p = (c + d * p) / (c.sum() + d)
            d = self.alpha * np.count_nonzero(c)
        return p

    def distributions(self, grid: np.ndarray, online: bool = False) -> np.ndarray:
        """(steps, 8) predictive distributions. With online=True the model also learns
        from the pattern as it unfolds (each step is predicted before it is counted)."""
        raw = to_symbols(grid).tobytes()
        out = np.empty((len(raw), N_SYMBOLS))
        for t in range(len(raw)):
            out[t] = self.predict(raw, t)
            if online:
                self.update(raw, t)
        return out


def surprisal(dist: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Joint surprisal per step, in bits."""
    return -np.log2(dist[np.arange(len(dist)), to_symbols(grid)])


def instrument_surprisal(dist: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """(steps, 3) surprisal of each instrument's onset or rest, from the marginals."""
    p_onset = dist @ _BITS
    p_observed = np.where(grid.astype(bool), p_onset, 1.0 - p_onset)
    return -np.log2(np.clip(p_observed, 1e-12, None))


def combine(ltm: np.ndarray, stm: np.ndarray) -> np.ndarray:
    """Blend long-term and short-term predictions, trusting the lower-entropy one more
    (entropy-weighted geometric mean, as in IDyOM)."""
    def weight(p):
        h = -(p * np.log2(np.clip(p, 1e-12, None))).sum(axis=1, keepdims=True)
        return 1.0 / np.clip(h / np.log2(N_SYMBOLS), 1e-3, None)
    wl, ws = weight(ltm), weight(stm)
    mix = np.exp((wl * np.log(ltm) + ws * np.log(stm)) / (wl + ws))
    return mix / mix.sum(axis=1, keepdims=True)
