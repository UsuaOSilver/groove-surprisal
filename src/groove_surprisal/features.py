"""Hand-crafted rhythm descriptors used as baselines."""
import numpy as np

from .data import STEPS_PER_BAR

BD, SD, HH = 0, 1, 2

# Metric weights of Witek et al. (2014, Text S2): downbeat 0, other quarter notes -1,
# off-beat eighths -2, sixteenths -3.
METRIC_WEIGHTS = np.array([0, -3, -2, -3, -1, -3, -2, -3, -1, -3, -2, -3, -1, -3, -2, -3])


def event_density(grid: np.ndarray) -> float:
    """Mean number of onsets per 16th-note step, summed over instruments."""
    return float(grid.sum() / grid.shape[0])


def syncopation_witek(grid: np.ndarray) -> int:
    """Index of polyphonic syncopation after Witek et al. (2014).

    A bass-drum or snare onset N is syncopated when the same instrument is silent from N
    up to and including the next metrically stronger position. The instance scores the
    metric-weight difference plus an instrumental weight: 2 for a bass drum answered by
    the snare, 1 for a snare answered by the bass drum, 5 when neither drum plays there.

    The published supplement leaves some cases open, so this is one reading of it. On the
    40 patterns of Senn et al. (2023) it correlates r = .98 with the published values
    (see tests). Analyses of rated patterns use the published values where they exist.
    """
    n_steps = grid.shape[0]
    weight = METRIC_WEIGHTS[np.arange(n_steps) % STEPS_PER_BAR]
    total = 0
    for t in range(n_steps):
        stronger = np.nonzero(weight[t + 1:] > weight[t])[0]
        if stronger.size == 0:
            continue
        u = t + 1 + int(stronger[0])
        for drum, other, instrumental in ((BD, SD, 2), (SD, BD, 1)):
            if grid[t, drum] and not grid[t + 1: u + 1, drum].any():
                total += int(weight[u] - weight[t]) + (instrumental if grid[u, other] else 5)
    return total
