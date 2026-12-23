"""Small causal transformer over drum grids.

Same symbol alphabet as the n-gram model (8 onset combinations per 16th-note step). The
input at step t is the previous symbol and the metric position of t; the output is a
distribution over the symbol at t. Because the whole pattern so far is in context, the
model covers both what is typical in the corpus and what the pattern itself has
established (the long-term and short-term models of the n-gram approach in one).
"""
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import STEPS_PER_BAR
from .ngram import N_SYMBOLS, to_symbols

BOS = N_SYMBOLS  # start-of-pattern token
PAD = -100


@dataclass
class Config:
    d_model: int = 128
    n_layers: int = 4
    n_heads: int = 4
    dropout: float = 0.1
    max_len: int = 256


class DrumLM(nn.Module):
    def __init__(self, cfg: Config = Config()):
        super().__init__()
        self.cfg = cfg
        self.symbol = nn.Embedding(N_SYMBOLS + 1, cfg.d_model)
        self.metric = nn.Embedding(STEPS_PER_BAR, cfg.d_model)
        self.index = nn.Embedding(cfg.max_len, cfg.d_model)
        layer = nn.TransformerEncoderLayer(
            cfg.d_model, cfg.n_heads, 4 * cfg.d_model, cfg.dropout, batch_first=True, norm_first=True
        )
        self.body = nn.TransformerEncoder(layer, cfg.n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, N_SYMBOLS)

    def forward(self, symbols: torch.Tensor) -> torch.Tensor:
        """symbols: (batch, steps) int64 in 0..7, starting on a downbeat. Returns logits."""
        b, t = symbols.shape
        prev = torch.cat([torch.full((b, 1), BOS, dtype=torch.long, device=symbols.device), symbols[:, :-1]], dim=1)
        steps = torch.arange(t, device=symbols.device)
        x = self.symbol(prev.clamp(min=0)) + self.metric(steps % STEPS_PER_BAR) + self.index(steps)
        causal = torch.triu(torch.ones(t, t, dtype=torch.bool, device=symbols.device), diagonal=1)
        return self.head(self.norm(self.body(x, mask=causal)))

    @torch.no_grad()
    def distributions(self, grid: np.ndarray) -> np.ndarray:
        """(steps, 8) predictive distributions for one pattern, as in NGramModel."""
        self.eval()
        sym = torch.from_numpy(to_symbols(grid).astype(np.int64))[None, : self.cfg.max_len]
        return F.softmax(self(sym)[0], dim=-1).double().numpy()

    def save(self, path) -> None:
        torch.save({"config": asdict(self.cfg), "state": self.state_dict()}, path)

    @classmethod
    def load(cls, path) -> "DrumLM":
        blob = torch.load(path, map_location="cpu")
        model = cls(Config(**blob["config"]))
        model.load_state_dict(blob["state"])
        return model.eval()


def _batch(tracks: list[np.ndarray], batch_size: int, length: int, rng: np.random.Generator) -> torch.Tensor:
    """Random crops starting on bar lines; tracks are drawn in proportion to their length.
    Short crops are padded with PAD, which the loss ignores."""
    weights = np.array([len(t) for t in tracks], dtype=float)
    picks = rng.choice(len(tracks), size=batch_size, p=weights / weights.sum())
    out = np.full((batch_size, length), PAD, dtype=np.int64)
    for row, i in enumerate(picks):
        track = tracks[i]
        start = STEPS_PER_BAR * rng.integers(0, max(1, (len(track) - 1) // STEPS_PER_BAR))
        crop = track[start: start + length]
        out[row, : len(crop)] = crop
    return torch.from_numpy(out)


def mean_bits(model: DrumLM, grids: list[np.ndarray]) -> float:
    """Mean surprisal in bits per step over a list of patterns."""
    total, n = 0.0, 0
    for g in grids:
        sym = to_symbols(g)[: model.cfg.max_len]
        p = model.distributions(g)[np.arange(len(sym)), sym]
        total += -np.log2(p).sum()
        n += len(sym)
    return total / n


def train(grids: list[np.ndarray], cfg: Config = Config(), steps: int = 3000, batch_size: int = 64,
          length: int = 128, lr: float = 1e-3, seed: int = 0, valid: list[np.ndarray] | None = None,
          log_every: int = 250, log=print) -> DrumLM:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tracks = [to_symbols(g).astype(np.int64) for g in grids]
    model = DrumLM(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    for step in range(1, steps + 1):
        model.train()
        batch = _batch(tracks, batch_size, length, rng)
        logits = model(batch)
        loss = F.cross_entropy(logits.reshape(-1, N_SYMBOLS), batch.reshape(-1), ignore_index=PAD)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % log_every == 0 or step == steps:
            msg = f"step {step:5d} train {loss.item() / np.log(2):.3f} bits"
            if valid is not None:
                msg += f" | held-out {mean_bits(model, valid):.3f} bits"
            log(msg)
    return model.eval()
