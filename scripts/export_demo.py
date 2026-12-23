"""Export what the browser demo needs into demo/:

  drum_lm.b64.txt float32 weights of the large-corpus transformer, concatenated, base64
                  (artifact hosting serves text, not raw binary)
  demo_data.json  weight manifest (name, shape, offset), preset patterns, and a test vector
                  (PyTorch log-probabilities) to check the JavaScript forward pass.

The Lucerne Groove Library declares no licence, so none of its patterns are exported.
"""
import base64
import json

import numpy as np
import torch

from groove_surprisal import ngram as N
from groove_surprisal.neural import DrumLM
from groove_surprisal.paths import ROOT
from groove_surprisal.scoring import NEURAL_PATHS

OUT = ROOT / "demo"


def main():
    model = DrumLM.load(NEURAL_PATHS["S_nn_large"])
    state = model.state_dict()
    manifest, chunks, offset = [], [], 0
    for name, t in state.items():
        a = t.detach().float().numpy().ravel()
        manifest.append({"name": name, "shape": list(t.shape), "offset": offset})
        chunks.append(a)
        offset += a.size
    blob = np.concatenate(chunks).astype("<f4").tobytes()
    (OUT / "drum_lm.b64.txt").write_text(base64.b64encode(blob).decode())

    presets = [
        {"name": "Rock beat", "rows": ["1000000010000000" * 2, "0000100000001000" * 2, "1010101010101010" * 2]},
        {"name": "Four on the floor", "rows": ["1000100010001000" * 2, "0000100000001000" * 2, "0010001000100010" * 2]},
        {"name": "Funk (syncopated)", "rows": ["1000001000100100" * 2, "0000100101001000" * 2, "1111111111111111" * 2]},
    ]

    # the funk preset looped to eight bars
    test_grid = np.array([[int(c) for c in row] for row in presets[2]["rows"]], dtype=np.uint8).T
    test_grid = np.tile(test_grid, (4, 1))
    with torch.no_grad():
        logp = torch.log_softmax(model(torch.from_numpy(N.to_symbols(test_grid).astype(np.int64))[None])[0], -1)
    test = {"rows": ["".join(str(int(v)) for v in test_grid[:, k]) for k in range(3)],
            "logp": np.round(logp.numpy(), 5).tolist()}

    json.dump({"config": model.cfg.__dict__, "weights": manifest,
               "presets": presets, "test": test}, open(OUT / "demo_data.json", "w"), separators=(",", ":"))
    print(f"{offset:,} weights; wrote {OUT}")


if __name__ == "__main__":
    main()
