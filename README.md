# groove-surprisal

Generative drum models as listener models of groove. A transformer learns drum "syntax" from up to 640,000 bars of drums, and a variable-order Markov model from 17,500. Their surprisal is then tested against listener ratings of real drum patterns.

**Finding (working paper, [docs/writeup.md](docs/writeup.md)).** On 387 rated patterns from the Lucerne Groove Library, surprisal adds 14–17% explained variance in perceived *regularity* beyond tempo, density and syncopation. Its smaller effect on the urge to move (−0.14 SD) runs through regularity. Surprisal does not raise perceived interest, and there is no inverted U on these patterns. On 247 older drum-only patterns, surprisal adds nothing beyond syncopation.

![Added R² by outcome and model](figures/fig1_delta_r2.png)

## Use the tool
```
python -m venv .venv && source .venv/bin/activate
pip install -e .
groove-surprisal loop.mid                       # summary
groove-surprisal loop.mid --heatmap loop.png    # per-step heatmap
groove-surprisal *.mid --json                   # machine-readable
```
Input: a 4/4 MIDI drum loop with General MIDI notes (kick 35/36, snare 37/38/40, hi-hat 42/46). Add `--any-channel` if the drums are not on channel 10. Output: surprisal overall, on the first pass and per instrument; the Witek syncopation index; density; and the closest rated patterns with their ratings. Short loops are repeated to 8 bars to match the rated excerpts. The tool needs `models/drum_lm_large.pt`, and needs `data/processed/scores_lgl.csv` for the comparison with rated patterns.

The browser demo (`demo/index.html`, built by `scripts/export_demo.py`) runs the same transformer in plain JavaScript: program a two-bar pattern and see per-step surprisal live.

## Reproduce
```
python scripts/download_data.py      # Zenodo, OSF and Lakh MIDI into data/raw (about 300 MB)
python scripts/build_tables.py       # grids and rating tables into data/processed
python scripts/build_lakh.py         # Lakh drum grids, rated songs removed
python scripts/train_neural.py --corpus small --validate
python scripts/train_neural.py --corpus large    # about 1 h on CPU
python scripts/run_analysis.py       # stimulus-level tests -> data/processed/results.csv
python scripts/run_individual.py     # rating-level models and mediation
python scripts/run_matthews.py       # exploratory comparison on Matthews et al. 2026
python scripts/make_figures.py       # figures/
python scripts/export_demo.py        # demo/ weights and data
pytest
```

## Layout
- `src/groove_surprisal/`: data loading (`data`, `rda`, `midi`), descriptors (`features`), models (`ngram`, `neural`), scoring and CLI
- `scripts/`: pipeline steps above
- `tests/`: checks against published onset matrices and syncopation values, model sanity checks, CLI
- `docs/plan.md`: research plan, novelty evidence, hypotheses, results log; `docs/writeup.md`: working paper
- `figures/`, `demo/`, `models/`

## Data and licences
Ratings and onset data: Senn et al. 2018, 2023, 2024 (Zenodo, CC BY 4.0); Drum Groove Corpora (OSF 3sejt, CC BY 4.0); Lakh MIDI (CC BY 4.0). The Lucerne Groove Library (OSF sfwcg) and Matthews et al. 2026 (OSF qjn6y) declare no licence: they are downloaded by the script and analysed, but not redistributed here. The demo contains only the model and hand-written example patterns.
