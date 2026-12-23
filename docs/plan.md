# Plan: Generative drum models as listener models of groove

*16 Nov 2026, results updated Dec 2026.*

## 1. Research question
Does the surprisal of a drum model **learned from a corpus** explain how much real, multi-instrument drum patterns make people want to move, where syncopation and complexity measures fail?

Short form: is groove in real drum patterns about *idiomaticity* (how well a pattern fits what an enculturated listener expects) rather than *complexity*?

## 2. Why this is open (evidence)
| Source | What it shows | What it leaves open |
|---|---|---|
| Matthews, Vuust & Cannon 2026, *Ann. NY Acad. Sci.* doi:10.1111/nyas.70129 | Surprisal-based measure explains urge to move beyond syncopation | Hand-specified metrical templates, single onset stream, five-onset rhythms. Authors list real polyphonic rhythms and corpus-learned priors as untested |
| Senn et al. 2018, *PLOS ONE* doi:10.1371/journal.pone.0199604 | Syncopation explains 15% of variance in mean groove over 248 real drum patterns, 1% of individual ratings | What does explain the stimulus-level variance |
| Senn et al. 2024, *PLOS ONE* doi:10.1371/journal.pone.0311877 | No inverted U on 40 real patterns; complexity lowers regularity and raises interest, and the two cancel | Authors propose idiomaticity matters and call for deriving drum "syntax" from large corpora |
| Senn 2023, *Heliyon* doi:10.1016/j.heliyon.2023.e15199 | Corpus-prior surprisal predicts perceived *complexity*, R² = .852 | Never tested against groove; position-frequency prior only, no sequence model |
| Marmoret, Farrugia & Stupacher 2026, arXiv:2603.27237 | Audio embeddings predict groove, best R² = 0.54 | No surprisal or predictive-processing measure; not interpretable |
| Williams, Wu, McWalter, Huang & McDermott (MIT), SMPC 2026 abstract | Generative transformer as a model of human music perception | Tested on pitch tasks (probe tone, melodic tendencies), not rhythm or groove |
| Asthagiri & Loui (Northeastern), SMPC 2026 abstract | MusicGen surprisal tracks EEG during listening | Neural alignment, not groove ratings |

Novelty checks run on 16 Nov 2026: about a dozen targeted web searches, plus a full-text search of the SMPC 2026 abstract book (31 mentions of groove, none paired with a learned surprisal model). No paper found that tests corpus-learned surprisal against groove ratings. This is absence of evidence only.

## 3. Hypotheses
- **H1 (replication):** syncopation and event density are weak predictors of mean groove (Senn 2018), and complexity shows no inverted U (Senn 2024).
- **H2 (main):** learned surprisal predicts mean groove beyond syncopation, density and zero-order controls, in the 248-pattern set, and the effect replicates in the 40-pattern study (different participants and rating scale; the 40 patterns are a subset of the 248, so this is not an independent stimulus sample).
- **H3 (shape):** the relation is monotonic negative (idiomaticity account) rather than an inverted U (sweet-spot account).
- **H4 (mechanism):** in the 40-pattern data, surprisal lowers perceived regularity and raises perceived interest, the two opposing pathways of Senn 2024.
- **H5 (head-to-head):** a learned prior matches or beats the hand-specified bayesPLUMM prior on Matthews et al.'s own 60 rhythms.
- **H6 (stretch):** surprisal under genre-specific models interacts with each listener's genre preferences.

A null on H2 is reportable: "even a learned prior does not rescue stimulus-driven accounts of groove in real drum patterns."

## 4. Data (all downloaded and opened 16 Nov 2026)
| Source | Contents | Licence |
|---|---|---|
| Zenodo 10.5281/zenodo.1215350 | 8,329 individual groove ratings, 248 patterns (247 have onsets in the corpus; `GadS_7` does not). Rda file read by `groove_surprisal.rda` | CC BY 4.0 |
| Zenodo 10.5281/zenodo.11102731 | 1,743 ratings, 179 people, 39 of the 40 patterns (stimulus 28, GroD_5, has no rows): urge to move, pleasure, regularity, interest, energy, 21 genre preferences | CC BY 4.0 |
| Zenodo 10.5281/zenodo.10728042 | Event lists for the 40 patterns (instrument, beat position, dynamics, microtiming), published syncopation indices | CC BY 4.0 |
| Zenodo 10.5281/zenodo.7520032 | Senn 2023 onset matrices (65 × 3 × 40), corpus prior, R script | CC BY 4.0 |
| OSF osf.io/3sejt | Onset tables: Lucerne (28,822 onsets), Groove MIDI (217,009), Loop Loft (41,497); bass drum, snare, hi-hat (the third layer is hi-hat only: no ride or crash) | CC BY 4.0 |
| OSF osf.io/qjn6y | Matthews et al. ratings and 60 generated rhythms | None declared: analyse and cite, ask before redistributing |
| github.com/flepid/bayesPLUMM | Active-inference model code | None declared: run for comparison, do not redistribute |
| OSF osf.io/sfwcg (Bechtold et al. 2026, doi:10.3758/s13428-026-02989-z) | Lucerne Groove Library: 444 drum-and-bass patterns (250 from the older library, 194 new), 9,170 ratings by 917 people: urge to move, pleasure, regularity, interest, energy; drum and bass events | None declared on the repository; article CC BY 4.0 |
| Lakh MIDI "clean" subset (Raffel 2016) | Training corpus: 6,291 usable pop and rock songs, 624,000 bars of drums, after removing the 134 songs the rated patterns come from | CC BY 4.0 |

## 5. Method
1. **Representation:** 16th-note grid × 3 instruments (bass drum, snare, cymbals), matching Senn 2023.
2. **Baselines:** Witek syncopation index (Hoesl & Senn formalisation), revised index, event density, Senn 2023 surprisal, bayesPLUMM delta surprisal.
3. **Learned models:** (A) position-aware n-gram / variable-order Markov; (B) small autoregressive transformer over the grid. Per-step, per-instrument surprisal; pattern score = mean surprisal.
4. **Leakage rule:** the rated patterns come from the Lucerne library, so models train on Groove MIDI and Loop Loft only. Lucerne is used for evaluation only.
5. **Zero-order controls:** density and per-position base rates enter every regression, because a reanalysis of Cheung et al. 2019 found zero-order features explained more than contextual surprisal (Galik, SMPC 2026).
6. **Statistics:** stimulus-level means first (linear vs. quadratic, AIC/BIC, cross-validated R²); then mixed-effects models with participant and stimulus as random effects; mediation for H4.

## 6. Tool
`groove-surprisal`: a pip package and web demo. Input a MIDI drum loop; output a per-step, per-instrument surprisal heatmap, syncopation indices, and where the loop sits among the rated patterns. Existing toolboxes (GrooveToolbox, rhythmtoolbox) offer syncopation and density, not learned surprisal.

## 7. Risks
- Stimulus properties explain little groove variance; effects may be small.
- 40 and 248 stimuli limit power, especially for quadratic terms and H6.
- Training corpus (e-kit performances, commercial loops) differs in style from the rated patterns; report sensitivity.
- Three-instrument grid drops timbre, dynamics and microtiming.

## 8. Results so far (17 Nov 2026)
Reproduce with `scripts/download_data.py`, `build_tables.py`, `build_lakh.py`, `train_neural.py --corpus small|large`, then `run_analysis.py`, `run_individual.py`, `run_matthews.py`.

**Models.** Transformer trained on Groove MIDI + Loop Loft (17,500 bars) or plus Lakh clean (642,000 bars; 134 songs that rated patterns come from removed). Bits per 16th step on the Lucerne patterns (never trained on): position-only 2.0, n-gram 1.4, transformer small 0.65, large 0.56. Better prediction did not improve the fit to ratings.

**Lucerne Groove Library, 387 on-grid patterns** (controls: log tempo, density, syncopation):
- Regularity: surprisal r = -0.47 to -0.50, added R² 0.14-0.17; holds with style controls, beyond position-only surprisal (+0.09-0.10), and in old and new patterns separately.
- Urge to move: added R² 0.014-0.017 (p < .005); rating level with participant fixed effects and stimulus-clustered SEs, b = -0.14 SD [-0.20, -0.08]. Significant in the 157 new patterns, not in the 230 older ones; context adds little beyond position-only surprisal (p = .06).
- Interest: no effect.
- Mediation: the total effect of surprisal on urge to move (-0.096) runs through lower perceived regularity (-0.065 [-0.095, -0.040]); via interest -0.023 [-0.062, +0.014]; direct -0.008. No quadratic term significant for either transformer, and none in the inverted-U direction for the other measures.

**Senn et al. 2018, 247 drum-only patterns:** no linear effect of any surprisal measure beyond syncopation and density; some measures show weak inverted-U curvature (p = .018-.046, uncorrected). The same patterns rated in 2018 (drums only) and 2026 (with bass) correlate only r = 0.16.

**Matthews et al. 2026, 60 rhythms (exploratory, double-time reading because 48 of 60 use 32nd-note positions):** large-model surprisal r = -0.70 with wanting to move, comparable to their syncopation index (-0.71) and stronger than their delta surprisal (+0.51); adds R² 0.11 beyond both (p < .001).

**Status of hypotheses:** H1 supported in the Lucerne data. H2 partly: robust for regularity, small for urge to move in one study, absent in the other. H3 supported in the Lucerne data (monotonic negative, no inverted U). H4 half: the regularity pathway is supported, the interest pathway is not. H5 exploratory support.
