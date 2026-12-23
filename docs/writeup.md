# Learned drum surprisal predicts how regular a groove sounds, not how interesting

*Working paper, 17 November 2026, revised 22 December 2026. Code, data pipeline and demo: this repository.*

## Summary
Groove research has long asked whether people move most to rhythms of medium complexity. On real drum patterns, hand-built complexity measures such as syncopation explain little of the urge to move (Senn et al., 2018), and Senn et al. (2024) proposed that what matters is how idiomatic a pattern is, which a model would have to learn from a corpus. I trained a variable-order Markov model on 17,500 bars of drums from Groove MIDI and Loop Loft, and a small transformer on those bars and again with Lakh MIDI added, 642,000 bars in all. None of these sources contains the rated patterns or the songs they come from. I then tested each model's surprisal against listener ratings of 387 drum-and-bass patterns from real recordings (Lucerne Groove Library; 917 listeners, 7,986 ratings). Beyond tempo, density and syncopation, surprisal explained a further 14–17% of the variance in perceived regularity. Its effect on the urge to move was small (−0.14 SD per SD of surprisal) and ran almost entirely through regularity. Surprisal did not raise perceived interest, and no measure showed an inverted U on these patterns. On an older set of 247 drum-only patterns, surprisal predicted nothing beyond syncopation. The result supports a regularity account of learned expectations in groove, rather than a sweet-spot account.

## 1. Background and question
Predictive-processing accounts of groove hold that rhythms of moderate complexity are the most moving: enough prediction error to engage, not so much that the metre breaks down (Witek et al., 2014; Vuust & Witek, 2014). Most tests use a syncopation index over short, artificial patterns. Matthews, Vuust and Cannon (2026) replaced syncopation with surprisal from an active-inference model. That surprisal explained urge to move beyond syncopation, but its metrical templates were hand-specified and its stimuli were five-onset single-stream rhythms. Senn (2023) showed that surprisal under a corpus prior over metric positions predicts perceived *complexity* of real drum patterns (R² = .85). Senn et al. (2024) found no inverted U on 40 real patterns, with complexity lowering regularity and raising interest, and called for drum "syntax" learned from large corpora.

**Question.** Does the surprisal of a drum model learned from a corpus explain how people rate real, multi-instrument drum patterns, beyond syncopation and density? If so, does it act through perceived regularity, perceived interest or both?

A search on 16–17 November 2026 found no published test of corpus-learned surprisal against groove ratings. It covered targeted web searches, the SMPC 2026 abstract book and the citing papers (OpenAlex) of Matthews 2026, Senn 2018, Senn 2023 and Senn 2024.

## 2. Data
| Role | Source | Size |
|---|---|---|
| Ratings A | Lucerne Groove Library (Bechtold et al., 2026; OSF sfwcg) | 387 on-grid drum-and-bass patterns, 917 listeners; urge to move, pleasure, regularity, interest (0–6) |
| Ratings B | Senn et al. 2018 (Zenodo 1215350) | 247 drum-only patterns, 8,329 groove ratings |
| Ratings C (exploratory) | Matthews et al. 2026 (OSF qjn6y) | 60 generated rhythms, mean wanting-to-move ratings |
| Training, small | Groove MIDI and Loop Loft onset tables (OSF 3sejt) | 17,500 bars |
| Training, large | Small set plus Lakh MIDI clean subset (Raffel, 2016) | 642,000 bars from 6,291 songs; the 134 songs the rated patterns come from removed |

All patterns use one representation: a sixteenth-note grid with three layers (bass drum, snare, hi-hat), the convention of the Lucerne drum corpora. The onset tables reproduce the published Senn 2023 onset matrices for 38 of 40 patterns and agree with the Lucerne Groove Library events at 99.9% of shared cells. Of the 444 Lucerne Groove Library patterns, 2 have no bass drum, snare or hi-hat events and 55 have more than 5% of onsets off the grid (triplet or shuffle feels); these were set aside.

## 3. Models and measures
Each step has one of eight symbols (the combination of drums played). Every model predicts the next symbol from the metric position and what came before. Pattern surprisal is the mean of −log₂ P over steps.
- **S_pos:** metric position only, a learned version of the Senn 2023 prior.
- **S_ltm / S_stm / S_both:** variable-order Markov model (order 8, interpolated) trained on the corpus; an online model learned within the pattern (order 4); and the two combined by entropy weighting, as in IDyOM.
- **S_nn:** causal transformer (4 layers, 128 dimensions, 0.83M parameters) trained on the small or large corpus.

Mean surprisal on the Lucerne patterns, in bits per step, was 2.0 (position only), 1.4 (Markov), 0.65 (transformer, small corpus) and 0.56 (large corpus). On drummers held out from training, the small transformer reached 1.10 bits against 1.73 for the corpus Markov model and 1.21 for the combined one. Syncopation is the Witek et al. (2014) polyphonic index. Our implementation correlates r = .98 with the published values, and the 2018 analyses use the published values directly.

## 4. Analysis
Stimulus-level OLS of mean ratings on log tempo, event density and syncopation, then each surprisal measure added (ΔR², F-test), with quadratic terms for the inverted U. Robustness checks: music-style fixed effects; S_pos added to the baseline, to separate sequential context from position frequency; and the 230 patterns from the older library and the 157 new ones analysed separately. At the rating level, OLS on z-scored predictors with participant fixed effects and standard errors clustered by stimulus. Mediation used stimulus means with bootstrap percentile intervals (2,000 resamples). Split-half reliability (Spearman–Brown) of the mean ratings: regularity .80, urge to move .75, pleasure .55, interest .50; 2018 groove .70.

## 5. Results
**Regularity.** Every surprisal measure predicted lower perceived regularity beyond the baseline: ΔR² = .14 for the large transformer, .17 for the small one and .14 for the combined Markov model (all p < 10⁻¹⁵; Figure 1). For the transformers, the effect held with style fixed effects (ΔR² = .11–.14) and in both the older and the new patterns. Sequential context mattered: beyond position-only surprisal, the transformer still added ΔR² = .09–.10. At the rating level, b = −0.31 SD [−0.38, −0.24].

**Urge to move.** Effects were small and negative: ΔR² = .014 (large transformer, p = .004), b = −0.14 SD [−0.20, −0.08] at the rating level. Position-only surprisal did as well (ΔR² = .030), and context added little beyond it (p ≈ .06). The effect appeared in the 157 new patterns (ΔR² = .035) but not in the 230 older ones (ΔR² = .005, p = .17). Pleasure followed the same pattern.

**Interest.** No measure raised interest. The transformer showed no effect (b = −0.05, p = .08), and the corpus Markov model a small *negative* one (b = −0.10, p = .001). This contradicts the second pathway of Senn et al. (2024).

**Mediation.** On stimulus means, the total effect of transformer surprisal on urge to move (−0.096 [−0.160, −0.031]) ran through regularity (−0.065 [−0.095, −0.040]), not through interest (−0.023 [−0.062, +0.014]). The direct effect was −0.008 [−0.061, +0.043].

**Shape.** In the Lucerne data, no quadratic term was significant for either transformer. A few were for the Markov and position-only models, none in the inverted-U direction (Figure 2). In the 2018 data, some measures showed weak inverted-U curvature (p = .018–.046, uncorrected).

**2018 drum-only patterns.** No surprisal measure added to syncopation and density (all ΔR² < .004). The same patterns rated in 2018 (drums alone) and 2026 (drums with bass, other listeners) correlate only r = .16. The two datasets measure the same patterns under quite different conditions.

**Matthews et al. rhythms (exploratory).** 48 of their 60 rhythms use thirty-second-note positions, so we scored them at double time. Large-model surprisal correlated −.70 with wanting to move, similar to their syncopation index (−.71) and stronger than their active-inference surprisal (+.51). It added ΔR² = .11 beyond both (p < .001). A model trained at thirty-second resolution is needed before this counts as a test.

| Hypothesis | Outcome |
|---|---|
| H1: syncopation is weak, no inverted U | Supported in the Lucerne data |
| H2: learned surprisal adds to groove | Partly: strong for regularity; small for urge to move in one dataset, absent in the other |
| H3: monotonic, not inverted U | Supported in the Lucerne data |
| H4: surprisal lowers regularity *and* raises interest | Half: the regularity pathway only |
| H5: learned prior rivals bayesPLUMM | Exploratory support |

## 6. Discussion
A drum model that has absorbed corpus statistics tracks how *regular* listeners find a real groove far better than syncopation does. Most of what it explains about the urge to move is carried by that regularity judgement. Interest does not rise with surprisal, so the opposing-pathways account that would yield a sweet spot gets no support. This fits the idiomaticity view: well-formed, expected drumming is heard as regular, and regularity supports movement. A better-predicting model (large corpus) did not fit the ratings better, which suggests the ratings depend on coarse expectation structure that a small corpus already captures.

**Limitations.** Three layers on a quantised grid ignore timbre, dynamics, microtiming, swing and bass, and bass was audible in the main dataset. Effects on urge to move are small, and in the older patterns they are absent. Training corpora are mostly pop and rock, so style-specific expectations are not modelled. All analyses are correlational.

**Next steps.** (1) Style-specific models crossed with each listener's genre preferences, which the Lucerne data record. (2) Add bass and microtiming to the representation. (3) A thirty-second-resolution model for the head-to-head with active-inference surprisal. (4) An experiment that manipulates surprisal while holding syncopation fixed, with patterns generated by the model.

## 7. Tool
`groove-surprisal` (pip-installable) scores any MIDI drum loop: overall and per-instrument surprisal, a per-step heatmap, the syncopation index, and the nearest rated patterns. A browser demo runs the same transformer in plain JavaScript, checked against PyTorch to within 10⁻⁵, so musicians and therapists can program a pattern and see which hits are unexpected.

## References
- Bechtold, T. A., et al. (2026). The Lucerne Groove Library. *Behavior Research Methods*. doi:10.3758/s13428-026-02989-z
- Matthews, T. E., Vuust, P., & Cannon, J. (2026). *Annals of the New York Academy of Sciences*. doi:10.1111/nyas.70129
- Raffel, C. (2016). *Learning-based methods for comparing sequences* (PhD thesis). Columbia University.
- Senn, O., et al. (2018). *PLOS ONE*, 13(6), e0199604. doi:10.1371/journal.pone.0199604
- Senn, O. (2023). *Heliyon*, 9, e15199. doi:10.1016/j.heliyon.2023.e15199
- Senn, O., et al. (2024). *PLOS ONE*. doi:10.1371/journal.pone.0311877
- Vuust, P., & Witek, M. A. G. (2014). *Frontiers in Psychology*, 5, 1111.
- Witek, M. A. G., et al. (2014). *PLOS ONE*, 9(4), e94446.

*Figures: `figures/fig1_delta_r2.png` (added R² by outcome and model), `fig2_scatter.png` (surprisal against regularity and urge to move), `fig3_heatmap.png` (per-step surprisal for the least and most surprising rated patterns).*
