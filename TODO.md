# SSGS model improvement backlog

Prioritized opportunities based on the current implementation, not measured quality claims. Establish a baseline before changing defaults. Each item includes a proposed way to judge whether it helped.

## P0 — Establish a trustworthy quality baseline

- [ ] **Build a reproducible held-out audio benchmark.** Split by recording (and by performer/source where possible), not by overlapping frames; keep augmentations of a recording in the same split. Include speech, pitched instruments, percussion, silence and mixed material where licensed data is available. Record dataset provenance, model configuration, seeds, backend and versions. Report held-out log-likelihood per frame, spectral-envelope distance, loudness and clipping, state occupancy and transition statistics, runtime and peak memory. Include fixed-seed generated examples and blinded listening comparisons with confidence intervals. Compare against the current model and simple baselines. (`tests/`, `docs/TESTING.md`)
  - **Done when:** one documented command produces a repeatable report and audio samples, and the split prevents training/validation leakage. Treat reconstruction metrics and listening tests as complementary; neither alone proves generative quality.

- [ ] **Measure diversity and memorization, not just fidelity.** Compare generated clips with training and held-out recordings using nearest-neighbor similarity at multiple time scales, alongside state-path diversity and repeated-seed checks. Evaluate residual-based generation separately from synthetic excitation, since it can reuse training material. Calibrate similarity thresholds on known copies and unrelated clips rather than treating a metric as proof of originality. (`_get_training_residual_for_state`, `synthesize_audio` in `src/ssgs/model.py`)
  - **Done when:** the benchmark flags injected copies and reports quality/diversity tradeoffs for each generation mode.

## P1 — Improve generation and synthesis

- [ ] **Revisit the default deterministic decoder's smoothness-first objective.** `_decode_state_sequence` optimizes smoothness lexicographically when its weight is positive; self-transitions have zero smoothness cost, which can favor static paths regardless of transition likelihood. Compare this behavior with a weighted transition-plus-smoothness objective and stochastic sampling; retain a compatibility mode if changing semantics. (`_a_star_search`, `_decode_state_sequence`, `core.py`, `ssgs_native.c`)
  - **Done when:** tiny examples match exhaustive search for each objective, native and NumPy paths agree, and held-out listening/diversity results justify the default. Test zero and positive smoothness weights and constant-state paths.

- [ ] **Model excitation and dynamics from the data.** The Karplus–Strong delay and damping are currently heuristics based on LPC means, and synthesis applies a final gain floor. Evaluate state-conditioned energy, voiced/unvoiced and pitch or residual statistics, plus an explicit output-gain policy, against the existing excitation modes. Avoid claiming general improvement without testing on both tonal and noisy audio. (`_karplus_strong_excitation`, `_wavelet_excitation`, `_apply_gain_floor`, `synthesize_audio`)
  - **Done when:** reproducible comparisons report pitch/energy behavior, clipping and listening results; quiet and silent inputs do not produce unexpectedly loud output, and existing modes remain available.

- [ ] **Reduce artifacts at state and excitation boundaries.** Synthesis preserves LPC filter state but changes state coefficients and produces excitation in hop-sized blocks. Experiment with stable coefficient interpolation and/or excitation crossfades or overlap-add, without assuming these are always better. (`synthesize_audio`, `_lpc_synthesis_filter`, `_stabilize_lpc`)
  - **Done when:** tests cover abrupt state changes, finite/stable output and exact duration, and boundary-click measurements and blind listening show whether the change helps.

- [ ] **Make fidelity semantics explicit and test them.** `fidelity=1` selects training residuals for states rather than following the original frame sequence, so it should not be presented as guaranteed reconstruction. Document behavior with and without saved training artifacts; if true reconstruction is desired, add a separate aligned analysis/resynthesis path rather than silently changing generation. (`generate`, `_get_training_residual_for_state`, checkpoint docs)
  - **Done when:** documentation and tests distinguish residual reuse from reconstruction, including save/load behavior and missing-artifact cases.

## P2 — Training, scalability and reliability

- [ ] **Validate state count and training choices empirically.** Compare fixed state counts and the existing BIC-based `auto_n_states` on held-out recordings and across seeds. Track occupancy, covariance conditioning and convergence as well as likelihood and listening quality; revise claims that more states necessarily mean better output if results do not support them. (`_compute_hmm_bic`, `_select_optimal_n_states`, `initialize_hmm_parameters`, `README.md`, `docs/ENHANCED_CAPABILITIES.md`)
  - **Done when:** a reproducible sweep reports uncertainty and failure cases, with documented guidance for short or diverse datasets.

- [ ] **Bound memory use for long recordings.** Feature extraction retains frames and residuals, while the E-step materializes transition posteriors for every within-sequence transition. Profile realistic corpora, then explore chunked feature extraction and accumulated sufficient statistics, preserving sequence boundaries and forward/backward semantics. Make artifact retention configurable where compatible. (`extract_features_from_files`, `_expectation_step`, `_maximization_step`)
  - **Done when:** a long-input benchmark demonstrates lower peak memory and tests compare parameters and likelihoods with the existing batch implementation within stated tolerances, including multiple files and one-frame sequences.

- [ ] **Evaluate adaptation for drift and forgetting.** Measure performance on both old and new held-out recordings across sequential adaptation steps, including imbalanced and out-of-domain input. Compare rates and memory settings against retraining and no adaptation; ensure sequence boundaries and persisted statistics are respected. (`adapt_to_audio`, `_update_adaptive_statistics`, checkpoint tests)
  - **Done when:** a repeatable adaptation benchmark reports the stability/plasticity tradeoff and save/load continuation agrees with uninterrupted adaptation within tolerance.

- [ ] **Strengthen end-to-end backend and persistence regression coverage.** Existing kernel equivalence tests are valuable; add small seeded train/generate comparisons with and without the native backend, and round trips through NPZ and safetensors with and without optional artifacts. Include multi-file boundaries, low-energy audio and resumed adaptation; compare numerical results with appropriate tolerances rather than requiring bitwise equality. (`tests/test_regression_guard.py`, `tests/test_checkpoints.py`, `tests/test_adaptive_persistence.py`)
  - **Done when:** automated tests exercise both backend configurations and clearly identify any expected format-dependent differences.
