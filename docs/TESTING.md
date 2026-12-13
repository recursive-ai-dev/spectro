# TESTING — 2.0.1 Production Review

Run from the repository root after `python -m pip install -e '.[dev]'`:

```bash
make
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q
python -m pytest -q tests/test_polishing.py
python -m compileall -q src scripts examples
```

`tests/test_polishing.py` directly tests streaming framing against a full
reference, custom FFT bands, failed extraction state, augmentation boundaries,
EMA bootstrap and zero-rate behavior, memory alignment, checkpoint runtime and
state-dynamics round trips, malformed artifacts, public sample-list/path input,
uppercase model suffixes, native fallback/index limits, and version consistency.
Existing native-equivalence tests exercise the compiled and reference backends.
The historical decoder comparison explicitly uses `smoothness_first` and a
fixed seed; the default `weighted` objective may trade spectral smoothness for
transition likelihood and does not promise a globally minimum spectral cost.

For packages and the dependency audit:

```bash
python -m pip install build pip-audit uv
python -m build --outdir dist/python
uv lock --check
python -m pip_audit -r requirements.txt --progress-spinner off
uv export --locked --no-dev --no-hashes --no-emit-project --no-annotate --no-header -o /tmp/spectro-lock.txt
python -m pip_audit -r /tmp/spectro-lock.txt --no-deps --disable-pip --progress-spinner off
```

The locked dependency audit evaluates environment markers for the interpreter
running `pip-audit`. Python 3.11+ selects Pillow 13.0.0; Python 3.9/3.10 select
11.3.0/12.3.0, which retain published advisories with no fix on those Python
versions. The 2026-12-13 audit reported 76 advisory records for Pillow 11.3.0
and 42 for Pillow 12.3.0; the Python 3.11/3.12 locked branches were clean. The
legacy branches are not claimed to be advisory-free. The test environment needs
Tk and a virtual display (for example `xvfb-run -a`) to exercise all desktop
checks. The package can still be structurally checked without Tk:

```bash
python scripts/build_deb.py
python scripts/check_deb.py dist/spectro_*.deb --skip-runtime
```

---

# TESTING — Adaptive Persistence Coverage

## Purpose
These tests are designed to validate adaptive learning with real audio signals, confirm persistence through export/load, and stress input boundaries across the full expected range of outcomes.

## Test Coverage Strategy
1. **Core adaptation pipeline:** Use real synthetic audio (harmonic + noise) to drive adaptation and verify non-trivial parameter updates.
2. **Persistence checks:** Export the model with adaptive statistics and reload it to ensure continuity of learned state.
3. **Boundary sweep (-1..12):** Validate adaptation-rate constraints across the full numeric range to cover edge conditions and consumer hardware variability.

## Tests Implemented
### 1) Adaptive Persistence Integration
**Script:** `test_adaptive_persistence.py`
- Trains on a real, generated harmonic signal.
- Adapts to a different audio signal with new spectral content.
- Asserts that the transition matrix changes (learning occurred).
- Confirms training memory is bounded by the configured limit.
- Exports and reloads the model to ensure adaptive statistics persist.

### 2) Boundary Sweep for Adaptation Rate (-1..12)
**Script:** `test_adaptive_persistence.py`
- Runs `adapt_to_audio` with adaptation_rate values in **[-1, 0, 1, 2, ..., 12]**.
- Valid values (0, 1) complete adaptation on real audio.
- Invalid values (<0 or >1) are required to raise `ValueError`.

## How to Run
```bash
python tests/test_adaptive_persistence.py
```

## Expected Outcomes
- **Valid rates (0, 1)** adapt without errors and update adaptive statistics.
- **Invalid rates (-1, 2..12)** must raise `ValueError`.
- Adaptive statistics are preserved across export/load.

---

# TESTING — Smoothness-First Decoder Coverage

## Purpose
Validate that the smoothness-aware decoder produces paths that are at least as spectrally smooth as a transition-only Viterbi baseline when decoding noisy signals.

## Tests Implemented
### 1) A* vs Viterbi Smoothness Comparison
**Script:** `test_ssgs.py` (`test_astar_vs_viterbi_decoding`)
- Trains on a real synthetic signal with multiple frequency regimes plus noise.
- Decodes a short sequence using the smoothness-aware A* path and a transition-only Viterbi path.
- Computes spectral smoothness cost on both paths and asserts the A* path is less than or equal to Viterbi.

## How to Run
```bash
python -m pytest -q tests/test_ssgs.py::test_astar_vs_viterbi_decoding
```

## Expected Outcomes
- A* decoding returns a path with spectral smoothness cost **≤** Viterbi.
- The decoder remains deterministic and reproducible for the same trained model.

---

# TESTING — AR(4) Recovery Coverage

## Purpose
Validate the LPC/HMM estimation pipeline by recovering known AR(4) coefficients from a synthetic process.

## Tests Implemented
### 1) AR(4) Coefficient Recovery
**Script:** `test_ar_process.py` (`test_ar4_recovery_with_single_state`)
- Generates a stable AR(4) signal with Gaussian noise.
- Trains a single-state HMM with `lpc_order=4`.
- Asserts the recovered LPC mean matches `-a` within ±0.05.

## How to Run
```bash
python -m pytest -q tests/test_ar_process.py
```

## Expected Outcomes
- The recovered LPC mean is within ±0.05 of the ground-truth coefficients.

---

# Robustness Regression Coverage

## Purpose
Exercise public and internal contracts for validation, numerical stability,
sequence segmentation, reproducibility, synthesis, and serialization.

## Tests
**Script:** `test_robustness.py`

Coverage includes:
- Invalid model settings, sample rates, audio arrays, frequency bounds, sequence starts, state paths, and BIC candidates fail explicitly.
- Integer PCM, unsigned PCM, multichannel input, sample-rate conversion, and padded tail frames behave consistently.
- Forward/backward inference handles one-frame and segmented observations without adding transitions between recordings.
- Singular Gaussian covariances and unstable LPC filters are repaired without non-finite results.
- Cache invalidation, seeded k-means/stochastic generation, exact output length, and preview-buffer isolation are checked.
- Multi-recording boundaries survive training-artifact export/load; folder discovery is case-insensitive, deterministic, and duplicate-free.

## How to Run
```bash
python -m pytest -q tests/test_robustness.py
python -m pytest -q
```

The full suite should complete without failures; the robustness module currently
contains focused regression cases for the newly hardened paths.
# Production Hardening Tests

## Purpose
Ensure deterministic test signals, explicit error paths, and checkpoint validation work as intended.

## Tests Implemented
### 1) Deterministic Signal Generation
**Scripts:** `test_generative_capabilities.py`, `test_checkpoints.py`, `test_adaptive_persistence.py`, `test_ssgs.py`, `test_data_indexing.py`
- All test signal generators now accept seeded RNGs.
- Each test passes a fixed seed to guarantee reproducibility.

### 2) Empty-Frame Guard for HMM Initialization
**Script:** `test_data_indexing.py`
- Creates a model with empty LPC coefficients and asserts `initialize_hmm_parameters` raises a descriptive `ValueError`.

### 3) Missing Tensor Validation for Checkpoints
**Script:** `test_checkpoints.py`
- Saves a safetensors checkpoint missing `state_covariances`.
- Confirms `load_checkpoint` rejects the file with an explicit error.

## How to Run
```bash
python tests/test_data_indexing.py
python tests/test_checkpoints.py
python tests/test_generative_capabilities.py
```

## Expected Outcomes
- Signal generation is repeatable across runs when the same seeds are used.
- Empty feature inputs fail fast with a clear error.
- Missing checkpoint tensors are rejected before model reconstruction begins.

---

# README Alignment Validation

## Purpose
Ensure the documentation references executable scripts and valid APIs so onboarding steps remain reliable.

## Validation Checklist
1. **Quick Start scripts exist:** `test_ssgs.py`, `demo_enhanced_capabilities.py`, `train_on_folder.py`.
2. **Checkpoint APIs are present:** `save_checkpoint` and `load_checkpoint` in `ssgs.py`.
3. **Adaptive learning API is present:** `adapt_to_audio` in `ssgs.py`.
4. **Feature indexing APIs are present:** `build_feature_index`, `query_similar_frames`, and `search_by_feature_vector` in `ssgs.py`.
5. **Test scripts listed in README exist:** all `test_*.py` files referenced by name.

## How to Run (Spot Checks)
```bash
python tests/test_ssgs.py
python tests/test_checkpoints.py
```

## Expected Outcomes
- Scripts complete without import errors when dependencies are installed.
- Checkpoint and adaptive APIs execute with real signals, confirming documented behavior.
