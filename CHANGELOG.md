# Changelog

## 2.0.1 — 2026-12-13

### Fixed

- Adaptation bootstraps from the pre-adaptation corpus, blends sufficient
  statistics at the configured rate, and never overwrites global model
  parameters during local EM. A zero rate leaves HMM parameters unchanged.
- Adaptive memory merging keeps frame, residual, perceptual, and metadata
  arrays aligned; it reallocates unused old/new slots and avoids inventing
  transitions between randomly sampled frames.
- Residual augmentation tracks surviving frame indices and does not create
  sequence boundaries for discarded variants. Replacing features resets
  adaptive state and excitation caches; failed silent extraction leaves the
  previous model artifacts intact.
- NPZ and safetensors preserve runtime settings and compact per-state
  excitation/gain statistics, including the unknown corpus-RMS sentinel.
  Saving validates optional artifacts and loading reports malformed metadata,
  sample rates, and statistics; uppercase model suffixes now work.
- Filter-bank frequencies map to actual FFT bins for custom Nyquist ranges;
  short recordings retain their tail without padding an entire stream. Numeric
  sample lists and single paths work with the public training API.
- The native wrapper falls back if a shared library lacks expected symbols;
  forward/backward statistics no longer impose an unnecessary `T*S*S` index
  limit. Shared workflows support general path-like inputs and Opus when
  libsndfile provides it.

### Packaging and documentation

- Synchronized Python, citation, and lockfile versions. Pillow 13 is required
  on Python 3.11+; Python 3.9/3.10 remain supported with their newest
  compatible Pillow branches (11.3.0/12.3.0 via Matplotlib), which retain published upstream
  advisories with no fix on those Python versions. Pillow 13 requires Python
  3.11+; prefer it for security updates.
- Added 50+ focused regressions for framing, filters, adaptation, serialization,
  workflows, native fallback, and release consistency. The historical decoder
  comparison now explicitly tests the `smoothness_first` objective with a
  fixed seed. `spectro doctor --json` reports the installed Pillow version.

## 2.0.0

- Added the desktop workbench and shared CLI workflows, native kernels, and
  Debian packaging alongside the SSGS Python library.
