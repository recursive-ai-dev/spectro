"""Reproducible benchmark, diversity, and memorization evaluation for SSGS."""

from __future__ import annotations

import time
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from .model import SpectralStateGuidedSynthesis
from .signals import (
    create_fidelity_demo_signal,
    create_rich_test_signal,
    create_simple_test_signal,
    create_test_signal,
)


@dataclass
class BenchmarkResult:
    """Metrics for one model configuration on a fixed signal suite."""

    name: str
    signal_type: str
    n_states: int
    decode_objective: str
    excitation_type: str
    gain_policy: str
    boundary_mode: str
    fidelity: float
    train_log_likelihood: float
    heldout_log_likelihood: float
    unique_states_decoded: int
    state_entropy: float
    output_rms: float
    training_rms: float
    rms_ratio: float
    spectral_flux_mean: float
    nearest_training_corr: float
    synthesis_seconds: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _nearest_frame_correlation(
    generated: np.ndarray,
    training: np.ndarray,
    frame_size: int,
    hop_size: int,
    max_frames: int = 64,
) -> float:
    """Max absolute normalized correlation between generated and training frames."""
    if training.size < frame_size or generated.size < frame_size:
        return 0.0
    gen_frames = np.lib.stride_tricks.sliding_window_view(generated, frame_size)[::hop_size]
    trn_frames = np.lib.stride_tricks.sliding_window_view(training, frame_size)[::hop_size]
    if gen_frames.shape[0] > max_frames:
        idx = np.linspace(0, gen_frames.shape[0] - 1, max_frames).astype(int)
        gen_frames = gen_frames[idx]
    if trn_frames.shape[0] > max_frames:
        idx = np.linspace(0, trn_frames.shape[0] - 1, max_frames).astype(int)
        trn_frames = trn_frames[idx]

    gen_norm = np.linalg.norm(gen_frames, axis=1, keepdims=True) + 1e-12
    trn_norm = np.linalg.norm(trn_frames, axis=1, keepdims=True) + 1e-12
    corr = np.abs((gen_frames / gen_norm) @ (trn_frames / trn_norm).T)
    return float(np.mean(np.max(corr, axis=1)))


def evaluate_configuration(
    *,
    name: str,
    train_audio: np.ndarray,
    heldout_audio: np.ndarray,
    signal_type: str,
    sample_rate: int = 16000,
    n_states: int = 12,
    lpc_order: int = 10,
    decode_objective: str = "weighted",
    excitation_type: str = "State-Conditioned",
    gain_policy: str = "match_training",
    boundary_mode: str = "interpolate",
    fidelity: float = 0.0,
    duration_seconds: float = 1.0,
    seed: int = 42,
) -> BenchmarkResult:
    """Train on ``train_audio``, score on ``heldout_audio``, and synthesize."""
    model = SpectralStateGuidedSynthesis(
        n_states=n_states,
        lpc_order=lpc_order,
        frame_size=512,
        hop_size=128,
        decode_objective=decode_objective,
        gain_policy=gain_policy,
        boundary_mode=boundary_mode,
        random_state=seed,
    )
    model.extract_features(train_audio, sample_rate)
    model.initialize_hmm_parameters()
    model.iterative_refinement(4)
    model.identify_graph_constraints()

    train_stats = model._em_statistics(model.lpc_coefficients)
    heldout_lpc, _ = model._analyze_audio_stream(
        model._prepare_audio(heldout_audio, sample_rate, sample_rate), sample_rate
    )[1:3]
    heldout_stats = model._em_statistics(heldout_lpc)

    target_frames = max(1, int(round(duration_seconds * sample_rate / model.hop_size)))
    decoded = model._a_star_search(target_frames)
    unique_states = int(len(set(decoded)))
    counts = np.bincount(np.asarray(decoded, dtype=np.int64), minlength=n_states).astype(np.float64)
    probs = counts / max(float(counts.sum()), 1.0)
    entropy = float(-np.sum(probs * np.log(probs + 1e-12)))

    t0 = time.perf_counter()
    audio = model.synthesize_audio(
        duration_seconds,
        sample_rate=sample_rate,
        fidelity=fidelity,
        excitation_type=excitation_type,
        seed=seed,
    )
    elapsed = time.perf_counter() - t0

    training_rms = float(np.sqrt(np.mean(np.asarray(train_audio, dtype=np.float64) ** 2)))
    output_rms = float(np.sqrt(np.mean(np.asarray(audio, dtype=np.float64) ** 2)))
    rms_ratio = output_rms / max(training_rms, 1e-12)

    gen_flux = model._analyze_audio_stream(audio, sample_rate)[4]
    flux_mean = float(np.mean(gen_flux)) if gen_flux.size else 0.0
    nearest_corr = _nearest_frame_correlation(
        audio, train_audio, model.frame_size, model.hop_size
    )

    return BenchmarkResult(
        name=name,
        signal_type=signal_type,
        n_states=n_states,
        decode_objective=decode_objective,
        excitation_type=excitation_type,
        gain_policy=gain_policy,
        boundary_mode=boundary_mode,
        fidelity=fidelity,
        train_log_likelihood=float(train_stats.log_likelihood),
        heldout_log_likelihood=float(heldout_stats.log_likelihood),
        unique_states_decoded=unique_states,
        state_entropy=entropy,
        output_rms=output_rms,
        training_rms=training_rms,
        rms_ratio=rms_ratio,
        spectral_flux_mean=flux_mean,
        nearest_training_corr=nearest_corr,
        synthesis_seconds=float(elapsed),
    )


def run_default_suite(sample_rate: int = 16000) -> List[BenchmarkResult]:
    """Run the standard tonal + noisy benchmark suite."""
    tonal_train = create_rich_test_signal(sample_rate=sample_rate, duration=2.0, seed=101)
    tonal_heldout = create_rich_test_signal(sample_rate=sample_rate, duration=1.0, seed=202)

    rng_train = np.random.default_rng(303)
    rng_heldout = np.random.default_rng(404)
    noisy_train = (
        0.5 * create_simple_test_signal(sample_rate=sample_rate, duration=2.0, seed=303)
        + 0.15 * rng_train.standard_normal(int(2.0 * sample_rate))
    ).astype(np.float32)
    noisy_heldout = (
        0.5 * create_simple_test_signal(sample_rate=sample_rate, duration=1.0, seed=404)
        + 0.15 * rng_heldout.standard_normal(int(1.0 * sample_rate))
    ).astype(np.float32)

    configs = [
        ("legacy_smoothness_first_tonal", tonal_train, tonal_heldout, "tonal", "smoothness_first", "Karplus-Strong", "legacy", "block"),
        ("weighted_state_cond_tonal", tonal_train, tonal_heldout, "tonal", "weighted", "State-Conditioned", "match_training", "interpolate"),
        ("legacy_smoothness_first_noisy", noisy_train, noisy_heldout, "noisy", "smoothness_first", "Karplus-Strong", "legacy", "block"),
        ("weighted_state_cond_noisy", noisy_train, noisy_heldout, "noisy", "weighted", "State-Conditioned", "match_training", "interpolate"),
    ]
    results = []
    for name, tr, ho, stype, obj, exc, gain, bnd in configs:
        results.append(
            evaluate_configuration(
                name=name,
                train_audio=tr,
                heldout_audio=ho,
                signal_type=stype,
                sample_rate=sample_rate,
                decode_objective=obj,
                excitation_type=exc,
                gain_policy=gain,
                boundary_mode=bnd,
            )
        )
    return results
