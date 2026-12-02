"""Tests for P0/P1/P2 SSGS model improvements."""

import numpy as np
import pytest

from ssgs import SpectralStateGuidedSynthesis
from ssgs.benchmark import run_default_suite
from ssgs.signals import create_rich_test_signal, create_simple_test_signal


def test_benchmark_suite_tonal_and_noisy():
    results = run_default_suite(sample_rate=12000)
    by_name = {r.name: r for r in results}
    assert set(by_name) == {
        "legacy_smoothness_first_tonal",
        "weighted_state_cond_tonal",
        "legacy_smoothness_first_noisy",
        "weighted_state_cond_noisy",
    }
    assert by_name["legacy_smoothness_first_tonal"].unique_states_decoded == 1
    assert by_name["weighted_state_cond_tonal"].unique_states_decoded > 1
    assert by_name["weighted_state_cond_noisy"].unique_states_decoded > 1


def test_gain_policy_match_training_preserves_quiet_level():
    sr = 12000
    quiet = 0.01 * create_simple_test_signal(sample_rate=sr, duration=1.0, seed=7)
    model = SpectralStateGuidedSynthesis(
        n_states=6, lpc_order=8, frame_size=256, hop_size=64, gain_policy="match_training"
    )
    model.extract_features(quiet, sr)
    model.initialize_hmm_parameters()
    model.iterative_refinement(2)
    audio = model.synthesize_audio(0.25, sample_rate=sr, excitation_type="State-Conditioned", seed=7)
    assert np.max(np.abs(audio)) < 0.2


def test_boundary_modes_and_state_conditioned_excitation():
    sr = 12000
    sig = create_rich_test_signal(sample_rate=sr, duration=1.0, seed=11)
    model = SpectralStateGuidedSynthesis(
        n_states=6, lpc_order=8, frame_size=256, hop_size=64
    )
    model.extract_features(sig, sr)
    model.initialize_hmm_parameters()
    model.iterative_refinement(2)
    for mode in ("block", "interpolate", "crossfade", "interpolate+crossfade"):
        audio = model.synthesize_audio(
            0.2,
            sample_rate=sr,
            excitation_type="State-Conditioned",
            boundary_mode=mode,
            seed=11,
        )
        assert audio.shape == (int(round(0.2 * sr)),)
        assert np.all(np.isfinite(audio))


def test_resynthesize_and_strict_fidelity():
    sr = 12000
    sig = create_simple_test_signal(sample_rate=sr, duration=0.5, seed=13)
    model = SpectralStateGuidedSynthesis(n_states=4, lpc_order=8, frame_size=256, hop_size=64)
    reconstructed = model.resynthesize(sig, sample_rate=sr)
    assert reconstructed.shape == sig.shape
    corr = np.corrcoef(sig, reconstructed)[0, 1]
    assert corr > 0.95

    model.extract_features(sig, sr)
    model.initialize_hmm_parameters()
    model.residual_signals = None
    with pytest.raises(ValueError, match="resynthesize"):
        model.synthesize_audio(0.1, sample_rate=sr, fidelity=1.0)


def test_streaming_no_frame_retention_and_chunked_em():
    sr = 12000
    sig = create_simple_test_signal(sample_rate=sr, duration=1.0, seed=17)
    model = SpectralStateGuidedSynthesis(
        n_states=6,
        lpc_order=8,
        frame_size=256,
        hop_size=64,
        chunk_frames=16,
        em_chunk_frames=16,
        retain_training_frames=False,
    )
    model.extract_features(sig, sr)
    assert model.training_frames is None
    model.initialize_hmm_parameters()
    model.iterative_refinement(3)
    audio = model.synthesize_audio(0.2, sample_rate=sr, seed=17)
    assert audio.shape == (int(round(0.2 * sr)),)
    assert np.all(np.isfinite(audio))
