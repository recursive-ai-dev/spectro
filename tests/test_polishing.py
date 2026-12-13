# pyright: reportMissingImports=false
"""Direct regression tests for the production polishing pass."""

# Dependencies and src/ are installed/configured by pytest; static scans may omit them.
import importlib.util
import json
import re
from pathlib import Path
from typing import Any, Optional, TypeVar

import numpy as np
import pytest
import soundfile as sf

from ssgs import SpectralStateGuidedSynthesis, __version__, native, workflows


RATE = 8000
T = TypeVar("T")


def required(value: Optional[T], name: str) -> T:
    if value is None:
        raise AssertionError(f"{name} must be initialized")
    return value


def audio(length=512, frequency=220):
    times = np.arange(length) / RATE
    return (0.3 * np.sin(2 * np.pi * frequency * times) + 0.02 * np.cos(2 * np.pi * 710 * times)).astype(np.float32)


def model(**kwargs):
    defaults: dict[str, Any] = dict(n_states=2, lpc_order=4, frame_size=32, hop_size=16, random_state=13)
    defaults.update(kwargs)
    return SpectralStateGuidedSynthesis(**defaults)


def trained(**kwargs):
    value = model(**kwargs)
    value.extract_features(audio(), RATE)
    value.initialize_hmm_parameters()
    return value


@pytest.mark.parametrize("length", [1, 15, 16, 17, 22, 23, 24, 1000])
@pytest.mark.parametrize("chunk", [1, 3, 100])
def test_streaming_frames_match_full_reference_including_partial_tail(length, chunk):
    value = model(frame_size=16, hop_size=7)
    signal = np.arange(length, dtype=np.float64)
    padded = signal
    if length < value.frame_size:
        padded = np.pad(signal, (0, value.frame_size - length))
    elif (length - value.frame_size) % value.hop_size:
        padded = np.pad(signal, (0, value.hop_size - (length - value.frame_size) % value.hop_size))
    expected = np.lib.stride_tricks.sliding_window_view(padded, value.frame_size)[:: value.hop_size]
    chunks = list(value._iter_frame_chunks(signal, chunk))
    assert all(part.flags.c_contiguous and part.dtype == np.float32 for part in chunks)  # nosec B101
    np.testing.assert_array_equal(np.concatenate(chunks), expected)


def test_filter_banks_respect_custom_nyquist_and_low_sample_rates():
    value = model()
    for build in (value._mel_filter_bank, value._erb_filter_bank):
        filters = build(8000, 129, fmin=0, fmax=1000)
        assert filters.shape[1] == 65  # nosec B101
        assert np.any(filters[:, :17] > 0)  # nosec B101
        assert not np.any(filters[:, 18:])  # nosec B101
        low_rate = build(40, 64)
        assert np.all(np.isfinite(low_rate))  # nosec B101
        assert np.any(low_rate)  # nosec B101
        with pytest.raises(ValueError, match="Nyquist"):
            build(40, 64, fmin=25)


def test_failed_feature_replacement_preserves_existing_training_state():
    value = trained()
    value._bootstrap_adaptive_statistics()
    arrays = (value.training_frames, value.lpc_coefficients, value.residual_signals, value._adaptive_stats)
    with pytest.raises(ValueError, match="No valid frames"):
        value.extract_features(np.zeros(128), RATE)
    assert value.training_frames is arrays[0]  # nosec B101
    assert value.lpc_coefficients is arrays[1]  # nosec B101
    assert value.residual_signals is arrays[2]  # nosec B101
    assert value._adaptive_stats is arrays[3]  # nosec B101
    value.extract_features(audio(frequency=420), RATE)
    assert value._adaptive_stats is None  # nosec B101
    assert not value.augmentation_applied  # nosec B101


def test_augmentation_tracks_only_surviving_sequence_starts(monkeypatch):
    value = model()
    value.extract_features_from_files([audio(64), audio(64, 420)], RATE)
    original = value._process_frame_batch
    calls = 0

    def filtered(frames, *args, **kwargs):
        nonlocal calls
        result = original(frames, *args, **kwargs)
        if not kwargs.get("return_indices"):
            return result
        calls += 1
        if calls > 2:
            return result
        keep = result[-1] < 3 if calls == 1 else result[-1] != 0
        return tuple(item[keep] for item in result)

    monkeypatch.setattr(value, "_process_frame_batch", filtered)
    value.initialize_hmm_parameters()
    assert calls == 4  # nosec B101
    np.testing.assert_array_equal(value.sequence_starts, [0, 3, 6, 9, 11, 14, 17, 20, 23])
    assert len(required(value.lpc_coefficients, "LPC coefficients")) == 26  # nosec B101
    value._validate_training_artifacts()


def test_adaptation_bootstraps_from_old_data_only():
    value = trained()
    old = value._em_statistics(required(value.lpc_coefficients, "LPC coefficients"))
    new = audio(frequency=430)
    _, observations, *_ = value._extract_features_for_adaptation(new, RATE)
    incoming = value._em_statistics(observations, sequence_starts=[0])
    rate = 0.3
    value.adapt_to_audio(new, RATE, adaptation_rate=rate, stability_bias=0, n_adaptation_iterations=0)
    stats = required(value._adaptive_stats, "adaptive statistics")
    for name, old_name in (
        ("state_frame_counts", "state_counts"), ("transition_counts", "transition_counts"),
        ("mean_accumulator", "mean_accumulator"), ("second_moment_accumulator", "second_moment"),
        ("initial_counts", "initial_counts"),
    ):
        np.testing.assert_allclose(getattr(stats, name), (1 - rate) * getattr(old, old_name) + rate * getattr(incoming, old_name))
    assert stats.total_frames == pytest.approx((1 - rate) * old.total_frames + rate * incoming.total_frames)  # nosec B101


def test_zero_adaptation_rate_never_changes_parameters_even_with_local_em():
    value = trained()
    original = tuple(
        required(array, "HMM parameter").copy()
        for array in (value.transition_matrix, value.initial_probabilities, value.state_means, value.state_covariances)
    )
    value.adapt_to_audio(audio(frequency=430), RATE, adaptation_rate=0, stability_bias=1, n_adaptation_iterations=3)
    for before, after in zip(original, (value.transition_matrix, value.initial_probabilities, value.state_means, value.state_covariances)):
        np.testing.assert_array_equal(before, after)
    assert value._adaptive_stats is None  # nosec B101


@pytest.mark.parametrize("old_metadata", [True, False])
def test_memory_reallocates_unused_old_slots_and_keeps_metadata_aligned(old_metadata):
    value = model()
    value.training_frames = np.ones((2, 32), dtype=np.float32)
    value.lpc_coefficients = np.zeros((2, 4), dtype=np.float32)
    value.residual_signals = np.zeros((2, 16), dtype=np.float32)
    value.sequence_starts = [0]
    value.frame_metadata = {"energy": np.ones(2)} if old_metadata else {}
    value._merge_training_memory(
        np.ones((10, 32), dtype=np.float32), np.zeros((10, 4), dtype=np.float32),
        np.zeros((10, 16), dtype=np.float32), None, None,
        memory_limit=5, memory_blend=1.0, rng=np.random.default_rng(2),
        frame_metadata={"energy": np.ones(10)},
    )
    assert required(value.training_frames, "training frames").shape == (5, 32)  # nosec B101
    assert required(value.lpc_coefficients, "LPC coefficients").shape == (5, 4)  # nosec B101
    assert required(value.residual_signals, "residuals").shape == (5, 16)  # nosec B101
    np.testing.assert_array_equal(value.sequence_starts, np.arange(5))
    assert set(value.frame_metadata) == ({"energy"} if old_metadata else set())  # nosec B101
    value._validate_training_artifacts()


def test_memory_without_old_raw_frames_drops_unaligned_frames():
    value = model()
    value.lpc_coefficients = np.zeros((2, 4), dtype=np.float32)
    value.sequence_starts = [0]
    value._merge_training_memory(
        np.ones((2, 32), dtype=np.float32), np.zeros((2, 4), dtype=np.float32),
        np.zeros((2, 16), dtype=np.float32), None, None,
        memory_limit=10, memory_blend=0.5, rng=np.random.default_rng(2),
    )
    assert value.training_frames is None  # nosec B101
    assert value.residual_signals is None  # nosec B101
    assert len(required(value.lpc_coefficients, "LPC coefficients")) == 4  # nosec B101
    value._validate_training_artifacts()


@pytest.mark.parametrize("suffix", [".npz", ".safetensors"])
def test_runtime_configuration_and_compact_dynamics_survive_round_trip(tmp_path, suffix):
    value = trained(decode_objective="smoothness_first", gain_policy="none", boundary_mode="crossfade", chunk_frames=7, em_chunk_frames=9)
    value.auto_n_states = True
    expected = value._runtime_configuration()
    dynamics = value._compute_state_dynamics().as_matrix().copy()
    corpus = value._training_corpus_rms()
    path = tmp_path / ("model" + suffix.upper())
    workflows.save_model(value, path, include_training_artifacts=False)
    restored = workflows.load_model(path)
    assert restored._runtime_configuration() == expected  # nosec B101
    assert restored.sample_rate == RATE  # nosec B101
    assert restored.lpc_coefficients is None and restored.residual_signals is None  # nosec B101
    np.testing.assert_allclose(restored._compute_state_dynamics().as_matrix(), dynamics, rtol=1e-6)
    assert restored._training_corpus_rms() == pytest.approx(corpus, rel=1e-6)  # nosec B101
    assert np.all(np.isfinite(restored.synthesize_audio(0.1, RATE, excitation_type="State-Conditioned", seed=3)))  # nosec B101
    with pytest.raises(ValueError, match="training residuals"):
        restored.synthesize_audio(0.1, RATE, fidelity=1)


@pytest.mark.parametrize("suffix", [".npz", ".safetensors"])
def test_retention_setting_survives_checkpoint(tmp_path, suffix):
    value = trained(retain_training_frames=False)
    path = tmp_path / ("model" + suffix)
    workflows.save_model(value, path)
    restored = workflows.load_model(path)
    assert restored.retain_training_frames is False  # nosec B101
    assert restored.training_frames is None  # nosec B101
    assert len(required(restored.lpc_coefficients, "restored LPC")) == len(required(value.lpc_coefficients, "LPC coefficients"))  # nosec B101


@pytest.mark.parametrize("suffix", [".npz", ".safetensors"])
def test_malformed_adaptive_stats_are_rejected(tmp_path, suffix):
    value = trained()
    value._bootstrap_adaptive_statistics()
    path = tmp_path / ("model" + suffix)
    workflows.save_model(value, path)
    if suffix == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            payload = dict(archive)
        payload["adaptive_state_frame_counts"] = np.array([-1.0, 2.0])
        np.savez(path, **payload)
    else:
        from safetensors import safe_open
        from safetensors.numpy import load_file, save_file
        with safe_open(path, framework="np") as handle:
            metadata = handle.metadata()
        payload = load_file(path)
        payload["adaptive_state_frame_counts"] = np.array([-1.0, 2.0], dtype=np.float32)
        save_file(payload, path, metadata=metadata)
    with pytest.raises(ValueError, match="non-negative"):
        workflows.load_model(path)


def test_malformed_archive_and_checkpoint_headers_fail_cleanly(tmp_path):
    path = tmp_path / "wrong.npz"
    with path.open("wb") as handle:
        np.save(handle, np.zeros(2))
    with pytest.raises(ValueError, match="NPZ"):
        SpectralStateGuidedSynthesis.load_model(path)
    np.savez(path, metadata=np.array(json.dumps([])))
    with pytest.raises(ValueError, match="metadata must be an object"):
        SpectralStateGuidedSynthesis.load_model(path)
    checkpoint = tmp_path / "wrong.safetensors"
    header = b"[]"
    checkpoint.write_bytes(len(header).to_bytes(8, "little") + header)
    with pytest.raises(ValueError, match="header must be an object"):
        SpectralStateGuidedSynthesis.load_checkpoint(checkpoint)


def test_single_path_and_sample_list_training_and_short_generation(tmp_path):
    path = tmp_path / "input.wav"
    sf.write(path, audio(), RATE)
    from_path = model()
    from_path.train(path, RATE, n_em_iterations=1)
    assert from_path.sample_rate == RATE  # nosec B101
    from_list = model()
    from_list.train(audio().tolist(), RATE, n_em_iterations=1)
    assert required(from_list.lpc_coefficients, "LPC coefficients").shape[1] == 4  # nosec B101
    output = from_path.synthesize_audio(1 / 48000, sample_rate=48000, seed=1)
    assert output.shape == (1,) and np.all(np.isfinite(output))  # nosec B101


def test_feature_search_alias_and_case_insensitive_wav(tmp_path):
    value = trained()
    first = value.query_frames_by_features(required(value.lpc_coefficients, "LPC coefficients")[0], k=1)
    alias = value.search_by_feature_vector(required(value.lpc_coefficients, "LPC coefficients")[0], k=1)
    np.testing.assert_array_equal(first.indices, alias.indices)
    path = tmp_path / "output.WAV"
    workflows.write_audio(path, np.array([0, 1, -1], dtype=np.int16), RATE)
    assert sf.info(path).subtype == "PCM_24"  # nosec B101
    assert sf.read(path)[0][1] > 0.9  # nosec B101
    with pytest.raises(ValueError, match="numeric data"):
        workflows.write_audio(tmp_path / "invalid.wav", np.array([1j]), RATE)


def test_opus_discovery_when_libsndfile_supports_it(tmp_path):
    if "OGG" not in sf.available_formats() or "OPUS" not in sf.available_subtypes("OGG"):
        pytest.skip("libsndfile does not include Opus")
    path = tmp_path / "source.OPUS"
    sf.write(path, audio(), RATE, format="OGG", subtype="OPUS")
    assert workflows.discover_audio(tmp_path) == [path.resolve()]  # nosec B101


def test_native_statistics_checks_only_allocated_index_products(monkeypatch):
    calls = []
    check = native._check_product

    def record(name, *dimensions):
        calls.append(dimensions)
        check(name, *dimensions)

    def stop():
        raise RuntimeError("stop before native call")

    monkeypatch.setattr(native, "_check_product", record)
    monkeypatch.setattr(native, "_require_lib", stop)
    with pytest.raises(RuntimeError, match="stop"):
        native.forward_backward_statistics(np.zeros((3, 2)), np.zeros(2), np.zeros((2, 2)))
    assert calls == [(3, 2), (2, 2)]  # nosec B101


def test_incompatible_native_library_falls_back(monkeypatch):
    monkeypatch.setattr(native.ctypes, "CDLL", lambda *_: object())
    spec = importlib.util.spec_from_file_location("spectro_bad_native", native.__file__)
    spec = required(spec, "native module specification")
    loader = required(spec.loader, "native module loader")
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    assert module._lib is None  # nosec B101


@pytest.mark.parametrize("suffix", [".npz", ".safetensors"])
def test_unknown_corpus_rms_sentinel_survives_compact_checkpoint(tmp_path, suffix):
    value = trained()
    value.frame_metadata = {}
    assert value._training_corpus_rms() is None  # nosec B101
    path = tmp_path / ("unknown" + suffix)
    workflows.save_model(value, path, include_training_artifacts=False)
    restored = workflows.load_model(path)
    assert restored._training_corpus_rms() is None  # nosec B101
    assert restored._compute_state_dynamics().from_artifacts  # nosec B101
    np.testing.assert_allclose(restored._compute_state_dynamics().as_matrix(), value._compute_state_dynamics().as_matrix(), rtol=1e-6)


@pytest.mark.parametrize("suffix", [".npz", ".safetensors"])
def test_adaptive_total_frames_rejects_non_scalar_tensor(tmp_path, suffix):
    value = trained()
    value._bootstrap_adaptive_statistics()
    path = tmp_path / ("bad-total" + suffix)
    workflows.save_model(value, path)
    if suffix == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            payload = dict(archive)
        payload["adaptive_total_frames"] = np.array([[1.0]])
        np.savez(path, **payload)
    else:
        from safetensors import safe_open
        from safetensors.numpy import load_file, save_file
        with safe_open(path, framework="np") as handle:
            metadata = handle.metadata()
        payload = load_file(path)
        payload["adaptive_total_frames"] = np.array([[1.0]], dtype=np.float32)
        save_file(payload, path, metadata=metadata)
    with pytest.raises(ValueError, match="scalar"):
        workflows.load_model(path)


def test_explicit_reinitialization_clears_adaptive_statistics():
    value = trained()
    value._bootstrap_adaptive_statistics()
    assert value._adaptive_stats is not None  # nosec B101
    value.initialize_hmm_parameters()
    assert value._adaptive_stats is None  # nosec B101
    assert value.training_frames is not None  # nosec B101


@pytest.mark.parametrize("suffix", [".npz", ".safetensors"])
def test_saving_rejects_unaligned_artifacts_before_publishing(tmp_path, suffix):
    value = trained()
    value.residual_signals = np.zeros((1, value.hop_size), dtype=np.float32)
    path = tmp_path / ("invalid" + suffix)
    with pytest.raises(ValueError, match="residual_signals artifact"):
        workflows.save_model(value, path)
    assert not path.exists()  # nosec B101


@pytest.mark.parametrize("suffix", [".npz", ".safetensors"])
def test_invalid_saved_sample_rate_is_rejected(tmp_path, suffix):
    value = trained()
    path = tmp_path / ("invalid" + suffix)
    workflows.save_model(value, path)
    if suffix == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            payload = dict(archive)
        metadata = json.loads(payload["metadata"].item())
        metadata["sample_rate"] = -1
        payload["metadata"] = np.array(json.dumps(metadata))
        np.savez(path, **payload)
    else:
        from safetensors import safe_open
        from safetensors.numpy import load_file, save_file
        with safe_open(path, framework="np") as handle:
            metadata = handle.metadata()
        metadata["sample_rate"] = "-1"
        save_file(load_file(path), path, metadata=metadata)
    with pytest.raises(ValueError, match="sample_rate"):
        workflows.load_model(path)


def test_general_pathlike_workflows_and_doctor_dependencies(tmp_path):
    class AudioPath:
        def __init__(self, path):
            self.path = path

        def __fspath__(self):
            return str(self.path)

    path = tmp_path / "source.wav"
    sf.write(path, audio(), RATE)
    value = model()
    value.extract_features_from_files(AudioPath(path), RATE)
    assert workflows.discover_audio(AudioPath(path)) == [path.resolve()]  # nosec B101
    value.initialize_hmm_parameters()
    saved = tmp_path / "model.npz"
    workflows.save_model(value, saved)
    assert workflows.model_info(AudioPath(saved))["states"] == 2  # nosec B101
    output = tmp_path / "generated.wav"
    workflows.generate_audio(AudioPath(saved), output, duration=0.1, sample_rate=RATE)
    assert sf.info(output).frames == 800  # nosec B101
    assert "Pillow" in workflows.doctor_info()["dependencies"]  # nosec B101


def test_invalid_boolean_settings_fail_explicitly():
    with pytest.raises(ValueError, match="auto_n_states must be a boolean"):
        model(auto_n_states="false")
    with pytest.raises(ValueError, match="random_state"):
        model(random_state=-1)


def test_release_metadata_agrees():
    root = Path(__file__).resolve().parents[1]

    def version(pattern, filename):
        match = re.search(pattern, (root / filename).read_text(), re.M)
        return required(match, filename).group(1)

    project = version(r'^version = "([^"]+)"', "pyproject.toml")
    citation = version(r'^version: "([^"]+)"', "CITATION.cff")
    lock = version(r'name = "spectro"\nversion = "([^"]+)"', "uv.lock")
    assert __version__ == project == citation == lock  # nosec B101
