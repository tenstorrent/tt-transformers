# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
import errno
from pathlib import Path

import pytest

from tt_transformers.models.llama3_8b import hf_generator as hf_adaptor
from tt_transformers.models.llama3_8b.hf_generator import (
    Llama3RuntimeConfig,
    _disable_batched_prefill,
    _max_prefill_chunk_size,
    _model_cache_path,
    _trace_prefill_supported_seq_lens,
    should_pad_sampling_logits_to_power_of_2,
)


@pytest.mark.host
@pytest.mark.model
def test_model_cache_path_uses_configured_device_directory(monkeypatch, tmp_path):
    cache_root = tmp_path / "shared"
    monkeypatch.setenv("TT_CACHE_PATH", str(cache_root))
    monkeypatch.setattr(hf_adaptor, "get_device_name", lambda mesh_device: "N150")

    result = _model_cache_path("meta-llama/Llama-3.1-8B-Instruct", object())

    assert result == cache_root / "N150"
    assert result.is_dir()


@pytest.mark.host
@pytest.mark.model
def test_model_cache_path_falls_back_when_configured_cache_is_read_only(monkeypatch, tmp_path):
    cache_root = tmp_path / "shared"
    configured_path = cache_root / "N150"
    fallback_root = tmp_path / "fallback"
    real_mkdir = Path.mkdir

    def mkdir_with_read_only_cache(path, *args, **kwargs):
        if path == configured_path:
            raise OSError(errno.EROFS, "Read-only file system", str(path))
        return real_mkdir(path, *args, **kwargs)

    monkeypatch.setenv("TT_CACHE_PATH", str(cache_root))
    monkeypatch.setenv("TT_CACHE_FALLBACK_PATH", str(fallback_root))
    monkeypatch.setattr(hf_adaptor, "get_device_name", lambda mesh_device: "N150")
    monkeypatch.setattr(Path, "mkdir", mkdir_with_read_only_cache)

    result = _model_cache_path("meta-llama/Llama-3.1-8B-Instruct", object())

    assert result == fallback_root / "Llama-3.1-8B-Instruct" / "N150"
    assert result.is_dir()


@pytest.mark.host
@pytest.mark.model
def test_llama3_8b_n150x4_prefill_chunk_size_matches_compatibility_default(monkeypatch):
    monkeypatch.delenv("MAX_PREFILL_CHUNK_SIZE", raising=False)
    monkeypatch.setattr(hf_adaptor, "get_device_name", lambda mesh_device: "N150x4")

    assert _max_prefill_chunk_size(object()) == 4 * 1024


@pytest.mark.host
@pytest.mark.model
def test_llama3_8b_p150_prefill_chunk_is_64k(monkeypatch):
    monkeypatch.delenv("MAX_PREFILL_CHUNK_SIZE", raising=False)
    monkeypatch.setattr(hf_adaptor, "get_device_name", lambda mesh_device: "P150")

    assert _max_prefill_chunk_size(object()) == 64 * 1024
    assert _trace_prefill_supported_seq_lens("P150", 64 * 1024, 128 * 1024) == (128, 1024)


@pytest.mark.host
@pytest.mark.model
def test_llama3_8b_p100_prefill_chunk_is_32k(monkeypatch):
    monkeypatch.delenv("MAX_PREFILL_CHUNK_SIZE", raising=False)
    monkeypatch.setattr(hf_adaptor, "get_device_name", lambda mesh_device: "P100")

    assert _max_prefill_chunk_size(object()) == 32 * 1024
    assert _trace_prefill_supported_seq_lens("P100", 32 * 1024, 128 * 1024) == (128, 1024)


@pytest.mark.host
@pytest.mark.model
def test_llama3_8b_p300_prefill_policy_matches_two_chip_bh_candidate(monkeypatch):
    monkeypatch.delenv("MAX_PREFILL_CHUNK_SIZE", raising=False)
    monkeypatch.setattr(hf_adaptor, "get_device_name", lambda mesh_device: "P300")

    assert _max_prefill_chunk_size(object()) == 4 * 1024
    assert _trace_prefill_supported_seq_lens("P300", 4 * 1024, 128 * 1024) == (128, 1024)


@pytest.mark.host
@pytest.mark.model
def test_llama3_8b_p150x4_prefill_policy_matches_tttv1_candidate(monkeypatch):
    monkeypatch.delenv("MAX_PREFILL_CHUNK_SIZE", raising=False)
    monkeypatch.setattr(hf_adaptor, "get_device_name", lambda mesh_device: "P150x4")

    assert _max_prefill_chunk_size(object()) == 128 * 1024
    assert _trace_prefill_supported_seq_lens("P150x4", 128 * 1024, 128 * 1024) == (128, 1024)


@pytest.mark.host
@pytest.mark.model
def test_llama3_8b_bh_product_policy_disables_batched_prefill(monkeypatch):
    monkeypatch.delenv("DISABLE_BATCHED_PREFILL", raising=False)
    for device_name in ("P150", "P300", "P150x4", "P150x8"):
        monkeypatch.setattr(hf_adaptor, "get_device_name", lambda mesh_device, value=device_name: value)
        assert _disable_batched_prefill(object())

    monkeypatch.setattr(hf_adaptor, "get_device_name", lambda mesh_device: "N150")
    assert not _disable_batched_prefill(object())
    monkeypatch.setenv("DISABLE_BATCHED_PREFILL", "1")
    assert _disable_batched_prefill(object())


@pytest.mark.host
@pytest.mark.model
def test_llama3_8b_prefill_chunk_size_override_applies_to_n150x4(monkeypatch):
    monkeypatch.setenv("MAX_PREFILL_CHUNK_SIZE", "16")

    assert _max_prefill_chunk_size(object()) == 16 * 1024


@pytest.mark.host
@pytest.mark.model
def test_llama3_8b_trace_prefill_lengths_match_tttv1_devices():
    assert _trace_prefill_supported_seq_lens("N150", 4 * 1024, 128 * 1024) == (128, 1024)
    assert _trace_prefill_supported_seq_lens("N300", 64 * 1024, 128 * 1024) == (
        128,
        1024,
        2048,
        4096,
        8192,
    )
    assert _trace_prefill_supported_seq_lens("T3K", 128 * 1024, 128 * 1024) == (
        128,
        1024,
        2048,
        4096,
        8192,
    )
    assert _trace_prefill_supported_seq_lens("N150x4", 4 * 1024, 128 * 1024) == (
        128,
        1024,
        2048,
        4096,
    )


@pytest.mark.host
@pytest.mark.model
def test_llama3_8b_trace_prefill_lengths_respect_model_limits():
    assert _trace_prefill_supported_seq_lens("N300", 4 * 1024, 128 * 1024) == (128, 1024, 2048, 4096)
    assert _trace_prefill_supported_seq_lens("T3K", 128 * 1024, 2048) == (128, 1024, 2048)


@pytest.mark.host
@pytest.mark.model
def test_llama3_8b_runtime_trace_gate_uses_supported_lengths():
    runtime_config = Llama3RuntimeConfig(
        model_name="Llama-3.1-8B-Instruct",
        model_cache_path="model_cache",
        max_prefill_chunk_size=64 * 1024,
        max_context_len=128 * 1024,
        max_seq_len=128 * 1024,
        trace_prefill_supported_seq_lens=(128, 1024, 2048, 4096, 8192),
    )

    assert runtime_config.can_enable_trace(8192)
    assert not runtime_config.can_enable_trace(16384)
    assert not runtime_config.can_enable_trace(8192, num_cached_tokens=128)


@pytest.mark.host
@pytest.mark.model
def test_should_pad_sampling_logits_rejects_non_positive_sampling_splits():
    # A sampling split count below one has no meaning: the per-device vocab
    # would be undefined. Fail loudly instead of silently declining to pad,
    # so a miscomputed split count cannot masquerade as "padding not needed".
    # See tt-metal #52444.
    for invalid_splits in (0, -1):
        with pytest.raises(ValueError, match="sampling_splits must be >= 1"):
            should_pad_sampling_logits_to_power_of_2(128256, invalid_splits)


@pytest.mark.host
@pytest.mark.model
def test_should_pad_sampling_logits_still_decides_valid_splits():
    # A non-power-of-two per-device vocab needs padding; a power-of-two does not.
    assert should_pad_sampling_logits_to_power_of_2(128256, 1) is True
    assert should_pad_sampling_logits_to_power_of_2(131072, 1) is False
