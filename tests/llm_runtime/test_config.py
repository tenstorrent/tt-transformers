# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

from dataclasses import FrozenInstanceError, fields

import pytest
import ttnn

from tt_transformers.llm_runtime import config as runtime_config
from tt_transformers.llm_runtime.config import PagedKVCacheConfig, PageTableLayout, TraceConfig, WarmupConfig
from tt_transformers.models.llama3_8b.hf_generator import Llama3ExecutorConfig


class _TraceConfigSubclass(TraceConfig):
    pass


def _paged_config(**overrides):
    kwargs = {
        "block_size": 32,
        "max_num_blocks": 1024,
        "dtype": ttnn.bfloat8_b,
    }
    kwargs.update(overrides)
    return PagedKVCacheConfig(**kwargs)


@pytest.mark.host
def test_executor_config_has_exact_static_policy_owners_and_is_frozen(expect_error):
    config = Llama3ExecutorConfig(
        trace=TraceConfig(mode="all"),
        warmup=WarmupConfig(),
        paged_kv_cache=_paged_config(),
        device_sampling_enabled=True,
    )

    assert [field.name for field in fields(config)] == [
        "trace",
        "warmup",
        "paged_kv_cache",
        "device_sampling_enabled",
        "sequential_prefill",
        "fixed_prefill_batch_sizes",
        "salt_duplicate_seeds",
        "allow_batched_prefill_with_device_sampling_for_diagnostics",
    ]
    assert not config.sequential_prefill
    assert config.salt_duplicate_seeds
    assert config.fixed_prefill_batch_sizes == ()
    assert not config.allow_batched_prefill_with_device_sampling_for_diagnostics
    forbidden = {
        "model",
        "mesh_device",
        "hf_model",
        "tokenizer",
        "dtype",
        "n_layers",
        "sampling_config",
        "sampling_output_dtype",
    }
    assert forbidden.isdisjoint(field.name for field in fields(config))
    assert not hasattr(runtime_config, "LLMGraphCompilerConfig")
    assert not hasattr(runtime_config, "LLMExecutorConfig")
    assert not hasattr(runtime_config, "Sampling1DConfig")
    with expect_error(FrozenInstanceError, ""):
        config.device_sampling_enabled = False


@pytest.mark.host
@pytest.mark.parametrize(
    ("field_name", "invalid_value"),
    [
        ("trace", WarmupConfig()),
        ("trace", _TraceConfigSubclass()),
        ("warmup", TraceConfig()),
        ("paged_kv_cache", WarmupConfig()),
    ],
)
def test_executor_config_rejects_non_exact_nested_config_types(field_name, invalid_value, expect_error):
    values = {
        "trace": TraceConfig(),
        "warmup": WarmupConfig(),
        "paged_kv_cache": _paged_config(),
        "device_sampling_enabled": False,
    }
    values[field_name] = invalid_value

    with expect_error(TypeError, rf"{field_name} must be exactly"):
        Llama3ExecutorConfig(**values)


@pytest.mark.host
@pytest.mark.parametrize(
    ("mode", "prefill", "decode"),
    [("none", False, False), ("decode_only", False, True), ("all", True, True)],
)
def test_trace_config_selects_static_coverage(mode, prefill, decode, expect_error):
    config = TraceConfig(mode=mode)

    assert config.prefill_enabled is prefill
    assert config.decode_enabled is decode
    with expect_error(FrozenInstanceError, ""):
        config.mode = "none"


@pytest.mark.host
def test_trace_config_rejects_unknown_mode(expect_error):
    with expect_error(ValueError, "Unsupported trace mode"):
        TraceConfig(mode="prefill_only")


@pytest.mark.host
def test_warmup_config_keeps_model_derived_defaults_and_is_deeply_immutable(expect_error):
    config = WarmupConfig()

    assert config.prefill_seq_lens is None
    assert config.prefill_batch_sizes == (1, 2, 4, 8, 16, 32)
    assert config.include_decode_top_k is False
    with expect_error(TypeError, "must be a tuple"):
        WarmupConfig(prefill_batch_sizes=[1, 2])


@pytest.mark.host
def test_paged_kv_config_has_plan_fields_and_resolved_capacity(expect_error):
    unresolved = _paged_config()
    resolved = _paged_config(num_blocks=512)

    assert [field.name for field in fields(unresolved)] == [
        "block_size",
        "max_num_blocks",
        "dtype",
        "memory_config",
        "num_blocks",
    ]
    assert unresolved.memory_config == ttnn.DRAM_MEMORY_CONFIG
    assert not unresolved.is_resolved()
    assert resolved.is_resolved()
    with expect_error(FrozenInstanceError, ""):
        resolved.num_blocks = 256


@pytest.mark.host
def test_paged_kv_config_rejects_invalid_capacity(expect_error):
    with expect_error(ValueError, "exceeds max_num_blocks"):
        _paged_config(num_blocks=1025)
    with expect_error(ValueError, "block_size"):
        _paged_config(block_size=0)


@pytest.mark.host
def test_page_table_layout_is_resolved_without_warmup_policy():
    layout = PageTableLayout.resolve(
        block_size=32,
        model_max_sequence_length=4096,
        physical_num_blocks=104,
        max_prefill_chunk_size=2048,
    )

    assert layout.raw_capacity_width == 104
    assert layout.decode_width == 104
    assert layout.prefill_width == 168


def _executor_layout(max_seq_len, *, chunk_cap=2048, physical_num_blocks=None):
    # The executors bound the prefill chunk by max_seq_len before resolving.
    return PageTableLayout.resolve(
        block_size=32,
        model_max_sequence_length=max_seq_len,
        physical_num_blocks=physical_num_blocks
        or runtime_config.fit_paged_kv_num_blocks(1, max_seq_len=max_seq_len, block_size=32),
        max_prefill_chunk_size=min(chunk_cap, max_seq_len),
    )


@pytest.mark.host
@pytest.mark.parametrize(
    ("max_seq_len", "chunk_cap", "physical_num_blocks", "widths"),
    [
        (1024, 2048, 32, (32, 64, 32)),
        (2048, 2048, 64, (64, 128, 64)),
        (4096, 2048, 4096, (128, 192, 128)),  # the executors' default sequence length and chunk cap
        (4096, 4096, 4096, (128, 256, 128)),
        (1025, 2048, 40, (33, 72, 40)),
        (1500, 2048, 48, (47, 96, 48)),  # 1500 is not a bucket: its longer prompts pad to 2048
        (3000, 4096, 96, (94, 192, 96)),
        (16384, 2048, 4096, (512, 576, 512)),
    ],
)
def test_page_table_layout_from_1024_tokens_up_pads_by_the_chunk_bound(
    max_seq_len, chunk_cap, physical_num_blocks, widths
):
    # Prefill program and trace signatures carry these widths, so an existing
    # configuration must resolve exactly these.
    layout = _executor_layout(max_seq_len, chunk_cap=chunk_cap, physical_num_blocks=physical_num_blocks)
    assert (layout.raw_capacity_width, layout.prefill_width, layout.decode_width) == widths


@pytest.mark.host
@pytest.mark.parametrize("block_size", [32, 64])
@pytest.mark.parametrize("chunk_bound", [1024, 1025, 1500, 2047, 2048, 3000, 4096, 6144, 8192])
def test_page_table_prefill_padding_is_the_chunk_bound_from_1024_tokens_up(block_size, chunk_bound):
    layout = PageTableLayout.resolve(
        block_size=block_size,
        model_max_sequence_length=131072,
        physical_num_blocks=131072 // block_size,
        max_prefill_chunk_size=chunk_bound,
    )
    padding_blocks = -(-(chunk_bound - 1) // block_size)
    assert layout.prefill_width == -(-(layout.raw_capacity_width + padding_blocks) // 8) * 8


@pytest.mark.host
@pytest.mark.parametrize(
    ("max_seq_len", "widths"),
    [
        (64, (2, 8, 8)),
        (128, (4, 8, 8)),
        (160, (5, 40, 8)),
        (500, (16, 48, 16)),
        (512, (16, 48, 16)),
        (768, (24, 56, 24)),
        (1000, (32, 64, 32)),
    ],
)
def test_page_table_layout_below_1024_tokens_holds_the_bucket_a_short_prompt_pads_to(max_seq_len, widths):
    # Every prompt of 129 to 1024 uncached tokens pads to the 1024 bucket, so
    # with max_seq_len below 1024 a prefill chunk can still run 1024 tokens
    # from a cached block. Prompts of at most 128 tokens pad to 128.
    layout = _executor_layout(max_seq_len)
    assert (layout.raw_capacity_width, layout.prefill_width, layout.decode_width) == widths
    bucket = 128 if max_seq_len <= 128 else 1024
    servable_length = layout.raw_capacity_width * layout.block_size
    assert layout.prefill_width * layout.block_size >= servable_length - layout.block_size + bucket


@pytest.mark.host
@pytest.mark.parametrize(
    ("max_seq_len", "physical_num_blocks", "decode_width"),
    [
        (1500, 47, 48),  # one sequence's blocks, with max_seq_len not a multiple of 256
        (4096, 100, 104),  # a cache smaller than one sequence, not a multiple of 8
    ],
)
def test_page_table_layout_refuses_a_cache_narrower_than_the_decode_page_table(
    max_seq_len, physical_num_blocks, decode_width, expect_error
):
    # The paged-cache update refuses a page table wider than the cache, so every
    # decode step would fail on device. Refuse the geometry at load instead.
    with expect_error(ValueError, f"has {physical_num_blocks} blocks, fewer than the {decode_width}-block") as raised:
        PageTableLayout.resolve(
            block_size=32,
            model_max_sequence_length=max_seq_len,
            physical_num_blocks=physical_num_blocks,
            max_prefill_chunk_size=2048,
        )
    assert f"Allocate at least {decode_width} blocks" in str(raised.value)

    layout = PageTableLayout.resolve(
        block_size=32,
        model_max_sequence_length=max_seq_len,
        physical_num_blocks=decode_width,
        max_prefill_chunk_size=2048,
    )
    assert layout.decode_width == decode_width


@pytest.mark.host
@pytest.mark.parametrize(
    ("num_blocks", "max_seq_len", "expected"),
    [
        (47, 1500, 48),  # batch 1, max_seq_len not a multiple of 256: raised to the decode width
        (94, 1500, 94),  # batch 2 already fits
        (48, 1500, 48),
        (128, 4096, 128),  # every default max_seq_len is a multiple of 256
        (129, 4096, 129),  # vLLM's one-block-per-user headroom is left alone
        (4, 128, 8),
    ],
)
def test_fit_paged_kv_num_blocks_only_raises_counts_the_decode_page_table_would_overflow(
    num_blocks, max_seq_len, expected
):
    fitted = runtime_config.fit_paged_kv_num_blocks(num_blocks, max_seq_len=max_seq_len, block_size=32)
    assert fitted == expected
    PageTableLayout.resolve(
        block_size=32, model_max_sequence_length=max_seq_len, physical_num_blocks=fitted, max_prefill_chunk_size=2048
    )
