# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

import dataclasses
import inspect
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import create_autospec

import pytest
import torch
import ttnn

from tt_transformers.llm_runtime.config import PagedKVCacheConfig, TraceConfig
from tt_transformers.llm_runtime.lane_group import LaneGroupExecutor
from tt_transformers.llm_runtime.vllm_adapter import (
    NormalizedDecodeKwargs,
    NormalizedPrefillKwargs,
    VLLMAdapter,
    VLLMAdapterConfig,
)
from tt_transformers.llm_runtime.vllm_facade import CompilingVLLMGeneratorFacade, VLLMGeneratorFacade
from tt_transformers.models.llama3_8b import vllm_generator as llama3_generator_module
from tt_transformers.models.llama3_8b.hf_generator import Llama3Executor
from tt_transformers.models.llama3_8b.vllm_generator import Llama3Generator
from tt_transformers.models.llama33_70b import vllm_generator as llama70_generator_module
from tt_transformers.models.qwen2_7b.vllm_generator import Qwen2Generator
from tt_transformers.models.qwen3_32b import vllm_generator as qwen3_generator_module
from tt_transformers.models.qwen25_7b.vllm_generator import Qwen25Generator
from tt_transformers.models.qwen25_72b.vllm_generator import Qwen25_72BGenerator
from tt_transformers.models.qwen25_coder_32b.vllm_generator import Qwen25Coder32BGenerator


def _adapter(
    *,
    trace=None,
    paged_config=None,
    model_dtype=ttnn.bfloat8_b,
    request_state_fields=("prompt_tokens", "output_tokens", "slot_remap"),
):
    return VLLMAdapter(
        VLLMAdapterConfig.resolve(
            trace=trace or TraceConfig(mode="all"),
            paged_kv_cache=paged_config or PagedKVCacheConfig(block_size=32, max_num_blocks=128, dtype=ttnn.bfloat8_b),
            expected_num_layers=32,
            expected_kv_heads_per_device=8,
            expected_head_dim=128,
            model_kv_cache_dtype=model_dtype,
            request_state_fields=request_state_fields,
        )
    )


@pytest.mark.host
def test_config_resolves_canonical_static_policy_and_is_frozen(expect_error):
    trace = TraceConfig(mode="all")
    paged_kv_cache = PagedKVCacheConfig(block_size=32, max_num_blocks=128, dtype=ttnn.bfloat8_b)

    config = VLLMAdapterConfig.resolve(
        trace=trace,
        paged_kv_cache=paged_kv_cache,
        expected_num_layers=32.0,
        expected_kv_heads_per_device=8.0,
        expected_head_dim=128.0,
        model_kv_cache_dtype=[ttnn.bfloat8_b] * 32,
    )

    assert config.trace is trace
    assert config.paged_kv_cache is paged_kv_cache
    assert config.expected_num_layers == 32
    assert isinstance(config.expected_num_layers, int)
    assert config.expected_kv_heads_per_device == 8
    assert isinstance(config.expected_kv_heads_per_device, int)
    assert config.expected_head_dim == 128
    assert isinstance(config.expected_head_dim, int)
    assert config.model_kv_cache_dtypes == (ttnn.bfloat8_b,) * 32
    assert config.request_state_fields == ()
    with expect_error(dataclasses.FrozenInstanceError, "cannot assign to field"):
        config.expected_num_layers = 1
    with expect_error(ValueError, "expected_num_layers"):
        VLLMAdapterConfig(
            trace=trace,
            paged_kv_cache=paged_kv_cache,
            expected_num_layers=0,
            expected_kv_heads_per_device=8,
            expected_head_dim=128,
            model_kv_cache_dtypes=(ttnn.bfloat8_b,),
        )
    with expect_error(TypeError, "must be a tuple"):
        VLLMAdapterConfig(
            trace=trace,
            paged_kv_cache=paged_kv_cache,
            expected_num_layers=32,
            expected_kv_heads_per_device=8,
            expected_head_dim=128,
            model_kv_cache_dtypes=[ttnn.bfloat8_b],
        )


@pytest.mark.host
@pytest.mark.parametrize(
    ("overrides", "error_type", "message"),
    [
        ({"trace": object()}, TypeError, "TraceConfig"),
        ({"paged_kv_cache": object()}, TypeError, "PagedKVCacheConfig"),
        ({"expected_num_layers": 0}, ValueError, "positive integer"),
        ({"expected_num_layers": True}, ValueError, "positive integer"),
        ({"expected_kv_heads_per_device": 0}, ValueError, "positive integer"),
        ({"expected_kv_heads_per_device": -1}, ValueError, "positive integer"),
        ({"expected_kv_heads_per_device": True}, ValueError, "positive integer"),
        ({"expected_kv_heads_per_device": 8.5}, ValueError, "positive integer"),
        ({"expected_head_dim": -1}, ValueError, "positive integer"),
        ({"expected_head_dim": 0}, ValueError, "positive integer"),
        ({"expected_head_dim": True}, ValueError, "positive integer"),
        ({"expected_head_dim": 128.5}, ValueError, "positive integer"),
        ({"model_kv_cache_dtype": ()}, ValueError, "cannot be empty"),
        ({"model_kv_cache_dtype": (ttnn.bfloat8_b,) * 2}, ValueError, "one dtype per model layer"),
        ({"model_kv_cache_dtype": None}, TypeError, "model metadata"),
    ],
)
def test_config_rejects_inconsistent_static_inputs(overrides, error_type, message, expect_error):
    arguments = {
        "trace": TraceConfig(mode="all"),
        "paged_kv_cache": PagedKVCacheConfig(block_size=32, max_num_blocks=128, dtype=ttnn.bfloat8_b),
        "expected_num_layers": 32,
        "expected_kv_heads_per_device": 8,
        "expected_head_dim": 128,
        "model_kv_cache_dtype": ttnn.bfloat8_b,
    }

    with expect_error(error_type, message):
        VLLMAdapterConfig.resolve(**(arguments | overrides))


@pytest.mark.host
def test_config_requires_exact_static_policy_types(expect_error):
    class TraceConfigSubclass(TraceConfig):
        pass

    class PagedKVCacheConfigSubclass(PagedKVCacheConfig):
        pass

    arguments = {
        "trace": TraceConfig(mode="all"),
        "paged_kv_cache": PagedKVCacheConfig(block_size=32, max_num_blocks=128, dtype=ttnn.bfloat8_b),
        "expected_num_layers": 32,
        "model_kv_cache_dtype": ttnn.bfloat8_b,
    }

    with expect_error(TypeError, "TraceConfig"):
        VLLMAdapterConfig.resolve(**(arguments | {"trace": TraceConfigSubclass(mode="all")}))
    with expect_error(TypeError, "PagedKVCacheConfig"):
        VLLMAdapterConfig.resolve(
            **(
                arguments
                | {
                    "paged_kv_cache": PagedKVCacheConfigSubclass(
                        block_size=32,
                        max_num_blocks=128,
                        dtype=ttnn.bfloat8_b,
                    )
                }
            )
        )


@pytest.mark.host
def test_adapter_is_plain_orchestration_with_one_config_surface(expect_error):
    adapter = _adapter()

    assert tuple(inspect.signature(VLLMAdapter).parameters) == ("config",)
    assert vars(adapter) == {"config": adapter.config}
    with expect_error(TypeError, "VLLMAdapterConfig"):
        VLLMAdapter(config=None)


@pytest.mark.host
@pytest.mark.parametrize(
    ("method_name", "expected"),
    [
        (
            "normalize_prefill",
            [
                ("self", inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.empty),
                ("tokens", inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.empty),
                ("page_table", inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.empty),
                ("enable_trace", inspect.Parameter.KEYWORD_ONLY, inspect.Parameter.empty),
                ("prompt_lens", inspect.Parameter.KEYWORD_ONLY, None),
                ("start_pos", inspect.Parameter.KEYWORD_ONLY, None),
                ("empty_slots", inspect.Parameter.KEYWORD_ONLY, None),
                ("kv_cache", inspect.Parameter.KEYWORD_ONLY, None),
                ("sampling_params", inspect.Parameter.KEYWORD_ONLY, None),
                ("compatibility_kwargs", inspect.Parameter.KEYWORD_ONLY, None),
            ],
        ),
        (
            "normalize_decode",
            [
                ("self", inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.empty),
                ("tokens", inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.empty),
                ("start_pos", inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.empty),
                ("page_table", inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.empty),
                ("enable_trace", inspect.Parameter.KEYWORD_ONLY, inspect.Parameter.empty),
                ("kv_cache", inspect.Parameter.KEYWORD_ONLY, None),
                ("sampling_params", inspect.Parameter.KEYWORD_ONLY, None),
                ("reload_inputs", inspect.Parameter.KEYWORD_ONLY, True),
                ("reload_page_table", inspect.Parameter.KEYWORD_ONLY, False),
                ("reload_sampling_params", inspect.Parameter.KEYWORD_ONLY, False),
                ("reset_sampling_state", inspect.Parameter.KEYWORD_ONLY, False),
                ("defer_device_sampling", inspect.Parameter.KEYWORD_ONLY, False),
                ("read_from_device", inspect.Parameter.KEYWORD_ONLY, False),
                ("compatibility_kwargs", inspect.Parameter.KEYWORD_ONLY, None),
            ],
        ),
    ],
)
def test_normalizer_signatures_are_explicit(method_name, expected):
    parameters = inspect.signature(getattr(VLLMAdapter, method_name)).parameters

    assert [(name, parameter.kind, parameter.default) for name, parameter in parameters.items()] == expected


@pytest.mark.host
def test_normalized_typed_dicts_have_stable_key_order_and_optional_request_state():
    assert tuple(NormalizedPrefillKwargs.__annotations__) == (
        "tokens",
        "page_table",
        "prompt_lens",
        "start_pos",
        "empty_slots",
        "kv_cache",
        "sampling_params",
        "prompt_tokens",
        "output_tokens",
        "slot_remap",
    )
    assert NormalizedPrefillKwargs.__required_keys__ == frozenset(
        {"tokens", "page_table", "prompt_lens", "start_pos", "empty_slots", "kv_cache", "sampling_params"}
    )
    assert NormalizedPrefillKwargs.__optional_keys__ == frozenset({"prompt_tokens", "output_tokens", "slot_remap"})
    assert tuple(NormalizedDecodeKwargs.__annotations__) == (
        "tokens",
        "start_pos",
        "page_table",
        "kv_cache",
        "sampling_params",
        "reload_inputs",
        "reload_page_table",
        "reload_sampling_params",
        "reset_sampling_state",
        "prompt_tokens",
        "output_tokens",
        "slot_remap",
        "defer_device_sampling",
    )
    assert NormalizedDecodeKwargs.__required_keys__ == frozenset(
        {
            "tokens",
            "start_pos",
            "page_table",
            "kv_cache",
            "sampling_params",
            "reload_inputs",
            "reload_page_table",
            "reload_sampling_params",
            "reset_sampling_state",
        }
    )
    assert NormalizedDecodeKwargs.__optional_keys__ == frozenset(
        {"prompt_tokens", "output_tokens", "slot_remap", "defer_device_sampling"}
    )


@pytest.mark.host
def test_normalize_prefill_positional_call_without_mutating_caller_kwargs():
    adapter = _adapter()
    compatibility_kwargs = {
        "page_tables_per_layer": object(),
        "prompt_tokens": object(),
        "output_tokens": object(),
        "slot_remap": object(),
        "rope_deltas_all_users": object(),
    }

    normalized, enable_trace = adapter.normalize_prefill(
        [[1, 2, 3, 4], [5, 6, 0, 0]],
        [[0, 1], [2, 3]],
        enable_trace=True,
        prompt_lens=[4, 3],
        start_pos=[0, 1],
        sampling_params="sampling",
        compatibility_kwargs=compatibility_kwargs,
    )

    assert tuple(normalized) == tuple(NormalizedPrefillKwargs.__annotations__)
    assert normalized["tokens"].dtype == torch.long
    assert normalized["page_table"].dtype == torch.int32
    assert normalized["prompt_lens"].dtype == torch.long
    assert normalized["start_pos"].dtype == torch.long
    assert normalized["empty_slots"] is None
    assert normalized["kv_cache"] is None
    assert normalized["sampling_params"] == "sampling"
    assert normalized["prompt_tokens"] is compatibility_kwargs["prompt_tokens"]
    assert normalized["output_tokens"] is compatibility_kwargs["output_tokens"]
    assert normalized["slot_remap"] is compatibility_kwargs["slot_remap"]
    assert enable_trace is True
    assert tuple(compatibility_kwargs) == (
        "page_tables_per_layer",
        "prompt_tokens",
        "output_tokens",
        "slot_remap",
        "rope_deltas_all_users",
    )


@pytest.mark.host
def test_normalize_decode_converts_existing_tensors_and_flattens_column_tokens():
    adapter = _adapter(trace=TraceConfig(mode="decode_only"))

    normalized, enable_trace = adapter.normalize_decode(
        torch.tensor([[1], [2]], dtype=torch.int32),
        torch.tensor([3, 4], dtype=torch.int32),
        torch.tensor([[0], [1]], dtype=torch.int64),
        enable_trace=True,
        compatibility_kwargs={"slot_remap": [0, 1]},
    )

    assert tuple(normalized) == (
        "tokens",
        "start_pos",
        "page_table",
        "kv_cache",
        "sampling_params",
        "reload_inputs",
        "reload_page_table",
        "reload_sampling_params",
        "reset_sampling_state",
        "slot_remap",
    )
    assert normalized["tokens"].shape == (2,)
    assert normalized["tokens"].dtype == torch.long
    assert normalized["start_pos"].dtype == torch.long
    assert normalized["page_table"].dtype == torch.int32
    assert normalized["kv_cache"] is None
    assert normalized["sampling_params"] is None
    assert "prompt_tokens" not in normalized
    assert "output_tokens" not in normalized
    assert normalized["slot_remap"] == [0, 1]
    assert normalized["reload_inputs"] is True
    assert normalized["reload_page_table"] is False
    assert normalized["reload_sampling_params"] is False
    assert normalized["reset_sampling_state"] is False
    assert enable_trace is True


@pytest.mark.host
@pytest.mark.parametrize("method_name", ["normalize_prefill", "normalize_decode"])
@pytest.mark.parametrize(
    "compatibility_kwargs",
    (None, {"prompt_tokens": None, "output_tokens": None, "slot_remap": None}),
)
def test_normalize_omits_unsupplied_or_none_request_state(method_name, compatibility_kwargs):
    adapter = _adapter(trace=TraceConfig(mode="all"), request_state_fields=())
    args = (
        (torch.zeros((1, 1)), torch.zeros((1, 1)))
        if method_name == "normalize_prefill"
        else (torch.zeros(1), torch.zeros(1), torch.zeros((1, 1)))
    )

    normalized, _ = getattr(adapter, method_name)(
        *args,
        enable_trace=True,
        compatibility_kwargs=compatibility_kwargs,
    )

    assert not ({"prompt_tokens", "output_tokens", "slot_remap"} & normalized.keys())


class _NarrowQwenRequestTarget:
    def __init__(self):
        self.calls = []

    def prefill_forward(
        self,
        tokens,
        page_table,
        *,
        prompt_lens=None,
        start_pos=None,
        empty_slots=None,
        kv_cache=None,
        sampling_params=None,
        execution=None,
    ):
        self.calls.append(
            (
                "prefill",
                {
                    "tokens": tokens,
                    "page_table": page_table,
                    "prompt_lens": prompt_lens,
                    "start_pos": start_pos,
                    "empty_slots": empty_slots,
                    "kv_cache": kv_cache,
                    "sampling_params": sampling_params,
                    "execution": execution,
                },
            )
        )
        return "prefill"

    def decode_forward(
        self,
        tokens,
        start_pos,
        page_table,
        *,
        kv_cache=None,
        sampling_params=None,
        slot_remap=None,
        reload_inputs=True,
        reload_page_table=False,
        reload_sampling_params=False,
        reset_sampling_state=False,
        read_from_device=True,
        execution=None,
    ):
        self.calls.append(
            (
                "decode",
                {
                    "tokens": tokens,
                    "start_pos": start_pos,
                    "page_table": page_table,
                    "kv_cache": kv_cache,
                    "sampling_params": sampling_params,
                    "slot_remap": slot_remap,
                    "reload_inputs": reload_inputs,
                    "reload_page_table": reload_page_table,
                    "reload_sampling_params": reload_sampling_params,
                    "reset_sampling_state": reset_sampling_state,
                    "read_from_device": read_from_device,
                    "execution": execution,
                },
            )
        )
        return "decode"


@pytest.mark.host
@pytest.mark.parametrize(
    "generator_class",
    (Qwen2Generator, Qwen25Generator, Qwen25_72BGenerator, Qwen25Coder32BGenerator),
)
def test_qwen_generator_dispatch_keeps_decode_remap_without_sampling_history(generator_class):
    generator = object.__new__(generator_class)
    generator._adapter = _adapter(request_state_fields=())
    generator.target = _NarrowQwenRequestTarget()
    prefill_execution = object()
    decode_execution = object()
    generator._select_prefill_execution = lambda normalized, requested: prefill_execution
    generator._select_execution = lambda operation, requested: decode_execution

    request_state = {"prompt_tokens": object(), "output_tokens": object(), "slot_remap": [0]}
    assert generator.prefill_forward([[1]], [[0]], enable_trace=False, **request_state) == "prefill"
    assert generator.decode_forward([1], [0], [[0]], enable_trace=False, **request_state) == "decode"

    assert [name for name, _ in generator.target.calls] == ["prefill", "decode"]
    assert generator.target.calls[0][1]["execution"] is prefill_execution
    assert generator.target.calls[1][1]["execution"] is decode_execution
    assert generator.target.calls[1][1]["slot_remap"] == [0]


@pytest.mark.host
@pytest.mark.parametrize(
    "generator_module",
    (llama3_generator_module, llama70_generator_module, qwen3_generator_module),
)
def test_stateful_generator_adapter_reuses_executor_request_state_allowlist(monkeypatch, generator_module):
    request_state_fields = ("prompt_tokens", "output_tokens", "slot_remap")
    lane = SimpleNamespace(
        model=object(),
        config=SimpleNamespace(
            trace=TraceConfig(mode="decode_only"),
            paged_kv_cache=PagedKVCacheConfig(block_size=32, max_num_blocks=128, dtype=ttnn.bfloat8_b),
        ),
        _request_state_fields=request_state_fields,
    )
    monkeypatch.setattr(
        generator_module,
        "_model_kv_metadata",
        lambda model: ((ttnn.bfloat8_b,), 1, 1, 128),
    )

    adapter = generator_module._build_vllm_adapter(lane)

    assert adapter.config.request_state_fields == request_state_fields


@pytest.mark.host
@pytest.mark.parametrize(
    ("method_name", "args", "trace", "hint"),
    [
        (
            "normalize_prefill",
            (torch.zeros((1, 1)), torch.zeros((1, 1))),
            TraceConfig(mode="decode_only"),
            True,
        ),
        (
            "normalize_decode",
            (torch.zeros(1), torch.zeros(1), torch.zeros((1, 1))),
            TraceConfig(mode="none"),
            True,
        ),
    ],
)
def test_normalize_rejects_trace_hint_that_disagrees_with_static_policy(method_name, args, trace, hint, expect_error):
    adapter = _adapter(trace=trace)

    with expect_error(ValueError, "enable_trace"):
        getattr(adapter, method_name)(*args, enable_trace=hint)


@pytest.mark.host
def test_normalize_accepts_unselected_operation_with_available_trace_target():
    adapter = _adapter(trace=TraceConfig(mode="all"))

    _, enable_trace = adapter.normalize_prefill(
        torch.zeros((1, 1)),
        torch.zeros((1, 1)),
        enable_trace=False,
    )

    assert enable_trace is False


@pytest.mark.host
@pytest.mark.parametrize(
    ("mode", "prefill_enabled", "decode_enabled"),
    [
        ("none", False, False),
        ("decode_only", False, True),
        ("all", True, True),
    ],
)
def test_normalize_accepts_operation_specific_static_trace_policy(mode, prefill_enabled, decode_enabled):
    adapter = _adapter(trace=TraceConfig(mode=mode))

    _, normalized_prefill_trace = adapter.normalize_prefill(
        torch.zeros((1, 1)),
        torch.zeros((1, 1)),
        enable_trace=prefill_enabled,
    )
    _, normalized_decode_trace = adapter.normalize_decode(
        torch.zeros(1),
        torch.zeros(1),
        torch.zeros((1, 1)),
        enable_trace=decode_enabled,
    )

    assert normalized_prefill_trace is prefill_enabled
    assert normalized_decode_trace is decode_enabled


@pytest.mark.host
@pytest.mark.parametrize("hint", [None, "true", 1])
def test_normalize_requires_an_explicit_boolean_trace_selection(hint, expect_error):
    adapter = _adapter()

    with expect_error(TypeError, "enable_trace"):
        if hint is None:
            adapter.normalize_prefill(torch.zeros((1, 1)), torch.zeros((1, 1)))
        else:
            adapter.normalize_prefill(torch.zeros((1, 1)), torch.zeros((1, 1)), enable_trace=hint)


@pytest.mark.host
def test_normalize_rejects_duplicate_positional_and_keyword_argument(expect_error):
    adapter = _adapter()

    with expect_error(TypeError, "tokens"):
        adapter.normalize_prefill(
            torch.zeros((1, 1)),
            torch.zeros((1, 1)),
            tokens=torch.zeros((1, 1)),
            enable_trace=True,
        )


@pytest.mark.host
@pytest.mark.parametrize("method_name", ["normalize_prefill", "normalize_decode"])
def test_normalize_rejects_unknown_compatibility_keys(method_name, expect_error):
    adapter = _adapter()
    args = (
        (torch.zeros((1, 1)), torch.zeros((1, 1)))
        if method_name == "normalize_prefill"
        else (torch.zeros(1), torch.zeros(1), torch.zeros((1, 1)))
    )

    with expect_error(TypeError, "unexpected keyword argument 'unknown_plugin_field'"):
        getattr(adapter, method_name)(
            *args,
            enable_trace=True,
            compatibility_kwargs={"unknown_plugin_field": object()},
        )


def _signature_entries(method):
    return [
        (name, parameter.kind, parameter.default) for name, parameter in inspect.signature(method).parameters.items()
    ]


@pytest.mark.host
@pytest.mark.parametrize(
    ("method_name", "expected"),
    [
        (
            "compile_prefill",
            [
                ("self", inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.empty),
                ("tokens", inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.empty),
                ("page_table", inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.empty),
                ("enable_trace", inspect.Parameter.KEYWORD_ONLY, inspect.Parameter.empty),
                ("prompt_lens", inspect.Parameter.KEYWORD_ONLY, None),
                ("start_pos", inspect.Parameter.KEYWORD_ONLY, None),
                ("empty_slots", inspect.Parameter.KEYWORD_ONLY, None),
                ("kv_cache", inspect.Parameter.KEYWORD_ONLY, None),
                ("sampling_params", inspect.Parameter.KEYWORD_ONLY, None),
            ],
        ),
        (
            "compile_decode",
            [
                ("self", inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.empty),
                ("tokens", inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.empty),
                ("start_pos", inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.empty),
                ("page_table", inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.empty),
                ("enable_trace", inspect.Parameter.KEYWORD_ONLY, inspect.Parameter.empty),
                ("kv_cache", inspect.Parameter.KEYWORD_ONLY, None),
                ("sampling_params", inspect.Parameter.KEYWORD_ONLY, None),
                ("reload_inputs", inspect.Parameter.KEYWORD_ONLY, True),
                ("reload_page_table", inspect.Parameter.KEYWORD_ONLY, False),
                ("reload_sampling_params", inspect.Parameter.KEYWORD_ONLY, False),
                ("reset_sampling_state", inspect.Parameter.KEYWORD_ONLY, False),
            ],
        ),
        (
            "prefill_forward",
            [
                ("self", inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.empty),
                ("tokens", inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.empty),
                ("page_table", inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.empty),
                ("enable_trace", inspect.Parameter.KEYWORD_ONLY, inspect.Parameter.empty),
                ("prompt_lens", inspect.Parameter.KEYWORD_ONLY, None),
                ("start_pos", inspect.Parameter.KEYWORD_ONLY, None),
                ("empty_slots", inspect.Parameter.KEYWORD_ONLY, None),
                ("kv_cache", inspect.Parameter.KEYWORD_ONLY, None),
                ("sampling_params", inspect.Parameter.KEYWORD_ONLY, None),
                ("compatibility_kwargs", inspect.Parameter.VAR_KEYWORD, inspect.Parameter.empty),
            ],
        ),
        (
            "decode_forward",
            [
                ("self", inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.empty),
                ("tokens", inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.empty),
                ("start_pos", inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.empty),
                ("page_table", inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.empty),
                ("enable_trace", inspect.Parameter.KEYWORD_ONLY, inspect.Parameter.empty),
                ("kv_cache", inspect.Parameter.KEYWORD_ONLY, None),
                ("sampling_params", inspect.Parameter.KEYWORD_ONLY, None),
                ("reload_inputs", inspect.Parameter.KEYWORD_ONLY, True),
                ("reload_page_table", inspect.Parameter.KEYWORD_ONLY, False),
                ("reload_sampling_params", inspect.Parameter.KEYWORD_ONLY, False),
                ("reset_sampling_state", inspect.Parameter.KEYWORD_ONLY, False),
                ("read_from_device", inspect.Parameter.KEYWORD_ONLY, True),
                ("defer_device_sampling", inspect.Parameter.KEYWORD_ONLY, False),
                ("compatibility_kwargs", inspect.Parameter.VAR_KEYWORD, inspect.Parameter.empty),
            ],
        ),
        (
            "read_decode_output",
            [
                ("self", inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.empty),
                ("tt_out", inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.empty),
                ("async_read", inspect.Parameter.KEYWORD_ONLY, False),
            ],
        ),
        (
            "process_decode_output_host",
            [
                ("self", inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.empty),
                ("tt_out", inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.empty),
                ("is_tokens", inspect.Parameter.KEYWORD_ONLY, False),
            ],
        ),
        (
            "warmup_model_prefill",
            [
                ("self", inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.empty),
                ("kv_cache", inspect.Parameter.KEYWORD_ONLY, inspect.Parameter.empty),
                ("can_sample_on_device", inspect.Parameter.KEYWORD_ONLY, inspect.Parameter.empty),
                ("enable_trace", inspect.Parameter.KEYWORD_ONLY, inspect.Parameter.empty),
            ],
        ),
        (
            "warmup_model_decode",
            [
                ("self", inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.empty),
                ("kv_cache", inspect.Parameter.KEYWORD_ONLY, inspect.Parameter.empty),
                ("max_batch_size", inspect.Parameter.KEYWORD_ONLY, inspect.Parameter.empty),
                ("num_blocks", inspect.Parameter.KEYWORD_ONLY, inspect.Parameter.empty),
                ("can_sample_on_device", inspect.Parameter.KEYWORD_ONLY, inspect.Parameter.empty),
                ("enable_trace", inspect.Parameter.KEYWORD_ONLY, inspect.Parameter.empty),
                ("can_sample_device_grammar", inspect.Parameter.KEYWORD_ONLY, False),
            ],
        ),
    ],
)
def test_registered_generator_signatures_are_exact(method_name, expected):
    assert _signature_entries(getattr(Llama3Generator, method_name)) == expected


@pytest.mark.host
def test_registered_generator_sizing_signature_has_no_compatibility_bag():
    assert _signature_entries(Llama3Generator.get_max_tokens_all_users) == [
        ("model_name", inspect.Parameter.POSITIONAL_OR_KEYWORD, ""),
        ("num_devices", inspect.Parameter.POSITIONAL_OR_KEYWORD, 1),
        ("tt_data_parallel", inspect.Parameter.POSITIONAL_OR_KEYWORD, 1),
        ("max_model_len", inspect.Parameter.POSITIONAL_OR_KEYWORD, 0),
        ("max_num_seqs", inspect.Parameter.POSITIONAL_OR_KEYWORD, 1),
    ]


@pytest.mark.host
def test_registered_generator_compatibility_bags_exist_only_on_forward_methods():
    assert _variadic_keyword_methods(Llama3Generator) == {"prefill_forward", "decode_forward"}


def _variadic_keyword_methods(generator_class):
    # Walks inherited methods too: the delegation lives on the shared facade.
    return {
        method_name
        for method_name, method in inspect.getmembers(generator_class, inspect.isfunction)
        if any(
            parameter.kind is inspect.Parameter.VAR_KEYWORD
            for parameter in inspect.signature(method).parameters.values()
        )
    }


class _ExplicitGeneratorTarget:
    model = SimpleNamespace()
    model_args = object()
    mesh_device = object()
    cache_path = "cache"
    already_warmed_up_prefill = False
    eager_execution = object()
    traced_prefill_execution = object()
    traced_decode_execution = object()

    def __init__(self):
        self.calls = []

    def _record(self, method_name, arguments):
        self.calls.append(
            (
                method_name,
                {name: value for name, value in arguments.items() if name != "self"},
            )
        )

    def can_trace_prefill(
        self,
        *,
        tokens,  # ↓ Core request
        prompt_lens=None,  # ↓ Sequence metadata
        start_pos=None,
        empty_slots=None,  # ↓ Lane routing
    ):
        self._record("can_trace_prefill", locals())
        return True

    def compile_prefill(
        self,
        tokens,
        page_table,
        *,
        prompt_lens=None,  # ↓ Sequence metadata
        start_pos=None,
        empty_slots=None,  # ↓ Lane routing
        kv_cache=None,  # ↓ Borrowed resources
        sampling_params=None,  # ↓ Sampling
        prompt_tokens=None,  # ↓ Request-owned sampling state
        output_tokens=None,
        slot_remap=None,
        execution=None,  # ↓ Internal dispatch
    ):
        self._record("compile_prefill", locals())

    def compile_decode(
        self,
        tokens,
        start_pos,
        page_table,
        *,
        kv_cache=None,  # ↓ Borrowed resources
        sampling_params=None,  # ↓ Sampling
        prompt_tokens=None,  # ↓ Request-owned sampling state
        output_tokens=None,
        slot_remap=None,
        reload_inputs=True,
        reload_page_table=False,
        reload_sampling_params=False,
        reset_sampling_state=False,  # ↓ State transition
        execution=None,  # ↓ Internal dispatch
    ):
        self._record("compile_decode", locals())

    def prefill_forward(
        self,
        tokens,
        page_table,
        *,
        prompt_lens=None,  # ↓ Sequence metadata
        start_pos=None,
        empty_slots=None,  # ↓ Lane routing
        kv_cache=None,  # ↓ Borrowed resources
        sampling_params=None,  # ↓ Sampling
        prompt_tokens=None,  # ↓ Request-owned sampling state
        output_tokens=None,
        slot_remap=None,
        execution=None,  # ↓ Internal dispatch
    ):
        self._record("prefill_forward", locals())
        return "prefill"

    def decode_forward(
        self,
        tokens,
        start_pos,
        page_table,
        *,
        kv_cache=None,  # ↓ Borrowed resources
        sampling_params=None,  # ↓ Sampling
        prompt_tokens=None,  # ↓ Request-owned sampling state
        output_tokens=None,
        slot_remap=None,
        reload_inputs=True,
        reload_page_table=False,
        reload_sampling_params=False,
        reset_sampling_state=False,  # ↓ State transition
        read_from_device=True,  # ↓ Output policy
        execution=None,  # ↓ Internal dispatch
    ):
        self._record("decode_forward", locals())
        return "decode"


@pytest.mark.host
def test_registered_generator_compile_methods_normalize_and_select_execution():
    target = _ExplicitGeneratorTarget()
    generator = Llama3Generator(target, _adapter())
    tokens = torch.tensor([[1, 2]])
    page_table = torch.tensor([[0]])
    prompt_lens = torch.tensor([2])
    start_pos = torch.tensor([0])
    kv_cache = object()
    sampling_params = object()

    generator.compile_prefill(
        tokens,
        page_table,
        enable_trace=True,
        prompt_lens=prompt_lens,
        start_pos=start_pos,
        empty_slots=[0],
        kv_cache=kv_cache,
        sampling_params=sampling_params,
    )
    # The facade probes trace eligibility before it selects the prefill target.
    assert target.calls[0][0] == "can_trace_prefill"
    assert target.calls[1][0] == "compile_prefill"
    assert target.calls[1][1]["execution"] is target.traced_prefill_execution
    assert set(target.calls[1][1]) == set(NormalizedPrefillKwargs.__annotations__) | {"execution"}

    generator.compile_decode(
        tokens[:, 0],
        start_pos,
        page_table,
        enable_trace=True,
        kv_cache=kv_cache,
        sampling_params=sampling_params,
        reload_inputs=True,
        reload_sampling_params=True,
        reset_sampling_state=True,
    )
    assert target.calls[2][0] == "compile_decode"
    assert target.calls[2][1]["execution"] is target.traced_decode_execution
    assert set(target.calls[2][1]) == set(NormalizedDecodeKwargs.__annotations__) - {"defer_device_sampling"} | {
        "execution"
    }


@pytest.mark.host
def test_registered_generator_discards_allowlisted_compatibility_and_limits_trace_classification():
    target = _ExplicitGeneratorTarget()
    generator = Llama3Generator(target, _adapter())
    tokens = torch.tensor([[1, 2]])
    page_table = torch.tensor([[0]])
    prompt_lens = torch.tensor([2])
    start_pos = torch.tensor([0])
    kv_cache = object()
    sampling_params = object()

    assert (
        generator.prefill_forward(
            tokens,
            page_table,
            enable_trace=True,
            prompt_lens=prompt_lens,
            start_pos=start_pos,
            empty_slots=[0],
            kv_cache=kv_cache,
            sampling_params=sampling_params,
            page_tables_per_layer=object(),
        )
        == "prefill"
    )
    # The facade probes trace eligibility before it selects the prefill target.
    assert target.calls[0][0] == "can_trace_prefill"
    assert target.calls[1][0] == "prefill_forward"
    assert target.calls[1][1]["execution"] is target.traced_prefill_execution
    assert set(target.calls[1][1]) == set(NormalizedPrefillKwargs.__annotations__) | {"execution"}

    assert (
        generator.decode_forward(
            tokens[:, 0],
            start_pos,
            page_table,
            enable_trace=True,
            kv_cache=kv_cache,
            sampling_params=sampling_params,
            reload_inputs=True,
            reload_sampling_params=True,
            reset_sampling_state=True,
            read_from_device=False,
            slot_remap=[0],
        )
        == "decode"
    )
    assert target.calls[2][0] == "decode_forward"
    assert target.calls[2][1]["execution"] is target.traced_decode_execution
    assert target.calls[2][1]["read_from_device"] is False
    assert set(target.calls[2][1]) == set(NormalizedDecodeKwargs.__annotations__) - {"defer_device_sampling"} | {
        "execution",
        "read_from_device",
    }


@pytest.mark.host
@pytest.mark.parametrize(
    ("method_name", "args"),
    [
        ("prefill_forward", (torch.zeros((1, 1)), torch.zeros((1, 1)))),
        ("decode_forward", (torch.zeros(1), torch.zeros(1), torch.zeros((1, 1)))),
    ],
)
def test_registered_generator_rejects_unknown_compatibility_before_target_selection(
    method_name,
    args,
    expect_error,
):
    target = _ExplicitGeneratorTarget()
    generator = Llama3Generator(target, _adapter())

    with expect_error(TypeError, "unexpected keyword argument 'unknown_plugin_field'"):
        getattr(generator, method_name)(
            *args,
            enable_trace=True,
            unknown_plugin_field=object(),
        )

    assert target.calls == []


@pytest.mark.host
def test_registered_generator_rejects_unknown_nonforward_keywords(expect_error):
    with expect_error(TypeError, "unexpected keyword argument"):
        Llama3Generator.get_max_tokens_all_users(unknown_plugin_field=True)


@pytest.mark.host
def test_registered_generator_forwards_output_and_warmup_arguments_by_name():
    pending_output = object()
    read_events = [object()]
    target = create_autospec(Llama3Executor, instance=True)
    target.read_decode_output.return_value = pending_output, read_events
    target.process_decode_output_host.return_value = "tokens", "log-probs"
    generator = Llama3Generator(target, adapter=object())
    tt_out = object()
    kv_cache = object()

    assert generator.read_decode_output(tt_out, async_read=True) == (pending_output, read_events)
    target.read_decode_output.assert_called_once_with(tt_out=tt_out, async_read=True)
    assert generator.process_decode_output_host(pending_output, is_tokens=True) == ("tokens", "log-probs")
    target.process_decode_output_host.assert_called_once_with(tt_out=pending_output, is_tokens=True)

    generator.warmup_model_prefill(
        kv_cache=kv_cache,
        can_sample_on_device=True,
        enable_trace=False,
    )
    target.warmup_model_prefill.assert_called_once_with(
        kv_cache=kv_cache,
        can_sample_on_device=True,
        enable_trace=False,
    )
    generator.warmup_model_decode(
        kv_cache=kv_cache,
        max_batch_size=8,
        num_blocks=128,
        can_sample_on_device=False,
        enable_trace=True,
    )
    target.warmup_model_decode.assert_called_once_with(
        kv_cache=kv_cache,
        max_batch_size=8,
        num_blocks=128,
        can_sample_on_device=False,
        enable_trace=True,
    )


@pytest.mark.host
def test_resolve_legacy_kv_cache_returns_new_immutable_config():
    base = PagedKVCacheConfig(block_size=32, max_num_blocks=128, dtype=ttnn.bfloat8_b)
    adapter = _adapter(paged_config=base)

    resolved = adapter.resolve_legacy_kv_cache_config(
        (129, 8, 64, 128),
        torch.bfloat16,
        32,
    )

    assert resolved is not base
    assert base.num_blocks is None
    assert base.block_size == 32
    assert base.max_num_blocks == 128
    assert resolved.num_blocks == 129
    assert resolved.block_size == 64
    assert resolved.max_num_blocks == 129
    assert resolved.dtype == base.dtype
    assert resolved.memory_config == base.memory_config


@pytest.mark.host
@pytest.mark.parametrize(
    ("shape", "dtype", "num_layers", "message"),
    [
        ((64, 8, 0, 128), torch.bfloat16, 32, "block_size"),
        ((64, 4, 32, 128), torch.bfloat16, 32, "KV heads"),
        ((64, 8, 32, 64), torch.bfloat16, 32, "head dimension"),
        ((0, 8, 32, 128), torch.bfloat16, 32, "num_blocks"),
        ((64, 8, 32, 128), torch.float32, 32, "dtype"),
        ((64, 8, 32, 128), torch.bfloat16, 31, "layer count"),
    ],
)
def test_resolve_legacy_kv_cache_rejects_mismatched_vllm_spec(shape, dtype, num_layers, message, expect_error):
    adapter = _adapter()

    with expect_error((TypeError, ValueError), message):
        adapter.resolve_legacy_kv_cache_config(shape, dtype, num_layers)


@pytest.mark.host
def test_adapter_rejects_static_dtype_that_disagrees_with_model_owned_dtype(expect_error):
    with expect_error(ValueError, "model-owned"):
        _adapter(model_dtype=ttnn.bfloat16)


@pytest.mark.host
def test_adapter_requires_explicit_model_owned_dtype_metadata(expect_error):
    with expect_error(TypeError, "must be supplied from model metadata"):
        _adapter(model_dtype=None)


@pytest.mark.host
def test_bfloat4_model_dtype_uses_shared_bfloat16_torch_surrogate():
    config = PagedKVCacheConfig(
        block_size=32,
        max_num_blocks=128,
        dtype=ttnn.bfloat4_b,
    )
    adapter = _adapter(paged_config=config, model_dtype=ttnn.bfloat4_b)

    resolved = adapter.resolve_legacy_kv_cache_config(
        (64, 8, 32, 128),
        torch.bfloat16,
        32,
    )

    assert resolved.dtype == ttnn.bfloat4_b
    assert resolved.num_blocks == 64


@pytest.mark.host
def test_resolve_legacy_kv_cache_rejects_replacing_resolved_capacity(expect_error):
    adapter = _adapter(
        paged_config=PagedKVCacheConfig(
            block_size=32,
            max_num_blocks=128,
            dtype=ttnn.bfloat8_b,
            num_blocks=32,
        )
    )

    with expect_error(ValueError, "already resolved"):
        adapter.resolve_legacy_kv_cache_config((64, 8, 32, 128), torch.bfloat16, 32)


@pytest.mark.host
@pytest.mark.parametrize(
    "command", ("reload_inputs", "reload_page_table", "reload_sampling_params", "reset_sampling_state")
)
@pytest.mark.parametrize("value", (0, 1, None, "false"))
def test_decode_commands_require_actual_booleans(command, value, expect_error):
    with expect_error(TypeError, f"{command} must be bool"):
        _adapter().normalize_decode([1], [0], [[0]], enable_trace=True, **{command: value})


@pytest.mark.host
@pytest.mark.parametrize(
    ("commands", "message"),
    (
        ({"reload_inputs": True, "reload_page_table": True}, "mutually exclusive"),
        ({"reload_inputs": False, "reset_sampling_state": True}, "requires reload_inputs=True"),
        ({"reload_inputs": False}, "requires traced device sampling"),
    ),
)
def test_decode_rejects_unsupported_command_combinations(commands, message, expect_error):
    with expect_error(ValueError, message):
        _adapter().normalize_decode([1], [0], [[0]], enable_trace=True, **commands)


@pytest.mark.host
def test_decode_rejects_resident_inputs_without_trace(expect_error):
    with expect_error(ValueError, "requires traced device sampling"):
        _adapter().normalize_decode([1], [0], [[0]], sampling_params=object(), enable_trace=False, reload_inputs=False)


_V1_GENERATORS = (
    ("llama3_8b", "Llama3Generator"),
    ("llama32_1b", "Llama32_1BGenerator"),
    ("llama32_3b", "Llama32_3BGenerator"),
    ("llama33_70b", "Llama33_70BGenerator"),
    ("qwen2_7b", "Qwen2Generator"),
    ("qwen25_7b", "Qwen25Generator"),
    ("qwen25_72b", "Qwen25_72BGenerator"),
    ("qwen25_coder_32b", "Qwen25Coder32BGenerator"),
    ("qwen3_32b", "Qwen3_32BGenerator"),
    ("qwen3_coder_30b_a3b", "Qwen3Coder30BA3BGenerator"),
    ("mistral_7b", "Mistral7BGenerator"),
    ("phi4", "Phi4Generator"),
    ("deepseek_r1_distill_qwen_14b", "DeepSeekR1Qwen14BGenerator"),
)


@pytest.mark.host
@pytest.mark.parametrize(("model", "class_name"), _V1_GENERATORS)
@pytest.mark.parametrize(
    "commands",
    (
        {},
        {"reload_inputs": True, "reload_sampling_params": True, "reset_sampling_state": True},
        {"reload_inputs": False},
        {"reload_inputs": False, "reload_page_table": True},
        {"reload_inputs": False, "reload_sampling_params": True},
    ),
)
def test_every_generator_forwards_explicit_v1_commands(model, class_name, commands):
    generator_class = getattr(import_module(f"tt_transformers.models.{model}.vllm_generator"), class_name)
    target = _ExplicitGeneratorTarget()
    generator = generator_class(target, _adapter(request_state_fields=()))
    assert generator_class.decode_input_update_contract == 1
    # Every executor builds a SamplingState1D, so every generator applies
    # penalties on device. An absent key reads as True.
    assert generator_class.model_capabilities.get("supports_device_penalties", True) is True
    assert "reset_batch" not in inspect.signature(generator_class.decode_forward).parameters
    assert (
        generator.decode_forward(
            [1], [0], [[0]], sampling_params=object(), enable_trace=True, slot_remap=[0], **commands
        )
        == "decode"
    )
    name, actual = target.calls[-1]
    assert name == "decode_forward"
    defaults = dict(
        reload_inputs=True, reload_page_table=False, reload_sampling_params=False, reset_sampling_state=False
    )
    expected = defaults | commands
    assert {key: actual[key] for key in expected} == expected
    assert actual["slot_remap"] == [0]
    assert "reset_batch" not in actual


@pytest.mark.host
@pytest.mark.parametrize(("model", "class_name"), _V1_GENERATORS)
@pytest.mark.parametrize("reset_batch", (False, True))
def test_every_v1_generator_rejects_legacy_reset_batch(model, class_name, reset_batch, expect_error):
    generator_class = getattr(import_module(f"tt_transformers.models.{model}.vllm_generator"), class_name)
    target = _ExplicitGeneratorTarget()
    generator = generator_class(target, _adapter())
    with expect_error(TypeError, "unexpected keyword argument 'reset_batch'"):
        generator.decode_forward([1], [0], [[0]], enable_trace=True, reset_batch=reset_batch)
    assert target.calls == []


@pytest.mark.host
@pytest.mark.parametrize(("model", "class_name"), _V1_GENERATORS)
def test_every_v1_generator_forwards_remap_while_device_sampling_is_dormant(model, class_name):
    generator_class = getattr(import_module(f"tt_transformers.models.{model}.vllm_generator"), class_name)
    target = _ExplicitGeneratorTarget()
    generator = generator_class(target, _adapter(request_state_fields=()))
    remap = [1, 0]
    generator.decode_forward([1, 2], [4, 5], [[0], [1]], enable_trace=False, slot_remap=remap)
    _, actual = target.calls[-1]
    assert actual["slot_remap"] is remap
    assert actual["sampling_params"] is None
    assert actual["reload_inputs"] is True


_SHARED_FACADE_METHODS = (
    "model",
    "model_args",
    "mesh_device",
    "cache_path",
    "already_warmed_up_prefill",
    "get_max_tokens_all_users",
    "allocate_kv_cache",
    "prefill_forward",
    "decode_forward",
    "read_decode_output",
    "process_decode_output_host",
    "warmup_model_prefill",
    "warmup_model_decode",
    "cleanup",
    "_select_prefill_execution",
    "_select_execution",
)
_COMPILE_METHODS = ("compile_prefill", "compile_decode")
# A model overrides shared delegation only to wrap it; each entry calls super().
_FACADE_OVERRIDES = {"llama33_70b": {"cleanup"}}
_FACADES_WITHOUT_COMPILE = {"qwen25_72b", "qwen25_coder_32b", "qwen3_32b", "qwen3_coder_30b_a3b"}


@pytest.mark.host
@pytest.mark.parametrize(("model", "class_name"), _V1_GENERATORS)
def test_every_generator_delegates_through_the_shared_facade(model, class_name):
    # A keyword added to a shared method then reaches every served model at once.
    generator_class = getattr(import_module(f"tt_transformers.models.{model}.vllm_generator"), class_name)
    assert issubclass(generator_class, VLLMGeneratorFacade)

    overrides = _FACADE_OVERRIDES.get(model, set())
    for method_name in _SHARED_FACADE_METHODS:
        if method_name in overrides:
            assert method_name in vars(generator_class), method_name
        else:
            assert inspect.getattr_static(generator_class, method_name) is inspect.getattr_static(
                VLLMGeneratorFacade, method_name
            ), method_name

    has_compile = model not in _FACADES_WITHOUT_COMPILE
    assert issubclass(generator_class, CompilingVLLMGeneratorFacade) is has_compile
    for method_name in _COMPILE_METHODS:
        if has_compile:
            assert inspect.getattr_static(generator_class, method_name) is inspect.getattr_static(
                CompilingVLLMGeneratorFacade, method_name
            ), method_name
        else:
            assert not hasattr(generator_class, method_name), method_name

    # What stays per model: the capability declaration and construction.
    assert isinstance(vars(generator_class)["model_capabilities"], dict)
    assert "initialize_vllm_model" in vars(generator_class)
    assert generator_class.decode_input_update_contract == 1
    assert generator_class.requires_prefill_trace_warmup is True
    assert _variadic_keyword_methods(generator_class) == {"prefill_forward", "decode_forward"}


class _WarmupTarget:
    def __init__(self):
        self.calls = []

    def warmup_model_prefill(self, **kwargs):
        self.calls.append(("warmup_model_prefill", kwargs))
        return "prefill-warm"

    def warmup_model_decode(self, **kwargs):
        self.calls.append(("warmup_model_decode", kwargs))
        return "decode-warm"

    def cleanup(self):
        self.calls.append(("cleanup", {}))
        return "cleaned"


@pytest.mark.host
@pytest.mark.parametrize(("model", "class_name"), _V1_GENERATORS)
def test_every_generator_forwards_warmup_and_cleanup_verbatim(model, class_name):
    generator_class = getattr(import_module(f"tt_transformers.models.{model}.vllm_generator"), class_name)
    target = _WarmupTarget()
    generator = generator_class(target, _adapter(request_state_fields=()))
    prefill = {"kv_cache": "cache", "can_sample_on_device": True, "enable_trace": False}
    decode = {**prefill, "max_batch_size": 4, "num_blocks": 64}

    assert generator.warmup_model_prefill(**prefill) == "prefill-warm"
    assert generator.warmup_model_decode(**decode) == "decode-warm"
    assert generator.cleanup() == "cleaned"

    assert target.calls == [
        ("warmup_model_prefill", prefill),
        ("warmup_model_decode", decode),
        ("cleanup", {}),
    ]


class _GrammarTarget:
    """Records the device grammar calls a facade forwards to its executor."""

    eager_execution = "eager"
    traced_decode_execution = "traced-decode"
    device_grammar_enabled = True

    def __init__(self):
        self.calls = []

    def enable_device_grammar(self):
        self.calls.append(("enable_device_grammar", {}))

    def decode_forward(self, **kwargs):
        self.calls.append(("decode_forward", kwargs))
        return "payload"

    def sample_deferred_decode(self, payload, **kwargs):
        self.calls.append(("sample_deferred_decode", {"payload": payload, **kwargs}))
        return "tokens"

    def warmup_model_decode(self, **kwargs):
        self.calls.append(("warmup_model_decode", kwargs))


@pytest.mark.host
@pytest.mark.parametrize(("model", "class_name"), _V1_GENERATORS)
def test_every_generator_forwards_the_device_grammar_contract(model, class_name):
    """Each facade forwards the deferred decode, the sample call and the grammar warmup
    flag to its executor. Only a model that declares device grammar enables it, so an
    architecture class can advertise the capability for some of its checkpoints."""

    generator_class = getattr(import_module(f"tt_transformers.models.{model}.vllm_generator"), class_name)
    target = _GrammarTarget()
    generator = generator_class(target, _adapter(request_state_fields=()))
    tokens = torch.zeros(4, dtype=torch.long)
    page_table = torch.zeros((4, 2), dtype=torch.int32)

    declared = generator_class.model_capabilities.get("supports_device_grammar", False) is True
    generator.enable_device_grammar()
    assert generator.device_grammar_enabled is declared
    payload = generator.decode_forward(
        tokens,
        torch.zeros(4, dtype=torch.long),
        page_table,
        enable_trace=True,
        read_from_device=False,
        reload_inputs=False,
        defer_device_sampling=True,
    )
    sampled = generator.sample_deferred_decode(payload, sampling_params="params", grammar_bitmask="mask")
    generator.warmup_model_decode(
        kv_cache="cache",
        max_batch_size=4,
        num_blocks=64,
        can_sample_on_device=True,
        enable_trace=True,
        can_sample_device_grammar=True,
    )

    assert (payload, sampled) == ("payload", "tokens")
    assert [name for name, _ in target.calls] == [
        *(["enable_device_grammar"] if declared else []),
        "decode_forward",
        "sample_deferred_decode",
        "warmup_model_decode",
    ]
    decode = target.calls[-3][1]
    assert decode["defer_device_sampling"] is True
    assert decode["sampling_params"] is None
    assert decode["read_from_device"] is False
    assert decode["execution"] == "traced-decode"
    assert target.calls[-2][1] == {"payload": "payload", "sampling_params": "params", "grammar_bitmask": "mask"}
    assert target.calls[-1][1]["can_sample_device_grammar"] is True


class _GrammarLane(_GrammarTarget):
    """One data-parallel lane: grammar turns on only where its sampler can apply a mask."""

    def __init__(self, *, can_mask):
        super().__init__()
        self.can_mask = can_mask
        self.device_grammar_enabled = False
        self.model = SimpleNamespace(config=SimpleNamespace(max_batch_size=2))

    def enable_device_grammar(self):
        super().enable_device_grammar()
        self.device_grammar_enabled = self.can_mask


class _HostGrammarLlama3Generator(Llama3Generator):
    model_capabilities = {**Llama3Generator.model_capabilities, "supports_device_grammar": False}


@pytest.mark.host
@pytest.mark.parametrize(
    ("generator_class", "can_mask", "expected"),
    [
        pytest.param(Llama3Generator, (True, True), True, id="declared-every-lane"),
        pytest.param(Llama3Generator, (True, False), False, id="declared-one-lane-off"),
        pytest.param(_HostGrammarLlama3Generator, (True, True), False, id="not-declared"),
    ],
)
def test_a_lane_group_reports_grammar_only_when_declared_and_every_lane_enables(generator_class, can_mask, expected):
    """A lane group target serves device grammar only when the model declares it and
    every lane's sampler can apply a mask; otherwise the plugin keeps host grammar."""

    lanes = [_GrammarLane(can_mask=value) for value in can_mask]
    generator = generator_class(LaneGroupExecutor(lanes), _adapter(request_state_fields=()))
    declared = generator_class.model_capabilities["supports_device_grammar"]

    generator.enable_device_grammar()

    assert generator.device_grammar_enabled is expected
    assert [lane.calls for lane in lanes] == [[("enable_device_grammar", {})] if declared else []] * 2


@pytest.mark.host
def test_a_facade_over_a_lane_group_defers_and_samples_every_lane():
    lanes = [_GrammarLane(can_mask=True), _GrammarLane(can_mask=True)]
    generator = Llama3Generator(LaneGroupExecutor(lanes), _adapter(request_state_fields=()))
    generator.enable_device_grammar()

    payload = generator.decode_forward(
        torch.arange(4, dtype=torch.long),
        torch.zeros(4, dtype=torch.long),
        torch.zeros((4, 2), dtype=torch.int32),
        enable_trace=True,
        read_from_device=False,
        reload_inputs=False,
        defer_device_sampling=True,
    )
    sampled = generator.sample_deferred_decode(payload, sampling_params={"temperature": [0.0, 0.1, 0.2, 0.3]})

    assert sampled == ["tokens", "tokens"]
    for lane_idx, lane in enumerate(lanes):
        (_, deferred), (_, sample) = lane.calls[1:]
        assert deferred["defer_device_sampling"] is True and deferred["sampling_params"] is None
        assert deferred["tokens"].tolist() == [2 * lane_idx, 2 * lane_idx + 1]
        assert deferred["execution"] == "traced-decode"
        assert sample["payload"] == "payload"
        assert sample["sampling_params"] == {"temperature": [0.0, 0.1, 0.2, 0.3][2 * lane_idx : 2 * lane_idx + 2]}
        assert sample["grammar_bitmask"] is None


@pytest.mark.host
def test_a_declaring_model_needs_a_target_with_the_grammar_members():
    """A target without the grammar members fails loudly instead of turning the feature off."""

    generator = Llama3Generator(_WarmupTarget(), _adapter(request_state_fields=()))

    with pytest.raises(AttributeError, match="enable_device_grammar"):
        generator.enable_device_grammar()


@pytest.mark.host
@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"sampling_params": object()}, "requires sampling_params=None"),
        ({"read_from_device": True}, "requires sampling_params=None"),
        ({"defer_device_sampling": 1}, "must be bool"),
    ],
)
def test_deferred_decode_normalization_rejects_sampling_now(kwargs, error, expect_error):
    adapter = _adapter()
    request = {"enable_trace": True, "defer_device_sampling": True, **kwargs}
    with expect_error((TypeError, ValueError), error):
        adapter.normalize_decode(
            torch.zeros(4, dtype=torch.long), torch.zeros(4, dtype=torch.long), torch.zeros((4, 2)), **request
        )


@pytest.mark.host
def test_deferred_decode_normalization_allows_a_resident_step_without_sampling_params():
    adapter = _adapter()
    normalized, traced = adapter.normalize_decode(
        torch.zeros(4, dtype=torch.long),
        torch.zeros(4, dtype=torch.long),
        torch.zeros((4, 2)),
        enable_trace=True,
        reload_inputs=False,
        defer_device_sampling=True,
    )

    assert traced is True
    assert normalized["defer_device_sampling"] is True
    assert normalized["sampling_params"] is None
    assert normalized["reload_inputs"] is False
    with pytest.raises(ValueError, match="reload_inputs=False requires traced device sampling"):
        adapter.normalize_decode(
            torch.zeros(4, dtype=torch.long),
            torch.zeros(4, dtype=torch.long),
            torch.zeros((4, 2)),
            enable_trace=True,
            reload_inputs=False,
        )
