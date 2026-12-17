# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import importlib
import inspect
from collections.abc import Sequence
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from loguru import logger

from tt_transformers.llm_runtime.config import PageTableLayout, TraceConfig, WarmupConfig, fit_paged_kv_num_blocks
from tt_transformers.llm_runtime.decode import DecodeRuntimeConfig
from tt_transformers.llm_runtime.output_reader import OutputReader
from tt_transformers.llm_runtime.prefill.config import PrefillRuntimeConfig
from tt_transformers.llm_runtime.prefill.plan import _padded_prefill_length, _plan_prefill_requests
from tt_transformers.llm_runtime.program_compiler import CompiledProgram, OutputSpec, ProgramKey
from tt_transformers.llm_runtime.warmup import (
    CoverageAlias,
    WarmupCoordinator,
    WarmupCoordinatorConfig,
    _build_plan,
    _resolve_coverage_manifest,
    _warmup_sampling_params,
    resolve_prefill_warmup_seq_lens,
    topk_warmup_sampling_variants,
)
from tt_transformers.modules.sampling.params import prepare_sampling_params

# Every bucket up to the fixtures' 2048 chunk cap: under trace, warmup must prepare each one.
LADDER = (128, 1024, 2048)


class RecordingExecution:
    def __init__(self, events=None):
        self.prefill_calls = []
        self.decode_calls = []
        self.events = events if events is not None else []
        self.fail_decode_call = None
        self.prefill_replays = []

    def compile_prefill(
        self,
        *,
        tokens: torch.Tensor,  # ↓ Core request
        page_table: torch.Tensor,
        prompt_lens: torch.Tensor | None = None,  # ↓ Sequence metadata
        start_pos: torch.Tensor | None = None,
        empty_slots: Sequence[int] | None = None,  # ↓ Lane routing
        sampling_params: Any = None,  # ↓ Sampling
    ) -> None:
        self.events.append("compile_prefill")
        self.prefill_calls.append(
            {
                "tokens": tokens,
                "page_table": page_table,
                "prompt_lens": prompt_lens,
                "start_pos": start_pos,
                "empty_slots": empty_slots,
                "sampling_params": sampling_params,
            }
        )

    def compile_decode(
        self,
        *,
        tokens: torch.Tensor,  # ↓ Core request
        start_pos: torch.Tensor,
        page_table: torch.Tensor,
        sampling_params: Any = None,  # ↓ Sampling
        reset_batch: bool = False,  # ↓ State transition
    ) -> None:
        call = len(self.decode_calls) + 1
        self.events.append("compile_decode")
        if call == self.fail_decode_call:
            self.fail_decode_call = None
            raise RuntimeError("decode compile failed")
        self.decode_calls.append(
            {
                "tokens": tokens,
                "start_pos": start_pos,
                "page_table": page_table,
                "sampling_params": sampling_params,
                "reset_batch": reset_batch,
            }
        )

    def prefill_forward(
        self,
        *,
        tokens: torch.Tensor,  # ↓ Core request
        page_table: torch.Tensor,
        prompt_lens: torch.Tensor | None = None,  # ↓ Sequence metadata
        start_pos: torch.Tensor | None = None,
        empty_slots: Sequence[int] | None = None,  # ↓ Lane routing
        sampling_params: Any = None,  # ↓ Sampling
    ) -> None:
        self.events.append("prefill_replay")
        self.prefill_replays.append(
            {
                "tokens": tokens,
                "page_table": page_table,
                "prompt_lens": prompt_lens,
                "start_pos": start_pos,
                "empty_slots": empty_slots,
                "sampling_params": sampling_params,
            }
        )


class RecordingTraceCompiler:
    def __init__(self, events=None):
        self.calls = 0
        self.events = events if events is not None else []

    def capture_all(self):
        self.events.append("capture")
        self.calls += 1


class Mesh:
    shape = (1, 1)


def make_runtime_configs(
    *,
    sampling=True,
    num_devices=1,
    native_sampling_state=False,
    lane_capacity=4,
    allow_force_argmax=True,
    page_table_layout=None,
    sampling_config=None,
    model=None,
    max_prefill_chunk_size=2048,
    can_enable_trace=None,
):
    mesh = Mesh()
    mesh.shape = (1, num_devices)
    sampling_config = sampling_config or SimpleNamespace(
        allow_force_argmax=allow_force_argmax,
        max_top_k=32,
    )
    sampling_config.max_batch_size = lane_capacity
    model = model or SimpleNamespace(
        config=SimpleNamespace(max_batch_size=lane_capacity, mesh_device=mesh, num_devices=num_devices),
        sampling=SimpleNamespace(
            config=sampling_config,
            decode_forward=lambda logits,
            *,
            k=None,
            p=None,
            temp=None,
            seeds=None,
            tt_out_tok=None,
            enable_log_probs=False: None,
        ),
        vocab_size=128,
    )
    mesh = model.config.mesh_device
    state_controller = (
        SimpleNamespace(sampling=model.sampling, admit=lambda *args: None, decode_forward=lambda *args: None)
        if native_sampling_state
        else None
    )
    sampling_state = object() if native_sampling_state else None
    layout = page_table_layout or PageTableLayout(
        block_size=32,
        raw_capacity_width=128,
        prefill_width=192,
        decode_width=128,
    )
    output_reader = OutputReader(mesh)
    return (
        PrefillRuntimeConfig.resolve(
            model=model,
            output_reader=output_reader,
            page_table_layout=layout,
            max_batch_size=lane_capacity,
            max_prefill_chunk_size=max_prefill_chunk_size,
            device_sampling_enabled=sampling,
            sampling_state_controller=state_controller,
            sampling_state=sampling_state,
            can_enable_trace=can_enable_trace or (lambda _sequence_length, _num_cached_tokens: True),
        ),
        DecodeRuntimeConfig.resolve(
            model=model,
            output_reader=output_reader,
            lane_capacity=lane_capacity,
            page_table_layout=layout,
            device_sampling_enabled=sampling,
            sampling_state_controller=state_controller,
            sampling_state=sampling_state,
        ),
    )


def make_coordinator(
    *,
    trace_mode="all",
    sampling=True,
    num_devices=1,
    native_sampling_state=False,
    warmup_config=None,
    sequence_lengths=(128, 1024, 2048),
    lane_capacity=4,
    execution=None,
    trace_compiler=None,
    events=None,
    allow_force_argmax=True,
    page_table_layout=None,
    sampling_config=None,
    eager_execution=None,
    max_prefill_chunk_size=2048,
    can_enable_trace=None,
    penalty_state=True,
    sequential_prefill=False,
    fixed_prefill_batch_sizes=(),
):
    events = events if events is not None else []
    execution = execution or RecordingExecution(events)
    if trace_compiler is None and trace_mode != "none":
        trace_compiler = RecordingTraceCompiler(events)
    sampling_calls = []
    bound_calls = []

    def ensure_sampling():
        events.append("sampling")
        sampling_calls.append(True)

    def validate_bound(value):
        bound_calls.append(value)

    layout = page_table_layout or PageTableLayout(
        block_size=32,
        raw_capacity_width=128,
        prefill_width=192,
        decode_width=128,
    )
    prefill_config, decode_config = make_runtime_configs(
        sampling=sampling,
        num_devices=num_devices,
        native_sampling_state=native_sampling_state,
        lane_capacity=lane_capacity,
        allow_force_argmax=allow_force_argmax,
        page_table_layout=layout,
        sampling_config=sampling_config,
        max_prefill_chunk_size=max_prefill_chunk_size,
        can_enable_trace=can_enable_trace,
    )
    if sampling and penalty_state:
        # A runtime that owns device penalty state, as the executors with a SamplingState1D do.
        controller = SimpleNamespace(sampling=prefill_config.model.sampling, admit=lambda *args, **kwargs: None)
        prefill_config = replace(prefill_config, sampling_state_controller=controller, sampling_state=object())
    if sequential_prefill:
        prefill_config = replace(prefill_config, disable_batched_prefill=True)
    if fixed_prefill_batch_sizes:
        prefill_config = replace(
            prefill_config,
            supports_batched_prefill=True,
            max_prefill_batch_size=32,
            fixed_prefill_batch_sizes=fixed_prefill_batch_sizes,
        )
    eager = eager_execution or execution
    eager.prefill = SimpleNamespace(config=prefill_config)
    eager.decode = SimpleNamespace(config=decode_config)
    execution.eager_executor = eager
    execution.trace_compiler = trace_compiler

    coordinator = WarmupCoordinator(
        config=WarmupCoordinatorConfig.resolve(
            warmup=warmup_config or WarmupConfig(),
            trace=TraceConfig(trace_mode),
            prefill=prefill_config,
            decode=decode_config,
            prefill_sequence_lengths=sequence_lengths,
        ),
        execution=execution,
        ensure_sampling_buffers=ensure_sampling,
        validate_bound_cache=validate_bound,
    )
    return coordinator, execution, trace_compiler, sampling_calls, bound_calls, events


@pytest.mark.host
@pytest.mark.parametrize(
    ("method_name", "parameter_names"),
    [
        ("warmup_prefill", ("self", "kv_cache", "can_sample_on_device", "enable_trace")),
        (
            "warmup_decode",
            (
                "self",
                "kv_cache",
                "max_batch_size",
                "num_blocks",
                "can_sample_on_device",
                "enable_trace",
                "can_sample_device_grammar",
            ),
        ),
    ],
)
def test_warmup_signatures_match_registered_plugin_contract(method_name, parameter_names):
    parameters = inspect.signature(getattr(WarmupCoordinator, method_name)).parameters

    assert tuple(parameters) == parameter_names
    assert parameters["self"].kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
    optional = {"can_sample_device_grammar": False}
    for name in parameter_names[1:]:
        assert parameters[name].kind is inspect.Parameter.KEYWORD_ONLY
        assert parameters[name].default is optional.get(name, inspect.Parameter.empty)


@pytest.mark.host
def test_registered_plugin_warmup_calls_validate_cache_without_forwarding_it():
    cache = object()
    coordinator, execution, _, _, bound_calls, _ = make_coordinator(
        trace_mode="none",
        sampling=False,
        warmup_config=WarmupConfig(prefill_seq_lens=(128,), prefill_batch_sizes=(1,)),
        sequence_lengths=(128,),
        lane_capacity=1,
    )
    prefill_kwargs = {
        "kv_cache": cache,
        "can_sample_on_device": False,
    }
    decode_kwargs = {
        "kv_cache": cache,
        "max_batch_size": 1,
        "num_blocks": 8,
        "can_sample_on_device": False,
    }

    coordinator.warmup_prefill(enable_trace=False, **prefill_kwargs)
    coordinator.warmup_decode(enable_trace=False, **decode_kwargs)

    assert coordinator.coverage_manifest is None
    assert bound_calls == [cache, cache]
    assert all(
        tuple(call) == ("tokens", "page_table", "prompt_lens", "start_pos", "empty_slots", "sampling_params")
        for call in execution.prefill_calls
    )
    assert all(
        tuple(call) == ("tokens", "start_pos", "page_table", "sampling_params", "reset_batch")
        for call in execution.decode_calls
    )


@pytest.mark.host
@pytest.mark.parametrize(
    ("method_name", "plugin_kwargs", "unexpected_name"),
    [
        (
            "warmup_prefill",
            {"kv_cache": "cache", "can_sample_on_device": False, "enable_trace": False},
            "greedy_only",
        ),
        (
            "warmup_decode",
            {
                "kv_cache": "cache",
                "max_batch_size": 1,
                "num_blocks": 8,
                "can_sample_on_device": False,
                "enable_trace": False,
            },
            "read_from_device",
        ),
    ],
)
def test_warmup_contract_rejects_unregistered_plugin_keywords(
    method_name,
    plugin_kwargs,
    unexpected_name,
    expect_error,
):
    coordinator, *_ = make_coordinator(trace_mode="none", sampling=False, lane_capacity=1)
    plugin_kwargs[unexpected_name] = False

    with expect_error(TypeError, unexpected_name):
        getattr(coordinator, method_name)(**plugin_kwargs)


@pytest.mark.host
def test_configured_prefill_lengths_override_model_supported_defaults():
    coordinator, execution, *_ = make_coordinator(
        trace_mode="none",
        warmup_config=WarmupConfig(prefill_seq_lens=(1024,), prefill_batch_sizes=(1,)),
        sequence_lengths=(128, 1024),
        sampling=False,
    )

    coordinator.warmup_prefill(kv_cache="cache", enable_trace=False, can_sample_on_device=False)

    regular_lengths = [int(call["tokens"].shape[-1]) for call in execution.prefill_calls if call["start_pos"] is None]
    assert regular_lengths == [1024]


@pytest.mark.host
@pytest.mark.parametrize(
    ("sequence_lengths", "message"),
    [
        ((), "non-empty tuple"),
        ((True,), "positive integers"),
        ((128, 128), "unique"),
    ],
)
def test_model_supported_prefill_lengths_are_validated_once(sequence_lengths, message, expect_error):
    with expect_error(ValueError, message):
        make_coordinator(sequence_lengths=sequence_lengths)


@pytest.mark.host
def test_sampler_argmax_capability_is_resolved_once():
    class SamplingConfig:
        reads = 0
        max_top_k = 32

        @property
        def allow_force_argmax(self):
            self.reads += 1
            return True

    sampling_config = SamplingConfig()
    coordinator, *_ = make_coordinator(sampling_config=sampling_config)
    resolved_reads = sampling_config.reads

    coordinator.warmup_prefill(kv_cache="cache", enable_trace=False, can_sample_on_device=True)
    coordinator.warmup_decode(
        kv_cache="cache",
        enable_trace=False,
        max_batch_size=4,
        num_blocks=8,
        can_sample_on_device=True,
    )

    assert sampling_config.reads == resolved_reads


@pytest.mark.host
def test_page_table_layout_can_be_reconfigured_only_before_use(expect_error):
    coordinator, execution, *_ = make_coordinator(
        warmup_config=WarmupConfig(prefill_seq_lens=LADDER, prefill_batch_sizes=(1,)),
        sampling=False,
    )
    final_layout = PageTableLayout(
        block_size=32,
        raw_capacity_width=4,
        prefill_width=64,
        decode_width=8,
    )

    coordinator.configure_page_table_layout(final_layout)
    assert coordinator.config.page_table_layout is final_layout
    coordinator.warmup_prefill(kv_cache="cache", enable_trace=False, can_sample_on_device=False)

    # The 128-token layout fits a cached prompt only at bucket 128: a one-block
    # prefix plus up to 96 more tokens, which pad to 128. (Warmup clamps the
    # prompt by the construction-time ceiling, so it is built at 32 + 128 here.)
    cached = [call for call in execution.prefill_calls if call["start_pos"] is not None]
    assert [int(call["start_pos"][0]) for call in cached] == [32]
    assert _padded_prefill_length(int(cached[0]["tokens"].shape[-1]) - 32) == 128
    with expect_error(RuntimeError, "configuration is sealed"):
        coordinator.configure_page_table_layout(final_layout)


@pytest.mark.host
def test_explicit_configuration_seal_precedes_physical_kv_allocation(expect_error):
    coordinator, *_ = make_coordinator()
    coordinator.seal_configuration()

    with expect_error(RuntimeError, "configuration is sealed"):
        coordinator.configure_page_table_layout(
            PageTableLayout(
                block_size=32,
                raw_capacity_width=64,
                prefill_width=128,
                decode_width=64,
            )
        )


@pytest.mark.host
def test_page_table_layout_reconfiguration_requires_immutable_layout(expect_error):
    coordinator, *_ = make_coordinator()

    with expect_error(TypeError, "PageTableLayout"):
        coordinator.configure_page_table_layout(SimpleNamespace(block_size=32))


@pytest.mark.host
def test_resolved_config_is_frozen_and_owns_both_coverage_plans(expect_error):
    coordinator, *_ = make_coordinator(
        warmup_config=WarmupConfig(prefill_seq_lens=LADDER, prefill_batch_sizes=(1,)),
        lane_capacity=2,
    )

    assert coordinator.config.eager_plan.decode == (coordinator.config.eager_plan.decode[0],)
    assert [(case.sampling_path, case.penalties) for case in coordinator.config.sampled_plan.decode] == [
        ("logits", False),
        ("argmax", False),
        ("argmax", True),
    ]
    with expect_error(AttributeError, "cannot assign"):
        coordinator.config.lane_batch_size = 4


@pytest.mark.host
def test_direct_config_construction_rejects_inconsistent_derived_plan(expect_error):
    coordinator, *_ = make_coordinator()

    with expect_error(ValueError, "plans must match"):
        replace(coordinator.config, eager_plan=coordinator.config.sampled_plan)


@pytest.mark.host
@pytest.mark.parametrize(
    ("mismatch", "message"),
    [
        ("model", "share one model"),
        ("layout", "share one page-table layout"),
        ("lane", "share one lane capacity"),
        ("sampling", "share device-sampling policy"),
        ("argmax", "share force-argmax capability"),
        ("raw_ceiling", "share one page-table layout ceiling"),
        ("decode_ceiling", "share one page-table layout ceiling"),
    ],
)
def test_resolution_rejects_inconsistent_runtime_configs(mismatch, message, expect_error):
    prefill, decode = make_runtime_configs()
    if mismatch == "model":
        _, decode = make_runtime_configs()
    elif mismatch == "layout":
        decode = decode.with_page_table_layout(PageTableLayout(32, 64, 128, 64))
    elif mismatch == "lane":
        decode = DecodeRuntimeConfig.resolve(
            model=prefill.model,
            output_reader=prefill.output_reader,
            lane_capacity=2,
            page_table_layout=prefill.page_table_layout,
            device_sampling_enabled=True,
        )
    elif mismatch == "sampling":
        decode = DecodeRuntimeConfig.resolve(
            model=prefill.model,
            output_reader=prefill.output_reader,
            lane_capacity=prefill.max_batch_size,
            page_table_layout=prefill.page_table_layout,
            device_sampling_enabled=False,
        )
    elif mismatch == "argmax":
        prefill.model.sampling.config.allow_force_argmax = False
        decode = DecodeRuntimeConfig.resolve(
            model=prefill.model,
            output_reader=prefill.output_reader,
            lane_capacity=prefill.max_batch_size,
            page_table_layout=prefill.page_table_layout,
            device_sampling_enabled=True,
        )
    elif mismatch == "raw_ceiling":
        ceiling = prefill.page_table_layout_ceiling
        prefill = replace(
            prefill,
            page_table_layout_ceiling=replace(
                ceiling,
                raw_capacity_width=ceiling.raw_capacity_width + 1,
                decode_width=ceiling.decode_width + 8,
            ),
        )
    else:
        ceiling = prefill.page_table_layout_ceiling
        prefill = replace(
            prefill,
            page_table_layout_ceiling=replace(ceiling, decode_width=ceiling.decode_width + 8),
        )

    with expect_error(ValueError, message):
        WarmupCoordinatorConfig.resolve(
            warmup=WarmupConfig(),
            trace=TraceConfig("all"),
            prefill=prefill,
            decode=decode,
            prefill_sequence_lengths=(128,),
        )


@pytest.mark.host
def test_constructor_rejects_execution_disagreement_with_resolved_config(expect_error):
    coordinator, execution, *_ = make_coordinator()
    config = coordinator.config
    execution.prefill.config = replace(
        execution.prefill.config,
        page_table_layout=PageTableLayout(32, 64, 128, 64),
    )

    with expect_error(ValueError, "warmup config page-table layout"):
        WarmupCoordinator(
            config=config,
            execution=execution,
            ensure_sampling_buffers=lambda: None,
            validate_bound_cache=lambda _: None,
        )


@pytest.mark.host
def test_runtime_does_not_copy_static_config_fields():
    coordinator, *_ = make_coordinator()

    assert {
        "page_table_layout",
        "prefill_sequence_lengths",
        "lane_batch_size",
        "device_sampling_enabled",
        "allow_force_argmax",
        "prime_q128_tile_ends",
        "prefill_trace_enabled",
        "decode_trace_enabled",
        "eager_plan",
        "sampled_plan",
    }.isdisjoint(vars(coordinator))


@pytest.mark.host
def test_layout_replacement_is_immutable_bounded_and_rebuilds_coverage(expect_error):
    coordinator, *_ = make_coordinator(
        warmup_config=WarmupConfig(prefill_seq_lens=LADDER, prefill_batch_sizes=(1,)),
        page_table_layout=PageTableLayout(32, 128, 192, 128),
    )
    original = coordinator.config
    replacement = PageTableLayout(32, 4, 64, 8)

    coordinator.configure_page_table_layout(replacement)

    assert coordinator.config is not original
    assert coordinator.config.page_table_layout_ceiling is original.page_table_layout
    assert original.page_table_layout.raw_capacity_width == 128
    # The 128-block layout planned a cached case at every bucket; the 4-block one fits only bucket 128.
    assert {case.sequence_length for case in original.eager_plan.prefill if case.cached_tokens} == set(LADDER)
    assert {case.sequence_length for case in coordinator.config.eager_plan.prefill if case.cached_tokens} == {128}
    with expect_error(ValueError, "cannot change block_size"):
        original.with_page_table_layout(PageTableLayout(16, 4, 64, 8))
    with expect_error(ValueError, "capacity ceiling"):
        original.with_page_table_layout(PageTableLayout(32, 129, 192, 136))
    with expect_error(ValueError, "canonical geometry"):
        original.with_page_table_layout(PageTableLayout(32, 128, 200, 128))


@pytest.mark.host
def test_q128_batches_are_capped_by_lane_and_non128_is_batch_one():
    config = WarmupConfig(prefill_batch_sizes=(1, 2, 4, 8, 16, 32))
    coordinator, execution, *_ = make_coordinator(warmup_config=config, lane_capacity=8)

    coordinator.warmup_prefill(kv_cache="cache", enable_trace=False, can_sample_on_device=False)

    regular_q128 = [
        int(call["tokens"].shape[0])
        for call in execution.prefill_calls
        if int(call["tokens"].shape[-1]) == 128 and call["start_pos"] is None
    ]
    regular_q1024 = [
        int(call["tokens"].shape[0])
        for call in execution.prefill_calls
        if int(call["tokens"].shape[-1]) == 1024 and call["start_pos"] is None
    ]
    assert regular_q128 == [1, 2, 4, 8]
    assert regular_q1024 == [1]


@pytest.mark.host
@pytest.mark.parametrize("sampling", [False, True])
def test_sequential_prefill_warms_only_batch_one(sampling):
    """A runtime that never folds prompts runs every prefill at batch 1, so the
    128 bucket's batch ladder would compile programs nothing invokes."""
    config = WarmupConfig(prefill_batch_sizes=(1, 2, 4, 8, 16, 32))
    coordinator, execution, *_ = make_coordinator(
        warmup_config=config, lane_capacity=8, sampling=sampling, sequential_prefill=True
    )

    assert coordinator.config.sequential_prefill is True
    for plan in (coordinator.config.eager_plan, coordinator.config.sampled_plan):
        assert plan.prefill
        assert {case.batch_size for case in plan.prefill} == {1}
    coordinator.warmup_prefill(kv_cache="cache", enable_trace=False, can_sample_on_device=sampling)
    assert {int(call["tokens"].shape[0]) for call in execution.prefill_calls} == {1}


@pytest.mark.host
def test_coordinator_rejects_a_runtime_with_another_prefill_batching_policy():
    coordinator, execution, *_ = make_coordinator(sequential_prefill=True)
    execution.eager_executor.prefill = SimpleNamespace(
        config=replace(execution.eager_executor.prefill.config, disable_batched_prefill=False)
    )

    with pytest.raises(ValueError, match="prefill batching policy"):
        WarmupCoordinator(
            config=coordinator.config,
            execution=execution,
            ensure_sampling_buffers=lambda: None,
            validate_bound_cache=lambda value: None,
        )


@pytest.mark.host
def test_fixed_prefill_ladder_is_one_and_the_fixed_batch_at_its_bucket_only():
    # The configured ladder is not consulted once the runtime has fixed waves.
    config = WarmupConfig(prefill_seq_lens=LADDER, prefill_batch_sizes=(1, 2, 4, 8))
    coordinator, *_ = make_coordinator(
        warmup_config=config,
        sequence_lengths=LADDER,
        lane_capacity=16,
        fixed_prefill_batch_sizes=((128, 16),),
    )

    for plan in (coordinator.config.eager_plan, coordinator.config.sampled_plan):
        uncached = {(case.sequence_length, case.batch_size) for case in plan.prefill if not case.cached_tokens}
        assert uncached == {(128, 1), (128, 16), (1024, 1), (2048, 1)}
        assert all(case.batch_size == 1 for case in plan.prefill if case.cached_tokens)
    sampled_16 = {
        (case.sampling_path, case.penalties)
        for case in coordinator.config.sampled_plan.prefill
        if case.batch_size == 16
    }
    assert sampled_16 == {("logits", False), ("topk", False), ("topk", True)}
    assert coordinator.config.fixed_prefill_batch_sizes == ((128, 16),)


@pytest.mark.host
def test_fixed_prefill_ladder_round_trips_through_page_table_layout_replacement():
    coordinator, *_ = make_coordinator(
        warmup_config=WarmupConfig(prefill_seq_lens=LADDER),
        sequence_lengths=LADDER,
        lane_capacity=16,
        fixed_prefill_batch_sizes=((128, 16),),
    )
    original = coordinator.config

    coordinator.configure_page_table_layout(PageTableLayout(32, 4, 64, 8))

    replaced = coordinator.config
    assert replaced.fixed_prefill_batch_sizes == original.fixed_prefill_batch_sizes
    assert {case.batch_size for case in replaced.eager_plan.prefill if case.sequence_length == 128} == {1, 16}
    # Rebuilding from the stored policy reproduces the replaced plans exactly.
    assert replace(replaced) == replaced


@pytest.mark.host
def test_fixed_prefill_warmup_compiles_the_fixed_wave(monkeypatch):
    monkeypatch.delenv("DISABLE_BATCHED_PREFILL", raising=False)
    coordinator, execution, *_ = make_coordinator(
        trace_mode="none",
        warmup_config=WarmupConfig(prefill_seq_lens=LADDER),
        sequence_lengths=LADDER,
        lane_capacity=16,
        fixed_prefill_batch_sizes=((128, 16),),
    )

    coordinator.warmup_prefill(kv_cache="cache", enable_trace=False, can_sample_on_device=False)

    regular = sorted(
        (int(call["tokens"].shape[-1]), int(call["tokens"].shape[0]))
        for call in execution.prefill_calls
        if call["start_pos"] is None
    )
    assert regular == [(128, 1), (128, 16), (1024, 1), (2048, 1)]


@pytest.mark.host
@pytest.mark.parametrize("can_sample_on_device", (False, True), ids=("host-sampling", "device-sampling"))
def test_fixed_prefill_warmup_fills_the_full_wave_before_a_lone_row_under_decode_trace(
    monkeypatch, can_sample_on_device
):
    # A lone row compiles the same F-row program as a full wave but fills only
    # row 0's KV, and a compiled program is not run again. With prefill eager
    # and decode traced nothing else fills rows 1..F-1 before serving, so the
    # full wave must reach the fixed bucket first.
    monkeypatch.delenv("DISABLE_BATCHED_PREFILL", raising=False)
    coordinator, execution, trace_compiler, *_ = make_coordinator(
        trace_mode="decode_only",
        warmup_config=WarmupConfig(prefill_seq_lens=LADDER),
        sequence_lengths=LADDER,
        lane_capacity=16,
        fixed_prefill_batch_sizes=((128, 16),),
    )

    coordinator.warmup_prefill(kv_cache="cache", enable_trace=False, can_sample_on_device=can_sample_on_device)
    coordinator.warmup_decode(
        kv_cache="cache",
        enable_trace=True,
        max_batch_size=16,
        num_blocks=8,
        can_sample_on_device=can_sample_on_device,
    )

    rows_at_bucket = [
        int(call["tokens"].shape[0])
        for call in execution.prefill_calls
        if call["start_pos"] is None and _padded_prefill_length(int(call["tokens"].shape[-1])) == 128
    ]
    assert rows_at_bucket[0] == 16
    assert set(rows_at_bucket) == {1, 16}
    assert trace_compiler.calls == 1


@pytest.mark.host
def test_fixed_prefill_warmup_refuses_a_wave_wider_than_the_lane(expect_error):
    with expect_error(ValueError, "fixed prefill batch 16 at bucket 128 exceeds lane batch size 8"):
        _build_plan(
            warmup=WarmupConfig(),
            layout=PageTableLayout(32, 128, 192, 128),
            prefill_sequence_lengths=LADDER,
            lane_batch_size=8,
            allow_force_argmax=False,
            can_sample_on_device=False,
            fixed_prefill_batch_sizes=((128, 16),),
        )


@pytest.mark.host
def test_coordinator_refuses_runtimes_with_other_fixed_prefill_batches(expect_error):
    coordinator, execution, *_ = make_coordinator(lane_capacity=16, fixed_prefill_batch_sizes=((128, 16),))
    execution.prefill = SimpleNamespace(config=replace(execution.prefill.config, fixed_prefill_batch_sizes=()))

    with expect_error(ValueError, "fixed prefill batch sizes"):
        WarmupCoordinator(
            config=coordinator.config,
            execution=execution,
            ensure_sampling_buffers=lambda: None,
            validate_bound_cache=lambda _value: None,
        )


@pytest.mark.host
def test_sampling_paths_include_forced_prefill_topk_and_opt_in_true_topk_decode():
    config = WarmupConfig(prefill_seq_lens=LADDER, prefill_batch_sizes=(1,), include_decode_top_k=True)
    coordinator, execution, *_ = make_coordinator(warmup_config=config, sequence_lengths=LADDER, lane_capacity=2)

    coordinator.warmup_prefill(kv_cache="cache", enable_trace=False, can_sample_on_device=True)
    coordinator.warmup_decode(
        kv_cache="cache",
        enable_trace=False,
        max_batch_size=2,
        num_blocks=8,
        can_sample_on_device=True,
    )

    assert execution.prefill_calls[0]["sampling_params"] is None
    assert execution.prefill_calls[1]["sampling_params"].top_k.tolist() == [32]
    assert execution.decode_calls[0]["sampling_params"] is None
    assert execution.decode_calls[1]["sampling_params"].top_k.tolist() == [1, 1]
    assert execution.decode_calls[2]["sampling_params"].top_k.tolist() == [32, 32]
    # Preserve the established true-top-k recipe, not merely a top-k label.
    assert execution.decode_calls[2]["sampling_params"].top_p.tolist() == pytest.approx([0.08, 0.08])


@pytest.mark.host
@pytest.mark.parametrize("allow_force_argmax", [True, False])
def test_device_sampling_warms_a_penalised_twin_of_every_sampled_case(allow_force_argmax):
    """Penalties select their own program and trace variant, which activation forbids compiling later.

    A penalised request keeps its sampling path (a greedy one is argmax when
    forced argmax is allowed), so every case that samples on device, prefill
    cached or not and decode, needs a penalised twin. Without device sampling
    there is nothing to warm.
    """

    config = WarmupConfig(prefill_seq_lens=LADDER, prefill_batch_sizes=(1, 2))
    coordinator, *_ = make_coordinator(
        warmup_config=config, sequence_lengths=LADDER, lane_capacity=2, allow_force_argmax=allow_force_argmax
    )
    sampled = coordinator.config.sampled_plan
    cases = (*sampled.prefill, *sampled.decode)

    penalised = {replace(case, penalties=False) for case in cases if case.penalties}
    assert penalised == {case for case in cases if not case.penalties and case.sampling_path != "logits"}
    eager = coordinator.config.eager_plan
    assert not any(case.penalties for case in (*eager.prefill, *eager.decode))


@pytest.mark.host
@pytest.mark.parametrize(("num_devices", "penalty_state"), [(1, True), (8, False), (8, True)])
def test_sampled_cases_warm_top_k_logprobs_variants_where_logprobs_run_on_device(num_devices, penalty_state):
    """Only 8- and 32-chip meshes compute logprobs on device. There, every sampled
    prefill and decode case on the top-k path also warms its logprobs variant,
    crossed with the penalty variants; argmax never takes logprobs."""

    config = WarmupConfig(prefill_seq_lens=LADDER, prefill_batch_sizes=(1,), include_decode_top_k=True)
    coordinator, *_ = make_coordinator(
        warmup_config=config,
        sequence_lengths=LADDER,
        lane_capacity=2,
        num_devices=num_devices,
        penalty_state=penalty_state,
    )
    sampled = coordinator.config.sampled_plan
    on_device = num_devices in (8, 32)

    assert coordinator.config.logprobs_variants is on_device
    expected = {
        (penalties, logprobs)
        for penalties in ((False, True) if penalty_state else (False,))
        for logprobs in ((False, True) if on_device else (False,))
    }
    for cases in (sampled.prefill, sampled.decode):
        assert not any(case.logprobs and case.sampling_path != "topk" for case in cases)
        variants = {}
        for case in cases:
            if case.sampling_path == "topk":
                key = (case.batch_size, case.sequence_length, case.cached_tokens)
                variants.setdefault(key, set()).add((case.penalties, case.logprobs))
        assert variants and all(found == expected for found in variants.values())
    sampled_decode = [case for case in sampled.decode if case.sampling_path != "logits"]
    assert len(sampled_decode) == len(expected) + (2 if penalty_state else 1)
    assert len(sampled_decode) <= 6
    logprobs_case = next((case for case in sampled.decode if case.logprobs), None)
    if logprobs_case is not None:
        assert _warmup_sampling_params(logprobs_case, 2).enable_log_probs is True


@pytest.mark.host
def test_runtime_without_penalty_state_warms_no_penalised_twin():
    """Without device penalty state a penalised request samples on host, so no twin is warmed."""

    config = WarmupConfig(prefill_seq_lens=LADDER, prefill_batch_sizes=(1, 2))
    coordinator, *_ = make_coordinator(
        warmup_config=config, sequence_lengths=LADDER, lane_capacity=2, penalty_state=False
    )
    sampled = coordinator.config.sampled_plan

    assert coordinator.config.penalty_variants is False
    assert not any(case.penalties for case in (*sampled.prefill, *sampled.decode))
    assert any(case.sampling_path != "logits" for case in sampled.prefill)
    assert len(topk_warmup_sampling_variants(1, penalties=False)) == 1


@pytest.mark.host
@pytest.mark.parametrize("penalties", (False, True))
def test_topk_warmup_variants_add_a_logprobs_variant_of_each_where_logprobs_run_on_device(penalties):
    """The executors prime the Q128 single-user top-k programs for every tile start
    with these variants, so where logprobs run on device each needs its logprobs
    twin too: a short prompt with logprobs runs one of those programs."""

    def penalised(params):
        return params.presence_penalty is not None and bool(torch.as_tensor(params.presence_penalty).any())

    plain = topk_warmup_sampling_variants(1, penalties=penalties)
    variants = topk_warmup_sampling_variants(1, penalties=penalties, logprobs=True)

    assert len(variants) == 2 * len(plain)
    assert [bool(params.enable_log_probs) for params in variants] == [False] * len(plain) + [True] * len(plain)
    assert [penalised(params) for params in variants] == [penalised(params) for params in plain] * 2


@pytest.mark.host
def test_penalised_warmup_params_select_the_penalties_variant():
    coordinator, execution, *_ = make_coordinator(
        trace_mode="none",
        warmup_config=WarmupConfig(prefill_seq_lens=(128,), prefill_batch_sizes=(1,)),
        sequence_lengths=(128,),
        lane_capacity=2,
    )

    coordinator.warmup_decode(
        kv_cache="cache", enable_trace=False, max_batch_size=2, num_blocks=8, can_sample_on_device=True
    )

    prepared = [
        prepare_sampling_params(call["sampling_params"], 2, max_device_top_k=32, allow_force_argmax=True)
        for call in execution.decode_calls
        if call["sampling_params"] is not None
    ]
    assert [(params.sampling_path, params.penalties_enabled) for params in prepared] == [
        ("argmax", False),
        ("argmax", True),
    ]
    # Decode warmup has no prompt history, which a repetition penalty needs.
    assert all(float(value) == 1.0 for value in prepared[1].repetition_penalty)


@pytest.mark.host
def test_q128_single_topk_primes_all_tile_ends():
    config = WarmupConfig(prefill_seq_lens=(128,), prefill_batch_sizes=(1,))
    coordinator, execution, *_ = make_coordinator(
        trace_mode="none",
        warmup_config=config,
        sequence_lengths=(128,),
        lane_capacity=32,
    )
    coordinator.warmup_prefill(kv_cache="cache", enable_trace=False, can_sample_on_device=True)

    topk_calls = [
        call
        for call in execution.prefill_calls
        if call["sampling_params"] is not None
        and float(call["sampling_params"].temperature[0]) == 1.0
        and call["start_pos"] is None
    ]
    # The plain and the penalised top-k variants each prime every tile end.
    assert [int(call["prompt_lens"][0]) for call in topk_calls] == [32, 64, 96, 128] * 2
    assert [int(call["tokens"].shape[-1]) for call in topk_calls] == [32, 64, 96, 128] * 2
    argmax_calls = [
        call
        for call in execution.prefill_calls
        if call["sampling_params"] is not None
        and float(call["sampling_params"].temperature[0]) == 0.0
        and call["start_pos"] is None
    ]
    assert [int(call["prompt_lens"][0]) for call in argmax_calls] == [32, 64, 96, 128] * 2


@pytest.mark.host
def test_decode_warmup_uses_topk_as_the_platform_greedy_path_when_argmax_is_disabled():
    coordinator, execution, *_ = make_coordinator(
        sequence_lengths=LADDER,
        lane_capacity=2,
        allow_force_argmax=False,
    )

    coordinator.warmup_decode(
        kv_cache="cache",
        enable_trace=False,
        max_batch_size=2,
        num_blocks=8,
        can_sample_on_device=True,
    )

    assert execution.decode_calls[0]["sampling_params"] is None
    assert execution.decode_calls[1]["sampling_params"].top_k.tolist() == [32, 32]


@pytest.mark.host
def test_eager_and_trace_coverage_are_separately_idempotent():
    config = WarmupConfig(prefill_seq_lens=LADDER, prefill_batch_sizes=(1,))
    coordinator, execution, trace_compiler, *_ = make_coordinator(
        warmup_config=config, sequence_lengths=LADDER, lane_capacity=1
    )

    coordinator.warmup_prefill(kv_cache="cache", enable_trace=False, can_sample_on_device=False)
    eager_calls = len(execution.prefill_calls)
    coordinator.warmup_prefill(kv_cache="cache", enable_trace=False, can_sample_on_device=False)
    assert len(execution.prefill_calls) == eager_calls

    coordinator.warmup_prefill(kv_cache="cache", enable_trace=True, can_sample_on_device=True)
    trace_calls = len(execution.prefill_calls)
    coordinator.warmup_prefill(kv_cache="cache", enable_trace=True, can_sample_on_device=True)
    assert len(execution.prefill_calls) == trace_calls
    assert trace_compiler.calls == 0


@pytest.mark.host
def test_trace_warmup_routes_cached_prefill_through_traced_execution_target():
    coordinator, eager, *_ = make_coordinator(
        warmup_config=WarmupConfig(prefill_seq_lens=LADDER, prefill_batch_sizes=(1,)),
        sequence_lengths=LADDER,
        lane_capacity=1,
        sampling=False,
    )
    traced = RecordingExecution()
    coordinator.execution = traced

    coordinator.warmup_prefill(kv_cache="cache", enable_trace=True, can_sample_on_device=False)

    assert not eager.prefill_calls
    assert any(call["start_pos"] is None for call in traced.prefill_calls)
    assert any(call["start_pos"] is not None for call in traced.prefill_calls)


@pytest.mark.host
def test_coverage_manifest_uses_compiler_registries_and_deduplicates_trace_identities():
    eager_program = CompiledProgram(ProgramKey("0" * 64), "eager", OutputSpec((1,), torch.float32))
    first_traced = CompiledProgram(ProgramKey("1" * 64), "traced-a", OutputSpec((1,), torch.float32))
    second_traced = CompiledProgram(ProgramKey("2" * 64), "traced-b", OutputSpec((1,), torch.float32))
    shared_trace_key = ProgramKey("a" * 64)
    program_compiler = SimpleNamespace(compiled_programs=(eager_program, first_traced, second_traced))
    eager = SimpleNamespace(program_compiler=program_compiler)
    trace_compiler = SimpleNamespace(
        trace_key_for_program=lambda key: None if key == eager_program.key else shared_trace_key,
        get=lambda key: SimpleNamespace(signature="shared-trace") if key == shared_trace_key else None,
    )

    manifest = _resolve_coverage_manifest(eager, trace_compiler)

    assert manifest.eager_program_signatures == ("eager",)
    assert manifest.traced_source_program_signatures == ("traced-a", "traced-b")
    assert manifest.trace_signatures == ("shared-trace",)
    assert manifest.aliases == (
        CoverageAlias("traced-a", "shared-trace"),
        CoverageAlias("traced-b", "shared-trace"),
    )


@pytest.mark.host
def test_coverage_manifest_rejects_any_missing_required_trace_alias(expect_error):
    first_traced = CompiledProgram(ProgramKey("1" * 64), "traced-a", OutputSpec((1,), torch.float32))
    second_traced = CompiledProgram(ProgramKey("2" * 64), "traced-b", OutputSpec((1,), torch.float32))
    trace_key = ProgramKey("a" * 64)
    eager = SimpleNamespace(program_compiler=SimpleNamespace(compiled_programs=(first_traced, second_traced)))
    trace_compiler = SimpleNamespace(
        trace_key_for_program=lambda key: trace_key if key == first_traced.key else None,
        get=lambda key: SimpleNamespace(signature="trace-a") if key == trace_key else None,
    )

    with expect_error(RuntimeError, "required trace alias"):
        _resolve_coverage_manifest(
            eager,
            trace_compiler,
            required_program_keys={first_traced.key, second_traced.key},
            required_trace_program_keys={first_traced.key, second_traced.key},
        )


@pytest.mark.host
def test_activation_validates_every_program_returned_by_trace_warmup(expect_error):
    coordinator, execution, trace_compiler, *_ = make_coordinator(
        warmup_config=WarmupConfig(prefill_seq_lens=(128,), prefill_batch_sizes=(1,)),
        sequence_lengths=(128,),
        lane_capacity=1,
        sampling=False,
        # A 128-token servable length keeps the bucket ladder at 128, so both prefill
        # warmup calls (plain and prefix-cached) return the same two programs.
        page_table_layout=PageTableLayout(block_size=32, raw_capacity_width=4, prefill_width=72, decode_width=8),
    )
    programs = tuple(
        CompiledProgram(ProgramKey(str(index) * 64), f"program-{index}", OutputSpec((1,), torch.float32))
        for index in range(1, 4)
    )
    execution.program_compiler = SimpleNamespace(compiled_programs=programs)
    execution.compile_prefill = lambda **_kwargs: programs[:2]
    execution.compile_decode = lambda **_kwargs: programs[2]
    trace_keys = {
        programs[0].key: ProgramKey("a" * 64),
        programs[2].key: ProgramKey("c" * 64),
    }
    trace_compiler.trace_key_for_program = trace_keys.get
    trace_compiler.get = lambda key: SimpleNamespace(signature=f"trace-{key.digest[0]}")

    coordinator.warmup_prefill(kv_cache="cache", enable_trace=True, can_sample_on_device=False)
    with expect_error(RuntimeError, programs[1].key.digest):
        coordinator.warmup_decode(
            kv_cache="cache",
            enable_trace=True,
            max_batch_size=1,
            num_blocks=8,
            can_sample_on_device=False,
        )

    assert trace_compiler.calls == 0


@pytest.mark.host
@pytest.mark.parametrize("order", [("prefill", "decode"), ("decode", "prefill")])
def test_prefill_decode_order_is_independent_and_capture_waits_for_both(order):
    config = WarmupConfig(prefill_seq_lens=LADDER, prefill_batch_sizes=(1,))
    coordinator, execution, trace_compiler, *_ = make_coordinator(
        warmup_config=config, sequence_lengths=LADDER, lane_capacity=1
    )

    def run(operation):
        if operation == "prefill":
            coordinator.warmup_prefill(kv_cache="cache", enable_trace=True, can_sample_on_device=True)
        else:
            coordinator.warmup_decode(
                kv_cache="cache",
                enable_trace=True,
                max_batch_size=1,
                num_blocks=8,
                can_sample_on_device=True,
            )

    run(order[0])
    assert trace_compiler.calls == 0
    run(order[1])
    assert trace_compiler.calls == 1
    run(order[0])
    run(order[1])
    assert trace_compiler.calls == 1


@pytest.mark.host
@pytest.mark.parametrize("order", [("prefill", "decode"), ("decode", "prefill")])
def test_capture_uses_phase_specific_sampling_decisions(order):
    config = WarmupConfig(prefill_seq_lens=LADDER, prefill_batch_sizes=(1,))
    coordinator, execution, trace_compiler, *_ = make_coordinator(
        trace_mode="all",
        warmup_config=config,
        sequence_lengths=LADDER,
        lane_capacity=1,
    )

    def run(operation):
        if operation == "prefill":
            coordinator.warmup_prefill(kv_cache="cache", enable_trace=True, can_sample_on_device=False)
        else:
            coordinator.warmup_decode(
                kv_cache="cache",
                enable_trace=True,
                max_batch_size=1,
                num_blocks=8,
                can_sample_on_device=True,
            )

    coordinator.warmup_prefill(kv_cache="cache", enable_trace=False, can_sample_on_device=False)
    coordinator.warmup_decode(
        kv_cache="cache",
        enable_trace=False,
        max_batch_size=1,
        num_blocks=8,
        can_sample_on_device=True,
    )
    with coordinator.defer_capture():
        run(order[0])
        assert trace_compiler.calls == 0
        run(order[1])
        assert coordinator.capture_pending
        coordinator.activate_pending_capture()

    assert trace_compiler.calls == 1
    assert coordinator.already_warmed_up_prefill
    assert all(call["sampling_params"] is None for call in execution.prefill_calls)
    assert any(call["sampling_params"] is not None for call in execution.decode_calls)
    assert not execution.prefill_replays


@pytest.mark.host
def test_capture_deferral_stages_complete_registration_until_explicit_activation():
    coordinator, _, trace_compiler, *_ = make_coordinator(
        warmup_config=WarmupConfig(prefill_seq_lens=LADDER, prefill_batch_sizes=(1,)),
        sequence_lengths=LADDER,
        lane_capacity=1,
        sampling=False,
    )

    with coordinator.defer_capture():
        coordinator.warmup_prefill(kv_cache="cache", enable_trace=True, can_sample_on_device=False)
        coordinator.warmup_decode(
            kv_cache="cache",
            enable_trace=True,
            max_batch_size=1,
            num_blocks=8,
            can_sample_on_device=False,
        )
        assert coordinator.capture_pending
        assert not coordinator.trace_activated
        assert trace_compiler.calls == 0
        coordinator.activate_pending_capture()
        assert coordinator.trace_activated
        assert trace_compiler.calls == 1

    assert not coordinator.capture_pending


@pytest.mark.host
def test_capture_deferral_exception_discards_pending_activation(expect_error):
    coordinator, _, trace_compiler, *_ = make_coordinator(
        warmup_config=WarmupConfig(prefill_seq_lens=LADDER, prefill_batch_sizes=(1,)),
        sequence_lengths=LADDER,
        lane_capacity=1,
        sampling=False,
    )

    with expect_error(RuntimeError, "staging failed"):
        with coordinator.defer_capture():
            coordinator.warmup_prefill(kv_cache="cache", enable_trace=True, can_sample_on_device=False)
            coordinator.warmup_decode(
                kv_cache="cache",
                enable_trace=True,
                max_batch_size=1,
                num_blocks=8,
                can_sample_on_device=False,
            )
            assert coordinator.capture_pending
            raise RuntimeError("staging failed")

    assert not coordinator.capture_pending
    assert not coordinator.trace_activated
    assert trace_compiler.calls == 0


@pytest.mark.host
def test_static_all_can_capture_decode_only_runtime_trace():
    config = WarmupConfig(prefill_seq_lens=LADDER, prefill_batch_sizes=(1,))
    coordinator, execution, trace_compiler, *_ = make_coordinator(
        trace_mode="all",
        warmup_config=config,
        sequence_lengths=LADDER,
        lane_capacity=1,
    )

    coordinator.warmup_prefill(kv_cache="cache", enable_trace=False, can_sample_on_device=True)
    assert coordinator.already_warmed_up_prefill
    assert trace_compiler.calls == 0

    coordinator.warmup_decode(
        kv_cache="cache",
        enable_trace=True,
        max_batch_size=1,
        num_blocks=8,
        can_sample_on_device=True,
    )

    assert trace_compiler.calls == 1
    assert not execution.prefill_replays


@pytest.mark.host
def test_two_phase_static_all_waits_for_phase_two_decode_before_capture():
    config = WarmupConfig(prefill_seq_lens=LADDER, prefill_batch_sizes=(1,))
    coordinator, _, trace_compiler, *_ = make_coordinator(
        trace_mode="all",
        warmup_config=config,
        sequence_lengths=LADDER,
        lane_capacity=1,
    )

    coordinator.warmup_prefill(kv_cache="cache", enable_trace=False, can_sample_on_device=True)
    coordinator.warmup_decode(
        kv_cache="cache",
        enable_trace=False,
        max_batch_size=1,
        num_blocks=8,
        can_sample_on_device=True,
    )
    coordinator.warmup_prefill(kv_cache="cache", enable_trace=True, can_sample_on_device=True)
    assert trace_compiler.calls == 0

    coordinator.warmup_decode(
        kv_cache="cache",
        enable_trace=True,
        max_batch_size=1,
        num_blocks=8,
        can_sample_on_device=True,
    )

    assert trace_compiler.calls == 1


@pytest.mark.host
def test_sampling_buffers_are_materialized_before_first_compile_and_capture():
    events = []
    config = WarmupConfig(prefill_seq_lens=LADDER, prefill_batch_sizes=(1,))
    coordinator, _, _, _, _, events = make_coordinator(
        warmup_config=config,
        sequence_lengths=LADDER,
        lane_capacity=1,
        events=events,
    )

    coordinator.warmup_decode(
        kv_cache="cache",
        enable_trace=True,
        max_batch_size=1,
        num_blocks=8,
        can_sample_on_device=True,
    )
    coordinator.warmup_prefill(kv_cache="cache", enable_trace=True, can_sample_on_device=True)

    assert events.index("sampling") < events.index("compile_decode")
    assert events.index("sampling") < events.index("compile_prefill")
    assert max(index for index, event in enumerate(events) if event.startswith("compile_")) < events.index("capture")


@pytest.mark.host
def test_failed_case_is_not_marked_complete_and_retry_skips_completed_case(expect_error):
    execution = RecordingExecution()
    execution.fail_decode_call = 2
    config = WarmupConfig(prefill_seq_lens=(128,), prefill_batch_sizes=(1,))
    coordinator, execution, *_ = make_coordinator(
        trace_mode="none",
        sampling=True,
        warmup_config=config,
        sequence_lengths=(128,),
        lane_capacity=1,
        execution=execution,
    )

    with expect_error(RuntimeError, "decode compile failed"):
        coordinator.warmup_decode(
            kv_cache="cache",
            enable_trace=False,
            max_batch_size=1,
            num_blocks=8,
            can_sample_on_device=True,
        )
    assert len(execution.decode_calls) == 1

    coordinator.warmup_decode(
        kv_cache="cache",
        enable_trace=False,
        max_batch_size=1,
        num_blocks=8,
        can_sample_on_device=True,
    )
    # The retry skips the completed logits case and compiles the failed greedy
    # case and the penalised top-k case.
    assert len(execution.decode_calls) == 3


@pytest.mark.host
def test_dynamic_hints_cannot_expand_static_trace_or_sampling_ceilings(expect_error):
    coordinator, *_ = make_coordinator(trace_mode="decode_only", sampling=False)

    with expect_error(ValueError, "prefill trace warmup exceeds"):
        coordinator.warmup_prefill(kv_cache="cache", enable_trace=True, can_sample_on_device=False)
    with expect_error(ValueError, "statically disabled"):
        coordinator.warmup_decode(
            kv_cache="cache",
            enable_trace=False,
            max_batch_size=4,
            num_blocks=8,
            can_sample_on_device=True,
        )

    coordinator.warmup_prefill(kv_cache="cache", enable_trace=False, can_sample_on_device=False)


def _uncached_prefill_lengths(execution):
    return [
        int(call["tokens"].shape[-1]) - (0 if call["start_pos"] is None else int(call["start_pos"][0]))
        for call in execution.prefill_calls
    ]


def make_split_coordinator(*, sequence_lengths, eligible_lengths, max_prefill_chunk_size=2048, trace_mode="all"):
    """A coordinator whose traced and eager targets record separately."""

    events = []
    traced = RecordingExecution(events)
    eager = RecordingExecution(events)
    predicate_calls = []

    def can_enable_trace(sequence_length, num_cached_tokens):
        predicate_calls.append((sequence_length, num_cached_tokens))
        return sequence_length in eligible_lengths

    coordinator, _, trace_compiler, *_ = make_coordinator(
        trace_mode=trace_mode,
        sampling=False,
        warmup_config=WarmupConfig(prefill_batch_sizes=(1,)),
        sequence_lengths=sequence_lengths,
        lane_capacity=1,
        execution=traced,
        eager_execution=eager,
        events=events,
        max_prefill_chunk_size=max_prefill_chunk_size,
        can_enable_trace=can_enable_trace,
    )
    return coordinator, traced, eager, trace_compiler, predicate_calls


PREFILL_KWARGS = {"kv_cache": "cache", "can_sample_on_device": False}
DECODE_KWARGS = {"kv_cache": "cache", "max_batch_size": 1, "num_blocks": 8, "can_sample_on_device": False}


@pytest.mark.host
def test_trace_warmup_traces_only_eligible_lengths_and_eager_compiles_the_whole_ladder():
    coordinator, traced, eager, _, _ = make_split_coordinator(
        sequence_lengths=(128, 1024, 2048),
        eligible_lengths={128, 1024},
    )

    assert coordinator.config.prefill_trace_sequence_lengths == (128, 1024)
    coordinator.warmup_prefill(enable_trace=False, **PREFILL_KWARGS)
    coordinator.warmup_prefill(enable_trace=True, **PREFILL_KWARGS)

    assert set(_uncached_prefill_lengths(traced)) == {128, 1024}
    assert set(_uncached_prefill_lengths(eager)) == {128, 1024, 2048}


@pytest.mark.host
def test_trace_warmup_before_any_eager_pass_still_eager_compiles_ineligible_lengths():
    coordinator, traced, eager, _, _ = make_split_coordinator(
        sequence_lengths=(128, 1024, 2048),
        eligible_lengths={128, 1024},
    )

    coordinator.warmup_prefill(enable_trace=True, **PREFILL_KWARGS)

    assert set(_uncached_prefill_lengths(traced)) == {128, 1024}
    # Both the regular and the cached-prefix 2048 cases land on the eager target.
    assert _uncached_prefill_lengths(eager) == [2048, 2048]
    assert {call["start_pos"] is None for call in eager.prefill_calls} == {True, False}


@pytest.mark.host
def test_trace_capture_fires_when_the_ladder_exceeds_the_trace_eligible_set():
    coordinator, _, _, trace_compiler, _ = make_split_coordinator(
        sequence_lengths=(128, 1024, 2048),
        eligible_lengths={128, 1024},
    )

    coordinator.warmup_prefill(enable_trace=False, **PREFILL_KWARGS)
    coordinator.warmup_decode(enable_trace=False, **DECODE_KWARGS)
    coordinator.warmup_prefill(enable_trace=True, **PREFILL_KWARGS)
    assert trace_compiler.calls == 0
    coordinator.warmup_decode(enable_trace=True, **DECODE_KWARGS)

    assert trace_compiler.calls == 1
    assert coordinator.trace_activated
    assert coordinator.already_warmed_up_prefill


@pytest.mark.host
def test_ladder_length_above_the_chunk_cap_is_classified_by_its_invocation_length():
    coordinator, traced, eager, trace_compiler, predicate_calls = make_split_coordinator(
        sequence_lengths=(128, 1024, 2048, 4096),
        eligible_lengths={128, 1024, 2048},
        max_prefill_chunk_size=2048,
    )

    assert coordinator.config.prefill_trace_sequence_lengths == (128, 1024, 2048, 4096)
    assert (4096, 0) not in predicate_calls
    coordinator.warmup_prefill(enable_trace=True, **PREFILL_KWARGS)
    coordinator.warmup_decode(enable_trace=True, **DECODE_KWARGS)

    assert 4096 in _uncached_prefill_lengths(traced)
    assert eager.prefill_calls == []
    assert trace_compiler.calls == 1


@pytest.fixture
def log_messages():
    messages = []
    handler = logger.add(lambda message: messages.append(message.record["message"]), level="INFO")
    try:
        yield messages
    finally:
        logger.remove(handler)


def _resolve_lengths(
    lengths, *, trace_mode, max_prefill_chunk_size=2048, can_enable_trace=None, page_table_layout=None
):
    # Servable length 4096 (128 blocks of 32), so the ladder up to a 2048 cap is 128, 1024, 2048.
    prefill_config, decode_config = make_runtime_configs(
        sampling=False,
        lane_capacity=1,
        page_table_layout=page_table_layout,
        max_prefill_chunk_size=max_prefill_chunk_size,
        can_enable_trace=can_enable_trace,
    )
    return WarmupCoordinatorConfig.resolve(
        warmup=WarmupConfig(prefill_seq_lens=lengths, prefill_batch_sizes=(1,)),
        trace=TraceConfig(trace_mode),
        prefill=prefill_config,
        decode=decode_config,
        prefill_sequence_lengths=(128,),
    )


@pytest.mark.host
@pytest.mark.parametrize("trace_mode", ["all", "decode_only"])
def test_explicit_lengths_missing_a_servable_bucket_are_refused_at_load(trace_mode, expect_error):
    # Trace activation forbids a later compile under both modes, so a 1025-2048-token
    # prompt would have no program: refuse the configuration instead of the request.
    with expect_error(ValueError, "buckets 2048 without a compiled program") as raised:
        _resolve_lengths((128, 1024), trace_mode=trace_mode)
    message = str(raised.value)
    assert f"trace_mode={trace_mode!r}" in message
    assert "Add 2048 to the warmup prefill lengths" in message
    assert "trace_mode='none'" in message


@pytest.mark.host
def test_explicit_lengths_are_not_checked_without_trace():
    # Without trace a later compile is allowed, so any list serves.
    assert _resolve_lengths((128, 1024), trace_mode="none").prefill_sequence_lengths == (128, 1024)


@pytest.mark.host
def test_lengths_above_the_ladder_pass_the_coverage_check():
    # Llama-3.3-70B's shape: the ladder plus twice the cap, which runs as cap-sized chunks.
    config = _resolve_lengths((128, 1024, 2048, 4096), trace_mode="all")
    assert config.prefill_sequence_lengths == (128, 1024, 2048, 4096)


@pytest.mark.host
@pytest.mark.parametrize("trace_mode", ["all", "decode_only"])
def test_the_default_ladder_passes_the_coverage_check(trace_mode):
    runtime = SimpleNamespace(max_prefill_chunk_size=2048, max_seq_len=4096, trace_prefill_supported_seq_lens=(128,))
    lengths = resolve_prefill_warmup_seq_lens(runtime, TraceConfig(trace_mode))
    assert _resolve_lengths(lengths, trace_mode=trace_mode).prefill_sequence_lengths == (128, 1024, 2048)


# max_seq_len=3000 is not a bucket: a 2500-token prompt pads to 4096. The page
# table admits 94 blocks of 32 (of a 96-block cache), so the longest servable prompt is 3008 tokens.
_UNALIGNED_LAYOUT = PageTableLayout.resolve(
    block_size=32, model_max_sequence_length=3000, physical_num_blocks=96, max_prefill_chunk_size=4096
)


@pytest.mark.host
@pytest.mark.parametrize("trace_mode", ["all", "decode_only"])
def test_the_default_ladder_includes_the_bucket_an_unaligned_max_seq_len_pads_to(trace_mode):
    runtime = SimpleNamespace(
        max_prefill_chunk_size=4096, max_seq_len=3000, trace_prefill_supported_seq_lens=(128, 1024)
    )
    lengths = resolve_prefill_warmup_seq_lens(runtime, TraceConfig(trace_mode))
    assert lengths == (128, 1024, 2048, 4096)
    config = _resolve_lengths(
        lengths, trace_mode=trace_mode, max_prefill_chunk_size=4096, page_table_layout=_UNALIGNED_LAYOUT
    )
    assert config.prefill_sequence_lengths == (128, 1024, 2048, 4096)
    # Without trace the ladder is not used, so nothing changes.
    assert resolve_prefill_warmup_seq_lens(runtime, TraceConfig("none")) == (128, 1024)


@pytest.mark.host
def test_lengths_missing_the_bucket_an_unaligned_max_seq_len_pads_to_are_refused(expect_error):
    with expect_error(ValueError, "buckets 4096 without a compiled program"):
        _resolve_lengths(
            (128, 1024, 2048), trace_mode="all", max_prefill_chunk_size=4096, page_table_layout=_UNALIGNED_LAYOUT
        )


@pytest.mark.host
def test_the_bucket_above_an_unaligned_max_seq_len_warms_with_the_longest_servable_prompt():
    traced = RecordingExecution()
    eager = RecordingExecution()
    coordinator, *_ = make_coordinator(
        trace_mode="all",
        sampling=False,
        warmup_config=WarmupConfig(prefill_batch_sizes=(1,)),
        sequence_lengths=(128, 1024, 2048, 4096),
        lane_capacity=1,
        execution=traced,
        eager_execution=eager,
        page_table_layout=_UNALIGNED_LAYOUT,
        max_prefill_chunk_size=4096,
        can_enable_trace=lambda sequence_length, _cached: sequence_length in (128, 1024),
    )
    # The bucket stays the case's identity, so it is not newly trace-eligible.
    assert coordinator.config.prefill_trace_sequence_lengths == (128, 1024)

    coordinator.warmup_prefill(enable_trace=True, **PREFILL_KWARGS)

    top = [call for call in eager.prefill_calls if call["start_pos"] is None and call["tokens"].shape[-1] > 2048]
    assert len(top) == 1
    assert tuple(top[0]["tokens"].shape) == (1, 3008)
    assert int(top[0]["prompt_lens"][0]) == 3008
    assert int(top[0]["page_table"].shape[-1]) == _UNALIGNED_LAYOUT.raw_capacity_width
    # Every smaller bucket still warms at its own length, and the prefix-cached
    # 4096 case warms with the longest uncached length beside its one-block prefix.
    assert sorted(_uncached_prefill_lengths(eager)) == [2048, 2048, 2976, 3008]
    assert set(_uncached_prefill_lengths(traced)) == {128, 1024}


# max_seq_len=1500 with a 2048 cap: the page table admits 47 blocks of 32, so the
# longest servable prompt is 1504 tokens, and the ladder's top bucket is 2048.
_SHORT_UNALIGNED_LAYOUT = PageTableLayout.resolve(
    block_size=32, model_max_sequence_length=1500, physical_num_blocks=48, max_prefill_chunk_size=2048
)


@pytest.mark.host
@pytest.mark.parametrize("trace_mode", ["all", "decode_only"])
def test_the_top_bucket_warms_a_prefix_cached_prompt_that_fits_beside_its_prefix(trace_mode):
    # A 1450-token prompt with 32 cached tokens has 1418 uncached tokens, which
    # pad to 2048 even though 32 + 2048 exceeds the servable length.
    traced = RecordingExecution()
    eager = RecordingExecution()
    coordinator, *_ = make_coordinator(
        trace_mode=trace_mode,
        sampling=False,
        warmup_config=WarmupConfig(prefill_batch_sizes=(1,)),
        sequence_lengths=LADDER,
        lane_capacity=1,
        execution=traced,
        eager_execution=eager,
        page_table_layout=_SHORT_UNALIGNED_LAYOUT,
        can_enable_trace=lambda sequence_length, _cached: sequence_length in (128, 1024),
    )

    coordinator.warmup_prefill(enable_trace=trace_mode == "all", **PREFILL_KWARGS)

    cached_top = [
        call
        for call in eager.prefill_calls
        if call["start_pos"] is not None and call["tokens"].shape[-1] - int(call["start_pos"][0]) > 1024
    ]
    assert len(cached_top) == 1
    assert int(cached_top[0]["start_pos"][0]) == 32
    assert tuple(cached_top[0]["tokens"].shape) == (1, 1504)
    assert int(cached_top[0]["prompt_lens"][0]) == 1504
    assert int(cached_top[0]["page_table"].shape[-1]) == _SHORT_UNALIGNED_LAYOUT.raw_capacity_width
    assert _padded_prefill_length(1504 - 32) == 2048
    assert sorted(length for length in _uncached_prefill_lengths(eager) if length > 1024) == [1472, 1504]


@pytest.mark.host
@pytest.mark.parametrize("max_seq_len", [256, 500, 512, 768])
def test_every_warmup_prefill_plans_inside_the_page_table_below_1024_tokens(max_seq_len):
    # The prefix-cached case at the 1024 bucket runs one cached block plus the
    # rest of the servable length. That tail pads to 1024 tokens however short
    # max_seq_len is, so the chunk ends 1024 tokens past the cached block.
    layout = PageTableLayout.resolve(
        block_size=32,
        model_max_sequence_length=max_seq_len,
        physical_num_blocks=fit_paged_kv_num_blocks(1, max_seq_len=max_seq_len, block_size=32),
        max_prefill_chunk_size=min(2048, max_seq_len),
    )
    runtime = SimpleNamespace(
        max_prefill_chunk_size=2048, max_seq_len=max_seq_len, trace_prefill_supported_seq_lens=(128,)
    )
    lengths = resolve_prefill_warmup_seq_lens(runtime, TraceConfig("decode_only"))
    assert lengths == (128, 1024)
    execution = RecordingExecution()
    coordinator, *_ = make_coordinator(
        trace_mode="decode_only",
        sampling=False,
        warmup_config=WarmupConfig(prefill_batch_sizes=(1,)),
        sequence_lengths=lengths,
        lane_capacity=1,
        execution=execution,
        page_table_layout=layout,
    )

    coordinator.warmup_prefill(enable_trace=False, **PREFILL_KWARGS)

    servable_length = layout.raw_capacity_width * layout.block_size
    assert (32, servable_length) in {
        (0 if call["start_pos"] is None else int(call["start_pos"][0]), int(call["prompt_lens"][0]))
        for call in execution.prefill_calls
    }
    for call in execution.prefill_calls:
        # The arguments PrefillRuntime.prepare plans every prefill with.
        (request,) = _plan_prefill_requests(
            tokens=call["tokens"],
            page_table=call["page_table"],
            prompt_lens=call["prompt_lens"],
            start_pos=call["start_pos"],
            empty_slots=call["empty_slots"],
            block_size=layout.block_size,
            max_batch_size=1,
            max_prefill_chunk_size=2048,
            supports_batched_prefill=True,
            max_actual_page_table_width=layout.raw_capacity_width,
            canonical_page_table_width=layout.prefill_width,
        )
        last_chunk = request.chunks[-1]
        assert last_chunk.chunk_start_idx + last_chunk.chunk_size <= layout.prefill_width * layout.block_size


def _complete_trace_warmup(coordinator, *, trace_prefill):
    coordinator.warmup_prefill(enable_trace=trace_prefill, **PREFILL_KWARGS)
    coordinator.warmup_decode(enable_trace=True, **DECODE_KWARGS)


@pytest.mark.host
def test_capture_logs_the_traced_and_eager_only_prefill_buckets_once(log_messages):
    coordinator, _, _, trace_compiler, _ = make_split_coordinator(
        sequence_lengths=(128, 1024, 2048),
        eligible_lengths={128, 1024},
    )

    _complete_trace_warmup(coordinator, trace_prefill=True)
    coordinator.warmup_prefill(enable_trace=True, **PREFILL_KWARGS)

    assert trace_compiler.calls == 1
    summaries = [message for message in log_messages if message.startswith("Prefill")]
    assert summaries == ["Prefill buckets traced: 128, 1024; eager-only: 2048"]


@pytest.mark.host
def test_capture_under_decode_only_logs_that_every_prefill_runs_eager(log_messages):
    coordinator, *_ = make_split_coordinator(
        sequence_lengths=(128, 1024, 2048),
        eligible_lengths={128, 1024},
        trace_mode="decode_only",
    )

    _complete_trace_warmup(coordinator, trace_prefill=False)

    summaries = [message for message in log_messages if message.startswith("Prefill")]
    assert summaries == ["Prefill trace is off, so every prefill runs eager; warmed buckets: 128, 1024, 2048"]


@pytest.mark.host
def test_warmup_without_trace_logs_no_prefill_bucket_summary(log_messages):
    coordinator, *_ = make_coordinator(
        trace_mode="none",
        sampling=False,
        warmup_config=WarmupConfig(prefill_batch_sizes=(1,)),
        sequence_lengths=(128, 1024),
        lane_capacity=1,
    )

    coordinator.warmup_prefill(enable_trace=False, **PREFILL_KWARGS)
    coordinator.warmup_decode(enable_trace=False, **DECODE_KWARGS)

    assert not [message for message in log_messages if message.startswith("Prefill")]


def _qwen_compat_runtime(model_id):
    if model_id == "qwen3_32b":
        from tt_transformers.models.qwen3_32b import model

        return model.Qwen3_32BExecutorRuntimeConfig(
            n_layers=64, n_kv_heads=8, head_dim=128, max_batch_size=32, max_seq_len=4096, cluster_shape=[1, 4]
        )
    from tt_transformers.models.qwen25_coder_32b import model

    return model.Qwen25Coder32BExecutorRuntimeConfig(
        n_layers=64, n_kv_heads=8, head_dim=128, max_batch_size=32, max_seq_len=4096, cluster_shape=[1, 8]
    )


@pytest.mark.host
@pytest.mark.parametrize("model_id", ["qwen3_32b", "qwen25_coder_32b"])
@pytest.mark.parametrize("trace_mode", ["all", "decode_only"])
def test_traced_qwen_compat_executor_config_passes_the_coverage_check(model_id, trace_mode):
    # The demo compatibility executors used to pin the traced buckets as warmup lengths, so a
    # 1500-token prompt reached an uncompiled 2048 program at serving time.
    hf_generator = importlib.import_module(f"tt_transformers.models.{model_id}.hf_generator")
    runtime = _qwen_compat_runtime(model_id)
    model = SimpleNamespace(model_args=runtime, config=SimpleNamespace(max_seq_len=4096, max_batch_size=32))
    compat = hf_generator._compat_executor_config(model, trace_mode=trace_mode, device_sampling_enabled=False)
    assert compat.warmup.prefill_seq_lens is None

    prefill_config, decode_config = make_runtime_configs(
        sampling=False,
        lane_capacity=1,
        max_prefill_chunk_size=runtime.max_prefill_chunk_size,
        can_enable_trace=runtime.can_enable_trace,
    )
    resolved = WarmupCoordinatorConfig.resolve(
        warmup=compat.warmup,
        trace=compat.trace,
        prefill=prefill_config,
        decode=decode_config,
        prefill_sequence_lengths=resolve_prefill_warmup_seq_lens(runtime, compat.trace),
    )
    assert {1024, 2048} <= set(resolved.prefill_sequence_lengths)


@pytest.mark.host
@pytest.mark.parametrize("model_id", ["qwen3_32b", "qwen25_coder_32b"])
def test_eager_qwen_compat_executor_config_keeps_its_warmup_lengths(model_id):
    hf_generator = importlib.import_module(f"tt_transformers.models.{model_id}.hf_generator")
    runtime = _qwen_compat_runtime(model_id)
    model = SimpleNamespace(model_args=runtime, config=SimpleNamespace(max_seq_len=4096, max_batch_size=32))
    compat = hf_generator._compat_executor_config(model, trace_mode="none", device_sampling_enabled=False)
    assert compat.warmup.prefill_seq_lens == tuple(getattr(runtime, "trace_prefill_supported_seq_lens", (128, 1024)))


@pytest.mark.host
@pytest.mark.parametrize("decode_first", (False, True))
def test_decode_only_capture_waits_for_complete_eager_prefill_in_both_orders(decode_first):
    coordinator, _, trace_compiler, *_ = make_coordinator(trace_mode="decode_only", sampling=False)

    def prefill():
        coordinator.warmup_prefill(kv_cache="cache", enable_trace=False, can_sample_on_device=False)

    def decode():
        coordinator.warmup_decode(
            kv_cache="cache", enable_trace=True, can_sample_on_device=False, max_batch_size=4, num_blocks=128
        )

    first, second = (decode, prefill) if decode_first else (prefill, decode)
    first()
    assert trace_compiler.calls == 0
    second()
    assert trace_compiler.calls == 1


@pytest.mark.host
@pytest.mark.parametrize("penalty_state", (False, True))
def test_prefill_and_decode_warmup_register_every_sampling_variant_once(penalty_state):
    coordinator, execution, trace_compiler, *_ = make_coordinator(penalty_state=penalty_state)

    def warmup():
        coordinator.warmup_prefill(kv_cache="cache", enable_trace=True, can_sample_on_device=True)
        coordinator.warmup_decode(
            kv_cache="cache", enable_trace=True, can_sample_on_device=True, max_batch_size=4, num_blocks=128
        )

    warmup()
    # Logprobs twins are not warmed: only the penalised twin varies a sampled case.
    expected = {(penalties, False) for penalties in ((False, True) if penalty_state else (False,))}
    for calls in (execution.prefill_calls, execution.decode_calls):
        variants_by_request = {}
        for call in calls:
            sampling = call["sampling_params"]
            if sampling is None:
                continue
            positions = None if call["start_pos"] is None else tuple(call["start_pos"].tolist())
            key = tuple(call["tokens"].shape), positions, bool(torch.all(sampling.temperature == 0))
            penalised = bool(torch.as_tensor(sampling.presence_penalty).ne(0).any())
            logprobs = bool(torch.as_tensor(sampling.enable_log_probs).any())
            variants_by_request.setdefault(key, set()).add((penalised, logprobs))
        assert variants_by_request
        assert all(variants == expected for variants in variants_by_request.values())
    counts = len(execution.prefill_calls), len(execution.decode_calls)
    warmup()
    assert (len(execution.prefill_calls), len(execution.decode_calls)) == counts
    assert trace_compiler.calls == 1
