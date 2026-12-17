# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import ast
import dataclasses
import importlib
import inspect
import math
from dataclasses import FrozenInstanceError
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import ttnn
from loguru import logger

import tt_transformers.llm_runtime.prefill.inputs as prefill_inputs_module
import tt_transformers.llm_runtime.prefill.postprocess as postprocess_module
import tt_transformers.llm_runtime.prefill.result_collector as result_collector_module
import tt_transformers.llm_runtime.prefill.runtime as prefill_module
import tt_transformers.llm_runtime.prefill.sampling_helpers as sampling_helpers
import tt_transformers.llm_runtime.tensor_resources as tensor_resources_module
import tt_transformers.llm_runtime.trace_compiler as trace_compiler_module
from tt_transformers.llm_runtime.config import PageTableLayout, fit_paged_kv_num_blocks
from tt_transformers.llm_runtime.output_reader import OutputReader
from tt_transformers.llm_runtime.prefill.config import PrefillRuntimeConfig
from tt_transformers.llm_runtime.prefill.inputs import PrefillDeviceInputs, PrefillHostInputs, PrefillPositionInputs
from tt_transformers.llm_runtime.prefill.plan import (
    _max_prefill_chunk_size,
    _padded_prefill_length,
    _plan_prefill_requests,
    prefill_bucket_ladder,
)
from tt_transformers.llm_runtime.prefill.postprocess import fit_prefill_sampling_logits
from tt_transformers.llm_runtime.prefill.result_collector import InvocationResult, process_output_tokens
from tt_transformers.llm_runtime.prefill.runtime import PrefillRuntime
from tt_transformers.llm_runtime.prefill.signatures import (
    PrefillProgramSignature,
    PrefillTraceSignature,
    PreparedPrefill,
    capture_schema_fingerprint,
    workspace_fingerprint,
)
from tt_transformers.llm_runtime.prefill.trace import PrefillHiddenPersistentInputs, PrefillReplayState
from tt_transformers.llm_runtime.program_compiler import ProgramCompiler, ProgramKey
from tt_transformers.llm_runtime.trace_compiler import TraceCapturePlan, TraceCompiler, TraceKey
from tt_transformers.sampling import SamplingParams


class FakeReader(OutputReader):
    def __init__(self, mesh_device):
        self.mesh_device = mesh_device

    def read(self, value, *, blocking):
        assert blocking
        return value

    def read_synchronized(self, value):
        return value


class FakeModel:
    vocab_size = 8

    def __init__(self, mesh_device, *, sampling_batch_size=32, allow_force_argmax=False):
        self.config = SimpleNamespace(dim=32, mesh_device=mesh_device)
        self.sampling = SimpleNamespace(
            config=SimpleNamespace(
                max_batch_size=sampling_batch_size,
                max_top_k=32,
                allow_force_argmax=allow_force_argmax,
            )
        )
        self.chunk_starts = []

    def embed_prefill(self, tokens):
        return tokens

    def prefill_forward(
        self,
        x_embed,
        rot_mats,
        user_id=0,
        page_table=None,
        chunk_page_table=None,
        chunk_start_idx=None,
        get_last_token=-1,
        batch_size=1,
        chunk_start_idx_tensor=None,
        last_token_slice=None,
        last_token_index=None,
    ):
        self.chunk_starts.append(chunk_start_idx)
        return SimpleNamespace(shape=(1, 1, 1, self.vocab_size))


def _runtime(
    *,
    trace_lengths=(128, 1024),
    allow_force_argmax=False,
    sampling_batch_size=32,
    device_sampling_enabled=True,
    supports_batched_prefill=True,
    disable_batched_prefill=False,
    max_prefill_batch_size=8,
    batched_prefill_batched_extract=True,
    trace_capture_prime_sequence_lengths=(),
    page_table_layout=None,
    fixed_prefill_batch_sizes=(),
):
    mesh_device = SimpleNamespace(shape=(1, 1))
    config = PrefillRuntimeConfig.resolve(
        model=FakeModel(
            mesh_device,
            sampling_batch_size=sampling_batch_size,
            allow_force_argmax=allow_force_argmax,
        ),
        output_reader=FakeReader(mesh_device),
        page_table_layout=page_table_layout
        or PageTableLayout(
            block_size=32,
            raw_capacity_width=256,
            prefill_width=264,
            decode_width=256,
        ),
        max_batch_size=32,
        max_prefill_chunk_size=2048,
        supports_batched_prefill=supports_batched_prefill,
        disable_batched_prefill=disable_batched_prefill,
        max_prefill_batch_size=max_prefill_batch_size,
        batched_prefill_batched_extract=batched_prefill_batched_extract,
        device_sampling_enabled=device_sampling_enabled,
        can_enable_trace=lambda length, cached: cached == 0 and length in trace_lengths,
        trace_capture_prime_sequence_lengths=trace_capture_prime_sequence_lengths,
        fixed_prefill_batch_sizes=fixed_prefill_batch_sizes,
    )
    return PrefillRuntime(config)


def _inputs(*, prompt_length, cached_tokens=0, token_width=None, page_width=256, rows=1):
    token_width = prompt_length if token_width is None else token_width
    tokens = torch.arange(rows * token_width, dtype=torch.long).reshape(rows, token_width)
    page_table = torch.arange(rows * page_width, dtype=torch.int32).reshape(rows, page_width)
    prompt_lens = torch.full((rows,), prompt_length, dtype=torch.long)
    start_pos = torch.full((rows,), cached_tokens, dtype=torch.long)
    return tokens, page_table, prompt_lens, start_pos


def _plan(
    *,
    prompt_length,
    cached_tokens=0,
    token_width=None,
    page_width=256,
    slots=(0,),
    maximum=2048,
    supports_batched_prefill=True,
    disable_batched_prefill=False,
    max_batch_size=32,
    max_prefill_batch_size=8,
    fixed_prefill_batch_sizes=(),
):
    tokens, page_table, prompt_lens, start_pos = _inputs(
        prompt_length=prompt_length,
        cached_tokens=cached_tokens,
        token_width=token_width,
        page_width=page_width,
        rows=len(slots),
    )
    return _plan_prefill_requests(
        tokens=tokens,
        page_table=page_table,
        prompt_lens=prompt_lens,
        empty_slots=slots,
        start_pos=start_pos,
        block_size=32,
        max_batch_size=max_batch_size,
        max_prefill_chunk_size=maximum,
        supports_batched_prefill=supports_batched_prefill,
        disable_batched_prefill=disable_batched_prefill,
        max_prefill_batch_size=max_prefill_batch_size,
        max_actual_page_table_width=256,
        canonical_page_table_width=264,
        fixed_prefill_batch_sizes=fixed_prefill_batch_sizes,
    )


@pytest.mark.host
def test_trace_applicability_classification_does_not_allocate_a_prefill_plan(monkeypatch):
    runtime = _runtime()
    tokens, _, prompt_lens, start_pos = _inputs(prompt_length=80, rows=2)

    def fail_if_planned(
        *,
        tokens,
        page_table,
        prompt_lens,
        empty_slots,
        start_pos,
        block_size,
        max_batch_size,
        max_prefill_chunk_size,
        supports_batched_prefill,
        disable_batched_prefill,
        max_prefill_batch_size,
        max_actual_page_table_width=None,
        canonical_page_table_width=None,
    ):
        raise AssertionError("planned")

    monkeypatch.setattr(prefill_module, "_plan_prefill_requests", fail_if_planned)

    assert runtime.can_trace(tokens=tokens, prompt_lens=prompt_lens, start_pos=start_pos)
    assert runtime.can_trace(
        tokens=tokens,
        prompt_lens=prompt_lens,
        start_pos=torch.tensor([0, 32]),
    )
    assert not runtime.can_trace(
        tokens=tokens,
        prompt_lens=prompt_lens,
        start_pos=torch.tensor([0, 1]),
    )
    assert not runtime.can_trace(
        tokens=torch.zeros((1, 2049), dtype=torch.long),
        prompt_lens=torch.tensor([2049]),
    )


@pytest.mark.host
def test_sampling_values_keep_logical_prefill_user_contract_for_partial_batch():
    values = sampling_helpers._formatted_sampling_values(
        SamplingParams(temperature=1.0, top_k=32, top_p=0.08),
        1,
    )

    assert tuple(len(field) for field in values[:3]) == (1, 1, 1)
    assert values[0][0] == 32
    assert values[1][0] == pytest.approx(0.08)
    assert values[2][0] == 1.0


@pytest.mark.host
def test_sampling_values_accept_vector_tensor_fields_for_full_batch():
    values = sampling_helpers._formatted_sampling_values(
        SamplingParams(
            temperature=torch.zeros(32),
            top_k=torch.ones(32, dtype=torch.int32),
            top_p=torch.ones(32),
        ),
        32,
    )

    assert tuple(len(field) for field in values[:3]) == (32, 32, 32)
    assert values[0] == (1,) * 32
    assert values[1] == (0.0,) * 32
    assert values[2] == (1.0,) * 32


@pytest.mark.host
def test_prefill_tokens_supply_masked_prompt_history_when_plugin_history_is_absent():
    tokens = torch.tensor([[11, 12, 0, 0], [21, 22, 23, 0]])

    history = prefill_module._prompt_history_from_prefill_tokens(
        tokens,
        torch.tensor([2, 3]),
    )

    assert torch.equal(history, torch.tensor([[11, 12, -1, -1], [21, 22, 23, -1]]))
    assert torch.equal(tokens, torch.tensor([[11, 12, 0, 0], [21, 22, 23, 0]]))


@pytest.mark.host
def test_single_greedy_prefill_uses_argmax_without_changing_batched_sampling():
    runtime = _runtime(allow_force_argmax=True)
    greedy = SamplingParams(temperature=0.0, top_k=32, top_p=0.08)
    single_inputs = _inputs(prompt_length=80)

    single = runtime.prepare(
        tokens=single_inputs[0],
        page_table=single_inputs[1],
        prompt_lens=single_inputs[2],
        sampling_params=greedy,
    )
    batched_inputs = _inputs(prompt_length=80, rows=2)
    batched = runtime.prepare(
        tokens=batched_inputs[0],
        page_table=batched_inputs[1],
        prompt_lens=batched_inputs[2],
        empty_slots=(0, 1),
        sampling_params=greedy,
    )

    assert single[0].sampling_path == "argmax"
    assert batched[0].sampling_path == "topk"
    assert single[0].program_signatures[0].sampling_path == "argmax"
    assert single[0].program_signatures[0].last_token_tile_start == 64


@pytest.mark.host
def test_scalar_sampling_params_prepare_two_active_rows_and_reach_controller(monkeypatch):
    base_runtime = _runtime(sampling_batch_size=4)
    admissions = []

    class RecordingController:
        def __init__(self, sampling):
            self.sampling = sampling

        def admit(self, state, prepared):
            pytest.fail("prefill must use admit_prefill")

        def admit_prefill(self, state, prepared, *, slots, positions):
            admissions.append((state, prepared, tuple(slots), tuple(positions)))

    sampling_state = object()
    controller = RecordingController(base_runtime.config.model.sampling)
    runtime = PrefillRuntime(
        dataclasses.replace(
            base_runtime.config,
            sampling_state_controller=controller,
            sampling_state=sampling_state,
        )
    )
    tokens, page_table, prompt_lens, start_pos = _inputs(prompt_length=80, rows=2)
    prepared = runtime.prepare(
        tokens=tokens,
        page_table=page_table,
        prompt_lens=prompt_lens,
        empty_slots=(3, 1),
        start_pos=start_pos,
        sampling_params=SamplingParams(temperature=1.0, top_k=32, top_p=0.08),
    )[0]
    expected = InvocationResult("value", ())
    monkeypatch.setattr(runtime.sequence_runner, "run", lambda prepared, *, count_tokens: expected)

    result = runtime.invoke(prepared)

    assert result is expected
    assert prepared.prepared_sampling.active_rows == 2
    assert prepared.prepared_sampling.active_mask == (True, True, False, False)
    assert len(admissions) == 1
    state, admitted, destinations, positions = admissions[0]
    assert state is sampling_state
    assert admitted is prepared.prepared_sampling
    assert destinations == (3, 1)
    assert positions == (79, 79)


@pytest.mark.host
def test_trace_finish_reuses_trace_owned_sample_output(monkeypatch):
    runtime = _runtime()
    request = _plan(prompt_length=80)[0]
    prepared = SimpleNamespace(
        request=request,
        sampling_params=SamplingParams(temperature=1.0, top_k=32, top_p=0.08),
        sampling_path="topk",
    )
    workspace = PrefillReplayState(
        position_inputs=PrefillPositionInputs("start", "end", "row"),
        kpt=("k", "p", "temperature"),
        sampled_output="persistent-output",
    )
    seen = []

    def finish_regular_prefill(
        prepared,
        hidden,
        kpt,
        position_inputs,
        *,
        sampled_output=None,
        owned=None,
        count_tokens=True,
    ):
        seen.append(((prepared, hidden, kpt, position_inputs), {"sampled_output": sampled_output, "owned": owned}))
        return "tokens", None

    monkeypatch.setattr(runtime.postprocessor, "finish_regular_prefill", finish_regular_prefill)

    result = runtime.finish_trace(prepared, "hidden", workspace)

    assert result.value == ("tokens", None)
    assert result.owned == ()
    assert seen[0][1]["sampled_output"] == "persistent-output"


@pytest.mark.host
def test_trace_refresh_skips_unchanged_position_and_sampling_inputs(monkeypatch):
    runtime = _runtime()
    request = _plan(prompt_length=80)[0]
    sampling = SamplingParams(temperature=0.0, top_k=1, top_p=1.0)
    prepared = SimpleNamespace(request=request, sampling_params=sampling, sampling_path="topk")
    k, p, temperature, _ = sampling_helpers._formatted_sampling_values(
        sampling,
        runtime.postprocessor.sampling_output_rows(prepared),
    )
    persistent = PrefillHiddenPersistentInputs(
        device_inputs=PrefillDeviceInputs("tokens", "cos", "sin", "page", None, "positions", None),
    )
    workspace = PrefillReplayState(
        position_inputs=PrefillPositionInputs("start", "end", "row"),
        kpt=("k", "p", "temperature"),
        position_signature=79,
        kpt_signature=(k, p, temperature),
    )
    monkeypatch.setattr(prefill_inputs_module.ttnn, "ReplicateTensorToMesh", lambda mesh: "mapper")
    # ttnn.from_torch is an overloaded backend API; this test only distinguishes source dtype.
    monkeypatch.setattr(
        prefill_inputs_module.ttnn,
        "from_torch",
        lambda value, **kwargs: "host-page" if value.dtype == torch.int32 else "host-tokens",
    )
    copied = []
    monkeypatch.setattr(
        prefill_inputs_module.ttnn,
        "copy_host_to_device_tensor",
        lambda host, device: copied.append((host, device)),
    )

    def fail_position_refresh(relative_last, sequence_length):
        pytest.fail("position refreshed")

    def fail_sampling_refresh(device_kpt, sampling_params, batch_size, force_topk):
        pytest.fail("sampling refreshed")

    monkeypatch.setattr(runtime.inputs, "prepare_position_inputs_host", fail_position_refresh)
    monkeypatch.setattr(runtime.postprocessor, "refresh_kpt", fail_sampling_refresh)

    runtime.refresh_trace(prepared, persistent, workspace)

    assert copied == [("host-tokens", "tokens"), ("host-page", "page")]


@pytest.mark.host
def test_trace_refresh_updates_runtime_position_inputs_for_single_logits(monkeypatch):
    # Host-sampling single requests pick their last token on device from runtime bounds (no
    # offset-keyed programs), so a replay at a new prompt offset must refresh the position inputs.
    runtime = _runtime()
    request = _plan(prompt_length=80)[0]
    prepared = SimpleNamespace(request=request, sampling_params=None, sampling_path="logits")
    persistent = PrefillHiddenPersistentInputs(
        device_inputs=PrefillDeviceInputs("tokens", "cos", "sin", "page", None, "positions", None),
    )
    workspace = PrefillReplayState(
        position_inputs=PrefillPositionInputs("start", "end", "row"),
        kpt=None,
        position_signature=0,
    )
    monkeypatch.setattr(prefill_inputs_module.ttnn, "ReplicateTensorToMesh", lambda mesh: "mapper")
    monkeypatch.setattr(
        prefill_inputs_module.ttnn,
        "from_torch",
        lambda value, **kwargs: "host-page" if value.dtype == torch.int32 else "host-tokens",
    )
    copied = []
    monkeypatch.setattr(
        prefill_inputs_module.ttnn,
        "copy_host_to_device_tensor",
        lambda host, device: copied.append((host, device)),
    )
    refreshed = []

    def prepare_position_inputs_host(relative_last, sequence_length):
        refreshed.append((relative_last, sequence_length))
        return PrefillPositionInputs("host-start", "host-end", "host-row")

    monkeypatch.setattr(runtime.inputs, "prepare_position_inputs_host", prepare_position_inputs_host)

    runtime.refresh_trace(prepared, persistent, workspace)

    assert refreshed == [(79, request.padded_sequence_length)]
    assert copied == [
        ("host-tokens", "tokens"),
        ("host-page", "page"),
        ("host-start", "start"),
        ("host-end", "end"),
        ("host-row", "row"),
    ]
    assert workspace.position_signature == 79

    refreshed.clear()
    copied.clear()
    runtime.refresh_trace(prepared, persistent, workspace)

    assert refreshed == []
    assert copied == [("host-tokens", "tokens"), ("host-page", "page")]


@pytest.mark.host
def test_eager_sampled_prefill_uses_preallocated_output(monkeypatch):
    runtime = _runtime()
    request = _plan(prompt_length=80)[0]
    prepared = SimpleNamespace(
        request=request,
        sampling_params=SamplingParams(temperature=1.0, top_k=32, top_p=0.08),
        sampling_path="topk",
    )
    events = []
    monkeypatch.setattr(
        runtime.inputs,
        "stage_step",
        lambda prepared, chunk, final_relative_last: events.append("stage") or ("device-inputs", "positions"),
    )
    monkeypatch.setattr(
        runtime.postprocessor,
        "make_device_kpt",
        lambda sampling_params, batch_size, force_topk: events.append("kpt") or "kpt",
    )
    monkeypatch.setattr(
        runtime.sequence_runner,
        "_execute_step",
        lambda prepared, chunk, device_inputs, position_inputs: events.append("execute") or "hidden",
    )
    monkeypatch.setattr(
        runtime.postprocessor,
        "make_sampling_output",
        lambda batch_size: events.append("sample-output") or "sample-output",
    )
    seen = []

    def finish_regular_prefill(
        prepared,
        hidden,
        kpt,
        position_inputs,
        *,
        sampled_output=None,
        owned=None,
        count_tokens=True,
    ):
        events.append("finish")
        seen.append(
            (
                (prepared, hidden, kpt, position_inputs),
                {"sampled_output": sampled_output, "owned": owned},
            )
        )
        return sampled_output

    monkeypatch.setattr(runtime.postprocessor, "finish_regular_prefill", finish_regular_prefill)

    result = runtime.sequence_runner.run(prepared)

    assert result.value == "sample-output"
    assert result.owned == ("device-inputs", "positions", "kpt", "hidden", "sample-output")
    assert seen[0][1]["sampled_output"] == "sample-output"
    assert seen[0][1]["owned"] is not None
    assert events == ["stage", "kpt", "execute", "sample-output", "finish"]


@pytest.mark.host
def test_sampling_output_is_allocated_before_capture_with_device_shape(monkeypatch):
    runtime = _runtime()
    seen = []
    # ttnn.from_torch is overloaded; allocation options are the behavior under test.
    monkeypatch.setattr(
        prefill_inputs_module.ttnn,
        "from_torch",
        lambda tensor, **kwargs: seen.append((tensor, kwargs)) or "device-output",
    )
    monkeypatch.setattr(postprocess_module.ttnn, "ReplicateTensorToMesh", lambda mesh: "replicate")

    assert runtime.postprocessor.make_sampling_output(1) == "device-output"
    assert tuple(seen[0][0].shape) == (1, 1, 1, 1)
    assert seen[0][1]["device"] is runtime.config.mesh_device
    assert seen[0][1]["mesh_mapper"] == "replicate"


@pytest.mark.host
@pytest.mark.parametrize("shape", [(1, 1, 1, 32), (1, 1, 32, 1)])
def test_sampled_token_normalization_converts_only_first_replica(monkeypatch, shape):
    class DistributedTensor:
        pass

    first = torch.arange(32, dtype=torch.int32).reshape(shape)
    second = torch.full(shape, 99, dtype=torch.int32)
    converted = []
    monkeypatch.setattr(postprocess_module.ttnn, "Tensor", DistributedTensor)
    monkeypatch.setattr(postprocess_module.ttnn, "get_device_tensors", lambda value: [first, second])
    monkeypatch.setattr(
        postprocess_module.ttnn,
        "to_torch",
        lambda value: converted.append(value) or value,
    )

    tokens = process_output_tokens(DistributedTensor(), 32, (1, 2))

    assert tokens.tolist() == list(range(32))
    assert converted == [first]


@pytest.mark.host
@pytest.mark.parametrize("uncached_length", [1, 31, 32, 33, 127, 128, 129, 2048, 2049])
@pytest.mark.parametrize("cached_tokens", [0, 32, 64])
def test_planning_preserves_uncached_slice_and_absolute_chunk_positions(uncached_length, cached_tokens):
    prompt_length = cached_tokens + uncached_length
    request = _plan(prompt_length=prompt_length, cached_tokens=cached_tokens)[0]

    assert request.cached_tokens == (cached_tokens,)
    assert request.prompt_lengths == (prompt_length,)
    assert request.last_token_indices == (prompt_length - 1,)
    assert torch.equal(
        request.tokens[0, :uncached_length],
        torch.arange(cached_tokens, prompt_length, dtype=torch.long),
    )
    assert request.chunks[0].token_slice.start == 0
    assert request.chunks[0].chunk_start_idx == cached_tokens
    assert request.chunks[-1].contains_last_token
    assert request.chunks[-1].token_slice.start <= uncached_length - 1 < request.chunks[-1].token_slice.stop


@pytest.mark.host
def test_four_regular_cached_and_multi_chunk_cases_share_one_plan_shape():
    regular = _plan(prompt_length=128)[0]
    cached_one = _plan(prompt_length=160, cached_tokens=32)[0]
    uncached_multi = _plan(prompt_length=4096)[0]
    cached_multi = _plan(prompt_length=4129, cached_tokens=96)[0]

    assert not regular.uses_chunked_prefill and len(regular.chunks) == 1
    assert cached_one.uses_chunked_prefill and len(cached_one.chunks) == 1
    assert uncached_multi.uses_chunked_prefill and len(uncached_multi.chunks) == 2
    assert cached_multi.uses_chunked_prefill and len(cached_multi.chunks) == 2
    assert all(
        chunk.chunk_page_table is not None
        for request in (cached_one, uncached_multi, cached_multi)
        for chunk in request.chunks
    )


@pytest.mark.host
def test_chunk_mapping_uses_absolute_blocks_pads_sentinels_and_stops_after_last_token():
    request = _plan(prompt_length=4129, cached_tokens=96)[0]
    first, second = request.chunks

    assert (first.chunk_start_idx, second.chunk_start_idx) == (96, 2144)
    assert torch.equal(first.chunk_page_table[0], request.page_table[0, 3:67])
    assert torch.equal(second.chunk_page_table[0, :63], request.page_table[0, 67:130])
    assert second.chunk_page_table[0, 63].item() == -1

    early_stop = _plan(prompt_length=4097)[0]
    assert early_stop.padded_sequence_length == 8192
    assert len(early_stop.chunks) == 3
    assert early_stop.chunks[-1].token_slice == slice(4096, 6144)
    assert early_stop.chunks[-1].contains_last_token


@pytest.mark.host
def test_near_limit_continuation_checks_only_the_chunks_that_run_against_the_page_table():
    layout = PageTableLayout.resolve(
        block_size=32,
        model_max_sequence_length=16384,
        physical_num_blocks=4096,
        max_prefill_chunk_size=2048,
    )
    prompt_length, cached_tokens = 16000, 11264
    tokens, page_table, prompt_lens, start_pos = _inputs(
        prompt_length=prompt_length,
        cached_tokens=cached_tokens,
        page_width=layout.prefill_width,
    )

    def plan(canonical_page_table_width):
        return _plan_prefill_requests(
            tokens=tokens,
            page_table=page_table,
            prompt_lens=prompt_lens,
            empty_slots=(0,),
            start_pos=start_pos,
            block_size=32,
            max_batch_size=32,
            max_prefill_chunk_size=2048,
            supports_batched_prefill=True,
            max_actual_page_table_width=layout.raw_capacity_width,
            canonical_page_table_width=canonical_page_table_width,
        )

    # The 4736-token tail pads to 8192, which would end past the table, but the
    # chunk walk stops at the chunk holding the last token.
    request = plan(layout.prefill_width)[0]
    assert cached_tokens + request.padded_sequence_length > layout.prefill_width * 32
    assert [chunk.chunk_start_idx for chunk in request.chunks] == [11264, 13312, 15360]
    assert request.chunks[-1].contains_last_token
    assert request.chunks[-1].chunk_start_idx + request.chunks[-1].chunk_size <= layout.prefill_width * 32

    with pytest.raises(ValueError, match="canonical page-table capacity"):
        plan(layout.raw_capacity_width)


@pytest.mark.host
def test_regular_page_table_uses_skip_sentinel_for_unallocated_tail():
    request = _plan(prompt_length=80)[0]

    assert not request.uses_chunked_prefill
    assert request.chunks[0].chunk_page_table is None
    assert torch.equal(request.page_table[0, :3], torch.arange(3, dtype=torch.int32))
    assert torch.all(request.page_table[0, 3:] == -1)


@pytest.mark.host
def test_chunked_full_table_keeps_in_range_filler_while_fill_table_uses_skip_sentinel():
    prompt_length = 4129
    cached_tokens = 96
    actual_blocks = math.ceil(prompt_length / 32)
    page_table = torch.full((1, 256), 10_000, dtype=torch.int32)
    page_table[0, :actual_blocks] = 100 + torch.arange(actual_blocks, dtype=torch.int32)
    tokens = torch.arange(prompt_length, dtype=torch.long).reshape(1, prompt_length)

    request = _plan_prefill_requests(
        tokens=tokens,
        page_table=page_table,
        prompt_lens=torch.tensor([prompt_length]),
        empty_slots=(0,),
        start_pos=torch.tensor([cached_tokens]),
        block_size=32,
        max_batch_size=32,
        max_prefill_chunk_size=2048,
        supports_batched_prefill=True,
        max_actual_page_table_width=256,
        canonical_page_table_width=264,
    )[0]

    assert request.uses_chunked_prefill
    assert torch.equal(request.page_table[0, :actual_blocks], page_table[0, :actual_blocks])
    assert torch.all(request.page_table[0, actual_blocks:] == 0)
    assert torch.all(request.page_table >= 0)
    assert not torch.any(request.page_table == 10_000)

    first, second = request.chunks
    assert torch.equal(first.chunk_page_table[0], page_table[0, 3:67])
    assert torch.equal(second.chunk_page_table[0, :63], page_table[0, 67:130])
    assert second.chunk_page_table[0, 63].item() == -1
    assert not torch.any(first.chunk_page_table == 10_000)
    assert not torch.any(second.chunk_page_table == 10_000)


@pytest.mark.host
def test_full_and_truncated_scheduler_tables_produce_equivalent_semantic_plans():
    prompt_length = 160
    cached_tokens = 32
    actual_width = 5
    full = _plan(prompt_length=prompt_length, cached_tokens=cached_tokens, page_width=256)[0]
    truncated = _plan(prompt_length=prompt_length, cached_tokens=cached_tokens, page_width=actual_width)[0]

    assert torch.equal(full.tokens, truncated.tokens)
    assert torch.equal(full.page_table, truncated.page_table)
    assert full.source_rows == truncated.source_rows
    assert full.slots == truncated.slots
    assert len(full.chunks) == len(truncated.chunks)
    assert torch.equal(full.chunks[0].chunk_page_table, truncated.chunks[0].chunk_page_table)


@pytest.mark.host
def test_q128_batching_pads_whole_wave_and_maps_noncontiguous_slots_to_local_rows():
    requests = _plan(prompt_length=80, slots=(7, 3, 11))

    assert [request.kind for request in requests] == ["batched"]
    assert [request.source_rows for request in requests] == [(0, 1, 2)]
    assert [request.slots for request in requests] == [(7, 3, 11)]
    assert [request.padded_batch_size for request in requests] == [4]
    assert torch.equal(requests[0].tokens[0, :80], torch.arange(80))
    assert torch.equal(requests[0].tokens[1, :80], torch.arange(80, 160))


@pytest.mark.host
def test_q128_batching_accepts_different_exact_prompt_lengths():
    tokens = torch.arange(3 * 128, dtype=torch.long).reshape(3, 128)
    page_table = torch.arange(3 * 256, dtype=torch.int32).reshape(3, 256)

    requests = _plan_prefill_requests(
        tokens=tokens,
        page_table=page_table,
        prompt_lens=torch.tensor([87, 115, 125]),
        empty_slots=[0, 1, 2],
        start_pos=torch.zeros(3, dtype=torch.long),
        block_size=32,
        max_batch_size=32,
        max_prefill_chunk_size=2048,
        supports_batched_prefill=True,
        max_actual_page_table_width=256,
        canonical_page_table_width=264,
    )

    assert len(requests) == 1
    assert [request.kind for request in requests] == ["batched"]
    assert requests[0].prompt_lengths == (87, 115, 125)
    assert requests[0].padded_sequence_length == 128
    assert requests[0].padded_batch_size == 4


@pytest.mark.host
@pytest.mark.parametrize(("prompt_lengths", "padded_length"), [((87, 115), 128), ((129, 900), 1024)])
def test_batched_prefill_copies_only_allocated_page_prefixes_and_sanitizes_tails(prompt_lengths, padded_length):
    rows = len(prompt_lengths)
    token_width = max(prompt_lengths)
    tokens = torch.arange(rows * token_width, dtype=torch.long).reshape(rows, token_width)
    page_table = 1000 + torch.arange(rows * 256, dtype=torch.int32).reshape(rows, 256)

    request = _plan_prefill_requests(
        tokens=tokens,
        page_table=page_table,
        prompt_lens=torch.tensor(prompt_lengths),
        empty_slots=[7, 3],
        start_pos=torch.zeros(rows, dtype=torch.long),
        block_size=32,
        max_batch_size=32,
        max_prefill_chunk_size=2048,
        supports_batched_prefill=True,
        max_actual_page_table_width=256,
        canonical_page_table_width=264,
    )[0]

    assert request.padded_sequence_length == padded_length
    for row, prompt_length in enumerate(prompt_lengths):
        actual_width = math.ceil(prompt_length / 32)
        assert torch.equal(request.page_table[row, :actual_width], page_table[row, :actual_width])
        assert torch.all(request.page_table[row, actual_width:] == -1)
    assert torch.all(request.page_table[len(prompt_lengths) :] == -1)


@pytest.mark.host
def test_batched_prefill_short_row_reuse_does_not_copy_stale_long_row_tail():
    tokens = torch.arange(3 * 128, dtype=torch.long).reshape(3, 128)
    page_table = torch.full((3, 256), 9_999, dtype=torch.int32)
    page_table[:, :4] = torch.arange(12, dtype=torch.int32).reshape(3, 4)

    request = _plan_prefill_requests(
        tokens=tokens,
        page_table=page_table,
        prompt_lens=torch.tensor([33, 80, 128]),
        empty_slots=(0, 1, 2),
        start_pos=torch.zeros(3, dtype=torch.long),
        block_size=32,
        max_batch_size=32,
        max_prefill_chunk_size=2048,
        supports_batched_prefill=True,
        max_prefill_batch_size=8,
        max_actual_page_table_width=256,
        canonical_page_table_width=264,
    )[0]

    assert torch.equal(request.page_table[0, :2], page_table[0, :2])
    assert torch.all(request.page_table[0, 2:] == -1)
    assert not torch.any(request.page_table == 9_999)


@pytest.mark.host
def test_omitted_batched_policy_preserves_only_legacy_contiguous_q128_behavior():
    contiguous = _inputs(prompt_length=80, rows=3)
    arguments = dict(
        tokens=contiguous[0],
        page_table=contiguous[1],
        prompt_lens=contiguous[2],
        start_pos=contiguous[3],
        block_size=32,
        max_batch_size=32,
        max_prefill_chunk_size=2048,
    )

    legacy = _plan_prefill_requests(empty_slots=(0, 1, 2), **arguments)
    noncontiguous = _plan_prefill_requests(empty_slots=(7, 3, 11), **arguments)
    longer = _plan_prefill_requests(
        tokens=torch.zeros((2, 1024), dtype=torch.long),
        page_table=torch.zeros((2, 256), dtype=torch.int32),
        prompt_lens=torch.full((2,), 1024, dtype=torch.long),
        empty_slots=(0, 1),
        start_pos=torch.zeros(2, dtype=torch.long),
        block_size=32,
        max_batch_size=32,
        max_prefill_chunk_size=2048,
    )

    assert len(legacy) == 1
    assert legacy[0].kind == "batched"
    assert legacy[0].padded_batch_size == 4
    assert [request.kind for request in noncontiguous] == ["single", "single", "single"]
    assert [request.kind for request in longer] == ["single", "single"]


@pytest.mark.host
def test_omitted_batched_policy_keeps_mixed_cache_hits_sequential():
    requests = _plan_prefill_requests(
        tokens=torch.zeros((3, 128), dtype=torch.long),
        page_table=torch.zeros((3, 256), dtype=torch.int32),
        prompt_lens=torch.tensor([80, 128, 96]),
        empty_slots=(0, 1, 2),
        start_pos=torch.tensor([0, 128, 0]),
        block_size=32,
        max_batch_size=32,
        max_prefill_chunk_size=2048,
    )

    assert [request.kind for request in requests] == ["single", "single"]
    assert [request.source_rows for request in requests] == [(0,), (2,)]


@pytest.mark.host
def test_omitted_batched_policy_keeps_legacy_padded_partial_trace_eligible():
    runtime = _runtime(supports_batched_prefill=None)
    tokens, page_table, prompt_lens, start_pos = _inputs(prompt_length=80, rows=3)

    prepared = runtime.prepare(
        tokens=tokens,
        page_table=page_table,
        prompt_lens=prompt_lens,
        start_pos=start_pos,
        empty_slots=(0, 1, 2),
    )

    assert len(prepared) == 1
    assert prepared[0].request.padded_batch_size == 4
    assert prepared[0].trace_signature is not None
    assert not hasattr(prepared[0].trace_signature, "active_batch_size")
    assert not hasattr(prepared[0].program_signatures[0], "active_batch_size")
    assert torch.all(prepared[0].request.page_table[3] == -1)

    tokens4, page_table4, prompt_lens4, start_pos4 = _inputs(prompt_length=80, rows=4)
    full = runtime.prepare(
        tokens=tokens4,
        page_table=page_table4,
        prompt_lens=prompt_lens4,
        start_pos=start_pos4,
        empty_slots=(0, 1, 2, 3),
    )[0]
    assert full.trace_signature is not None
    assert full.trace_signature == prepared[0].trace_signature
    assert full.program_signatures == prepared[0].program_signatures

    seen = []
    runtime.config.model.prefill_forward = lambda *args, **kwargs: seen.append(kwargs) or "hidden"
    device_inputs = PrefillDeviceInputs("tokens", "cos", "sin", "page", None, "positions", None)

    assert runtime._run_hidden_body(prepared[0].request, device_inputs) == "hidden"
    assert seen[0]["user_id"] == [0, 1, 2]


@pytest.mark.host
def test_mixed_lengths_batch_per_bucket_and_preserve_source_mapping():
    tokens = torch.arange(3 * 160, dtype=torch.long).reshape(3, 160)
    page_table = torch.arange(3 * 256, dtype=torch.int32).reshape(3, 256)
    requests = _plan_prefill_requests(
        tokens=tokens,
        page_table=page_table,
        prompt_lens=torch.tensor([33, 128, 129]),
        empty_slots=[4, 1, 9],
        start_pos=torch.zeros(3, dtype=torch.long),
        block_size=32,
        max_batch_size=32,
        max_prefill_chunk_size=2048,
        supports_batched_prefill=True,
        max_actual_page_table_width=256,
        canonical_page_table_width=264,
    )
    assert [request.kind for request in requests] == ["batched", "single"]
    assert [request.source_rows for request in requests] == [(0, 1), (2,)]
    assert [request.slots for request in requests] == [(4, 1), (9,)]
    assert [request.padded_sequence_length for request in requests] == [128, 1024]


@pytest.mark.host
def test_mixed_cache_hit_cached_and_batchable_rows_preserve_planning_page_rows_and_assembly(monkeypatch):
    runtime = _runtime()
    token_width = 1056
    tokens = torch.arange(4 * token_width, dtype=torch.long).reshape(4, token_width)
    page_table = 1000 + torch.arange(4 * 256, dtype=torch.int32).reshape(4, 256)
    prepared = runtime.prepare(
        tokens=tokens,
        page_table=page_table,
        prompt_lens=torch.tensor([87, 128, 120, 1056]),
        start_pos=torch.tensor([0, 128, 0, 32]),
        empty_slots=(7, 3, 11, 5),
    )

    assert [item.request.source_rows for item in prepared] == [(0, 2), (3,)]
    assert [item.request.slots for item in prepared] == [(7, 11), (5,)]
    assert torch.equal(prepared[0].request.page_table[0, :3], page_table[0, :3])
    assert prepared[0].request.page_table[0, 3].item() == -1
    assert torch.equal(prepared[0].request.page_table[1, :4], page_table[2, :4])

    batched_host = torch.zeros(1, 1, 32, runtime.config.model.vocab_size)
    batched_host[0, 0, 0, :] = 10
    batched_host[0, 0, 1, :] = 20
    cached_host = torch.zeros_like(batched_host)
    cached_host[0, 0, 31, :] = 30
    monkeypatch.setattr(runtime, "_release_or_retain_transient", lambda value: [])

    output = runtime.assemble(
        [
            (prepared[0], InvocationResult(batched_host, "batched-owned")),
            (prepared[1], InvocationResult(cached_host, "cached-owned")),
        ],
        batch_size=4,
    )

    assert output[:, 0, 0].tolist() == [10, 0, 20, 30]


@pytest.mark.host
@pytest.mark.parametrize(
    ("overrides"),
    [
        {"supports_batched_prefill": False},
        {"disable_batched_prefill": True},
    ],
)
def test_batched_prefill_policy_is_opt_in_and_has_runtime_escape_hatches(overrides):
    requests = _plan(prompt_length=80, slots=(0, 1), **overrides)

    assert [request.kind for request in requests] == ["single", "single"]


@pytest.mark.host
def test_disabled_batched_extract_keeps_batched_forward_and_uses_per_slot_postprocess(monkeypatch):
    runtime = _runtime(batched_prefill_batched_extract=False)
    tokens, page_table, prompt_lens, start_pos = _inputs(prompt_length=80, rows=2)
    prepared = runtime.prepare(
        tokens=tokens,
        page_table=page_table,
        prompt_lens=prompt_lens,
        start_pos=start_pos,
        empty_slots=(7, 3),
    )[0]
    hidden = torch.arange(2 * 128, dtype=torch.float32).reshape(1, 1, 256, 1)
    seen = []
    monkeypatch.setattr(postprocess_module.ttnn, "reshape", lambda value, shape: value.reshape(shape))

    def post_process_prefill_output(slot_hidden, last_token):
        seen.append((slot_hidden.clone(), last_token))
        return torch.full((1, 1, 32, runtime.config.model.vocab_size), len(seen), dtype=torch.float32)

    runtime.config.model.post_process_prefill_output = post_process_prefill_output
    monkeypatch.setattr(postprocess_module.ttnn, "untilize", lambda logits, **kwargs: logits)

    outputs = runtime.postprocessor.finish_regular_prefill(
        prepared,
        hidden,
        None,
        PrefillPositionInputs("unused-start", "unused-end", "unused-row"),
    )

    assert prepared.request.kind == "batched"
    assert [last_token for _, last_token in seen] == [79, 79]
    assert torch.equal(seen[0][0], hidden.reshape(2, 1, 128, 1)[0:1])
    assert torch.equal(seen[1][0], hidden.reshape(2, 1, 128, 1)[1:2])
    assert len(outputs) == 2

    assembled = runtime.assemble(
        [(prepared, InvocationResult(outputs, "owned"))],
        batch_size=2,
    )
    assert assembled[:, 0, 0].tolist() == [1, 2]


@pytest.mark.host
def test_disabled_batched_extract_uses_sequential_path_for_device_sampling():
    runtime = _runtime(batched_prefill_batched_extract=False)
    tokens, page_table, prompt_lens, start_pos = _inputs(prompt_length=80, rows=2)

    prepared = runtime.prepare(
        tokens=tokens,
        page_table=page_table,
        prompt_lens=prompt_lens,
        start_pos=start_pos,
        empty_slots=(7, 3),
        sampling_params=SamplingParams(temperature=1.0, top_k=32, top_p=0.08),
    )

    assert [item.request.kind for item in prepared] == ["single", "single"]


@pytest.mark.host
def test_batched_prefill_model_cap_falls_back_instead_of_splitting_wave():
    requests = _plan(
        prompt_length=1024,
        slots=tuple(range(32)),
        max_prefill_batch_size=8,
    )

    assert len(requests) == 32
    assert all(request.kind == "single" for request in requests)


@pytest.mark.host
def test_batched_prefill_active_30_pads_one_whole_wave_to_32():
    requests = _plan(
        prompt_length=128,
        slots=tuple(range(30)),
        max_prefill_batch_size=32,
    )

    assert len(requests) == 1
    assert requests[0].padded_batch_size == 32
    assert requests[0].source_rows == tuple(range(30))


@pytest.mark.host
def test_batched_prefill_active_15_pads_one_whole_wave_to_16():
    requests = _plan(
        prompt_length=128,
        slots=tuple(range(15)),
        max_prefill_batch_size=16,
    )

    assert len(requests) == 1
    assert requests[0].kind == "batched"
    assert requests[0].padded_batch_size == 16
    assert requests[0].source_rows == tuple(range(15))
    assert torch.all(requests[0].tokens[15] == 0)
    assert torch.all(requests[0].page_table[15] == -1)


@pytest.mark.host
def test_fixed_prefill_pads_a_lone_row_to_the_fixed_batch():
    requests = _plan(prompt_length=80, slots=(0,), fixed_prefill_batch_sizes=((128, 4),))

    assert len(requests) == 1
    assert requests[0].kind == "batched"
    assert requests[0].padded_batch_size == 4
    assert requests[0].source_rows == (0,)
    assert torch.all(requests[0].tokens[1:] == 0)
    assert torch.all(requests[0].page_table[1:] == -1)


@pytest.mark.host
def test_fixed_prefill_splits_rows_into_waves_of_exactly_the_fixed_batch():
    requests = _plan(prompt_length=128, slots=tuple(range(5)), fixed_prefill_batch_sizes=((128, 4),))

    assert [request.kind for request in requests] == ["batched", "batched"]
    assert [request.padded_batch_size for request in requests] == [4, 4]
    assert [request.source_rows for request in requests] == [(0, 1, 2, 3), (4,)]


@pytest.mark.host
def test_fixed_prefill_keeps_cached_rows_and_unfixed_buckets_sequential():
    rows = 4
    tokens = torch.arange(rows * 1000, dtype=torch.long).reshape(rows, 1000)
    page_table = torch.arange(rows * 256, dtype=torch.int32).reshape(rows, 256)
    # Rows 0 and 2 pad to 128 uncached; row 1 pads to 128 behind a cached prefix; row 3 pads to 1024.
    prompt_lens = torch.tensor([100, 100, 90, 1000], dtype=torch.long)
    start_pos = torch.tensor([0, 32, 0, 0], dtype=torch.long)

    requests = _plan_prefill_requests(
        tokens=tokens,
        page_table=page_table,
        prompt_lens=prompt_lens,
        empty_slots=tuple(range(rows)),
        start_pos=start_pos,
        block_size=32,
        max_batch_size=32,
        max_prefill_chunk_size=2048,
        supports_batched_prefill=True,
        max_prefill_batch_size=8,
        max_actual_page_table_width=256,
        canonical_page_table_width=264,
        fixed_prefill_batch_sizes=((128, 4),),
    )

    assert [(request.kind, request.source_rows, request.padded_batch_size) for request in requests] == [
        ("batched", (0, 2), 4),
        ("single", (1,), 1),
        ("single", (3,), 1),
    ]


@pytest.mark.host
def test_fixed_prefill_turns_dynamic_batching_off_at_unfixed_buckets():
    # The dynamic planner would fold these three 1024 rows into one batch-4 wave.
    dynamic = _plan(prompt_length=1024, slots=(0, 1, 2))
    fixed = _plan(prompt_length=1024, slots=(0, 1, 2), fixed_prefill_batch_sizes=((128, 4),))

    assert [request.kind for request in dynamic] == ["batched"]
    assert [request.kind for request in fixed] == ["single", "single", "single"]


@pytest.mark.host
def test_disable_batched_prefill_wins_over_fixed_prefill():
    requests = _plan(
        prompt_length=128,
        slots=(0, 1, 2),
        disable_batched_prefill=True,
        fixed_prefill_batch_sizes=((128, 4),),
    )

    assert [request.kind for request in requests] == ["single", "single", "single"]


@pytest.mark.host
def test_fixed_prefill_signatures_do_not_depend_on_active_rows(monkeypatch):
    monkeypatch.delenv("DISABLE_BATCHED_PREFILL", raising=False)
    runtime = _runtime(fixed_prefill_batch_sizes=((128, 4),))

    def prepare(rows):
        tokens, page_table, prompt_lens, start_pos = _inputs(prompt_length=80, rows=rows)
        return runtime.prepare(
            tokens=tokens,
            page_table=page_table,
            prompt_lens=prompt_lens,
            start_pos=start_pos,
            empty_slots=tuple(range(rows)),
        )

    lone, three = prepare(1), prepare(3)

    assert len(lone) == len(three) == 1
    assert runtime.config.fixed_prefill_batch_sizes == ((128, 4),)
    assert lone[0].request.padded_batch_size == three[0].request.padded_batch_size == 4
    assert lone[0].program_signatures == three[0].program_signatures
    assert lone[0].trace_signature == three[0].trace_signature


@pytest.mark.host
@pytest.mark.parametrize(
    ("pairs", "overrides", "error", "message"),
    [
        (((100, 4),), {}, ValueError, "bucket 100 is not a prefill bucket"),
        (((4096, 4),), {}, ValueError, "bucket 4096 exceeds max_prefill_chunk_size 2048"),
        (((128, 4), (128, 8)), {}, ValueError, "repeats bucket 128"),
        (((128, 1),), {}, ValueError, "use sequential prefill"),
        (((128, 3),), {}, ValueError, "batch 3 must be one of"),
        (((128, 16),), {}, ValueError, "batch 16 exceeds max_prefill_batch_size 8"),
        (((128, 4),), {"supports_batched_prefill": False}, ValueError, "supports batched prefill"),
        (((128, 4),), {"supports_batched_prefill": None}, ValueError, "supports batched prefill"),
        ([(128, 4)], {}, TypeError, "must be a tuple"),
        (((128,),), {}, TypeError, "must be a .bucket, batch. pair"),
    ],
    ids=(
        "not-a-bucket",
        "above-chunk-cap",
        "duplicate-bucket",
        "batch-one",
        "unsupported-batch",
        "above-model-cap",
        "no-batched-support",
        "legacy-batching",
        "not-a-tuple",
        "not-a-pair",
    ),
)
def test_fixed_prefill_refuses_unservable_pairs_at_resolve(pairs, overrides, error, message, expect_error):
    with expect_error(error, message):
        _runtime(fixed_prefill_batch_sizes=pairs, **overrides)


@pytest.mark.host
def test_fixed_prefill_refuses_pairs_beyond_lane_or_token_limits(expect_error):
    from tt_transformers.llm_runtime.prefill.config import _validate_fixed_prefill_batch_sizes

    limits = dict(supports_batched_prefill=True, max_prefill_batch_size=32, max_prefill_chunk_size=8192)
    with expect_error(ValueError, "batch 16 exceeds max_batch_size 8"):
        _validate_fixed_prefill_batch_sizes(((128, 16),), max_batch_size=8, **limits)
    with expect_error(ValueError, "folds 131072 tokens per wave"):
        _validate_fixed_prefill_batch_sizes(((4096, 32),), max_batch_size=32, **limits)
    _validate_fixed_prefill_batch_sizes(((2048, 32), (128, 16)), max_batch_size=32, **limits)


@pytest.mark.host
def test_fixed_prefill_survives_page_table_layout_replacement():
    runtime = _runtime(fixed_prefill_batch_sizes=((128, 4),))

    runtime.configure_page_table_layout(
        PageTableLayout(block_size=32, raw_capacity_width=128, prefill_width=136, decode_width=128)
    )

    assert runtime.config.fixed_prefill_batch_sizes == ((128, 4),)


@pytest.mark.host
@pytest.mark.parametrize(
    ("fixed_batch", "lane", "expected"),
    [
        (None, 32, (True, ())),
        (16, 32, (False, ((128, 16),))),
        (16, 16, (False, ((128, 16),))),
        (16, 12, (False, ((128, 8),))),
        (16, 2, (False, ((128, 2),))),
        (16, 1, (True, ())),
    ],
)
def test_serving_prefill_policy_fits_the_wave_to_the_lane(fixed_batch, lane, expected):
    from tt_transformers.llm_runtime.prefill.config import serving_prefill_policy

    assert serving_prefill_policy(fixed_batch, lane) == expected


@pytest.mark.host
def test_active_15_and_16_share_complete_program_and_trace_signatures(monkeypatch):
    runtime = _runtime(max_prefill_batch_size=16)

    def prepare(rows):
        tokens, page_table, prompt_lens, start_pos = _inputs(prompt_length=80, rows=rows)
        return runtime.prepare(
            tokens=tokens,
            page_table=page_table,
            prompt_lens=prompt_lens,
            start_pos=start_pos,
            empty_slots=tuple(range(rows)),
        )[0]

    partial = prepare(15)
    full = prepare(16)

    assert partial.request.padded_batch_size == full.request.padded_batch_size == 16
    assert partial.program_signatures == full.program_signatures
    assert partial.trace_signature == full.trace_signature

    monkeypatch.setattr(postprocess_module.ttnn, "synchronize_device", lambda mesh: None)
    compiler = ProgramCompiler("mesh", lambda: object())
    first = compiler.compile(partial.program_signatures[0], lambda _: torch.zeros(1))
    second = compiler.compile(
        full.program_signatures[0],
        lambda _: pytest.fail("shared padded program was recompiled"),
    )
    assert second is first

    fills = []
    monkeypatch.setattr(
        runtime,
        "_run_hidden_body",
        lambda request, device_inputs, *, fill_rows=None: fills.append(fill_rows) or "hidden",
    )
    persistent = PrefillHiddenPersistentInputs(device_inputs="device-inputs")
    partial_plan = runtime.capture_plan(partial)
    full_plan = runtime.capture_plan(full)
    assert partial_plan.schema_fingerprint == full_plan.schema_fingerprint
    assert partial_plan.capture(persistent) == full_plan.capture(persistent) == "hidden"
    assert fills == [16, 16]


@pytest.mark.host
def test_dp2_lane_local_active_15_waves_each_pad_to_16():
    lane_requests = [
        _plan(
            prompt_length=128,
            slots=tuple(range(15)),
            max_batch_size=16,
            max_prefill_batch_size=16,
        )[0]
        for _ in range(2)
    ]

    assert sum(len(request.source_rows) for request in lane_requests) == 30
    assert [request.padded_batch_size for request in lane_requests] == [16, 16]


@pytest.mark.host
def test_batched_prefill_arbitrary_lane_capacity_falls_back_without_padding_to_capacity():
    requests = _plan(
        prompt_length=128,
        slots=tuple(range(9)),
        max_batch_size=12,
        max_prefill_batch_size=16,
    )

    assert len(requests) == 9
    assert all(request.kind == "single" for request in requests)


@pytest.mark.host
def test_batched_prefill_without_a_supported_whole_wave_size_falls_back_sequentially():
    tokens, page_table, prompt_lens, start_pos = _inputs(prompt_length=128, rows=33)

    requests = _plan_prefill_requests(
        tokens=tokens,
        page_table=page_table,
        prompt_lens=prompt_lens,
        empty_slots=tuple(range(33)),
        start_pos=start_pos,
        block_size=32,
        max_batch_size=33,
        max_prefill_chunk_size=2048,
        supports_batched_prefill=True,
        max_prefill_batch_size=32,
        max_actual_page_table_width=256,
        canonical_page_table_width=264,
    )

    assert len(requests) == 33
    assert all(request.kind == "single" for request in requests)


@pytest.mark.host
@pytest.mark.parametrize("prompt_length", [129, 1024, 1025, 2048])
def test_batched_prefill_accepts_arbitrary_uniform_length_buckets_through_chunk_limit(prompt_length):
    requests = _plan(prompt_length=prompt_length, slots=(0, 1))

    assert len(requests) == 1
    assert requests[0].kind == "batched"
    assert requests[0].padded_sequence_length <= 2048


@pytest.mark.host
def test_batched_prefill_strict_token_guard_rejects_128k_fold():
    requests = _plan(
        prompt_length=4096,
        slots=tuple(range(32)),
        maximum=4096,
        max_prefill_batch_size=32,
    )

    assert len(requests) == 32
    assert all(request.kind == "single" for request in requests)


@pytest.mark.host
@pytest.mark.parametrize(
    ("prompt_length", "expected_kind"),
    [(2048, "batched"), (4096, "single"), (4097, "single")],
)
def test_batched_prefill_strict_token_budget_boundary(prompt_length, expected_kind):
    requests = _plan(
        prompt_length=prompt_length,
        slots=tuple(range(32)),
        maximum=8192,
        max_prefill_batch_size=32,
    )

    if expected_kind == "batched":
        assert len(requests) == 1
    else:
        assert len(requests) == 32
    assert all(request.kind == expected_kind for request in requests)


@pytest.mark.host
def test_disable_batched_prefill_environment_is_checked_per_prepare(monkeypatch):
    runtime = _runtime()
    tokens, page_table, prompt_lens, start_pos = _inputs(prompt_length=80, rows=2)
    kwargs = {
        "tokens": tokens,
        "page_table": page_table,
        "prompt_lens": prompt_lens,
        "start_pos": start_pos,
        "empty_slots": (0, 1),
    }

    assert [prepared.request.kind for prepared in runtime.prepare(**kwargs)] == ["batched"]
    monkeypatch.setenv("DISABLE_BATCHED_PREFILL", "1")
    assert [prepared.request.kind for prepared in runtime.prepare(**kwargs)] == ["single", "single"]


@pytest.mark.host
def test_program_signatures_are_material_and_trace_classification_is_separate_from_planning():
    runtime = _runtime()

    def prepare(prompt_length, cached_tokens=0, sampling_params=None):
        tokens, page_table, prompt_lens, start_pos = _inputs(
            prompt_length=prompt_length,
            cached_tokens=cached_tokens,
        )
        return runtime.prepare(
            tokens=tokens,
            page_table=page_table,
            prompt_lens=prompt_lens,
            start_pos=start_pos,
            sampling_params=sampling_params,
        )[0]

    logits = prepare(80)
    topk = prepare(80, sampling_params=SamplingParams(temperature=1.0, top_k=32, top_p=0.08))
    cached = prepare(112, cached_tokens=32)
    multi = prepare(4096)

    assert logits.program_signatures != topk.program_signatures
    assert dict(logits.program_signatures[0].key_material())["sampling_path"] == "logits"
    assert logits.trace_signature is not None
    assert cached.trace_signature is not None
    assert cached.trace_signature.operation_variant == "chunked"
    assert multi.trace_signature is None
    assert logits.request.uses_chunked_prefill is False
    assert cached.request.uses_chunked_prefill is True


@pytest.mark.host
def test_prefill_signature_keys_and_trace_fingerprints_have_stable_goldens():
    program_signature = PrefillProgramSignature(
        operation_variant="regular-batched",
        padded_batch_size=16,
        invocation_sequence_length=128,
        page_table_width=32,
        chunk_page_table_width=None,
        sampling_path="topk",
    )
    trace_signature = PrefillTraceSignature(
        operation_variant="chunked",
        padded_batch_size=1,
        padded_sequence_length=512,
        page_table_width=32,
        chunk_page_table_width=4,
    )
    prepared = PreparedPrefill(
        request=SimpleNamespace(),
        sampling_params=SamplingParams(temperature=1.0, top_k=32, top_p=0.08),
        sampling_path="topk",
        program_signatures=(program_signature,),
        trace_signature=trace_signature,
    )

    assert ProgramKey.from_signature(program_signature).digest == (
        "1fb47a00a66b522391f24ce966d44cbfe133b2623f5e2f7ae03cf2c31f6a42c5"
    )
    assert TraceKey.from_signature(trace_signature).digest == (
        "4b71c7b3d465fe51a661a621c45b7952f7cc7028adb171d7e9b17161b07113b0"
    )
    assert capture_schema_fingerprint(prepared) == (
        "prefill-hidden-v2",
        trace_signature,
        (
            "operation_variant",
            "padded_batch_size",
            "padded_sequence_length",
            "page_table_width",
            "chunk_page_table_width",
        ),
    )
    assert workspace_fingerprint(prepared, sampling_output_rows=32) == (
        "prefill-postprocess-v1",
        "topk",
        32,
        True,
    )

    assert ProgramKey.from_signature(
        dataclasses.replace(program_signature, penalties_enabled=True)
    ) != ProgramKey.from_signature(program_signature)
    assert ProgramKey.from_signature(
        dataclasses.replace(program_signature, logprobs_enabled=True)
    ) != ProgramKey.from_signature(program_signature)
    assert TraceKey.from_signature(
        dataclasses.replace(trace_signature, sampling_path="topk")
    ) != TraceKey.from_signature(trace_signature)


@pytest.mark.host
def test_cached_offsets_share_one_chunk_trace_identity_and_can_trace_contract():
    runtime = _runtime()

    def prepare(prompt_length, cached_tokens):
        tokens, page_table, prompt_lens, start_pos = _inputs(
            prompt_length=prompt_length,
            cached_tokens=cached_tokens,
        )
        assert runtime.can_trace(tokens=tokens, prompt_lens=prompt_lens, start_pos=start_pos)
        return runtime.prepare(
            tokens=tokens,
            page_table=page_table,
            prompt_lens=prompt_lens,
            start_pos=start_pos,
        )[0]

    cached_32 = prepare(112, 32)
    resumed_64 = prepare(144, 64)

    assert cached_32.trace_signature == resumed_64.trace_signature
    assert cached_32.program_signatures == resumed_64.program_signatures
    assert cached_32.trace_signature.chunk_page_table_width == 4
    assert torch.all(cached_32.request.page_table >= 0)
    assert cached_32.request.chunks[0].chunk_page_table[0, -1].item() == -1


@pytest.mark.host
def test_fixed_chunk_trace_family_exposes_host_replay_steps_and_dynamic_capture_start():
    runtime = _runtime(trace_lengths=(128, 1024, 2048))
    tokens, page_table, prompt_lens, start_pos = _inputs(prompt_length=4096)
    prepared = runtime.prepare(
        tokens=tokens,
        page_table=page_table,
        prompt_lens=prompt_lens,
        start_pos=start_pos,
    )[0]

    assert prepared.trace_signature is not None
    assert prepared.trace_signature.operation_variant == "chunked"
    assert prepared.trace_signature.padded_sequence_length == 2048
    assert len(prepared.request.chunks) == 2
    assert len(prepared.program_signatures) == 1
    assert torch.all(prepared.request.page_table >= 0)

    persistent = PrefillHiddenPersistentInputs(
        device_inputs=PrefillDeviceInputs("tokens", "cos", "sin", "page", "chunk-page", "positions", "start")
    )
    captured = []
    runtime.config.model.prefill_forward = lambda *args, **kwargs: captured.append(kwargs) or "hidden"

    assert runtime.capture_plan(prepared).capture(persistent) == "hidden"
    assert captured[0]["chunk_start_idx"] is None
    assert captured[0]["chunk_start_idx_tensor"] == "start"


@pytest.mark.host
def test_chunk_trace_refresh_updates_token_start_tables_rotary_and_preserves_b6_tables(monkeypatch):
    runtime = _runtime(trace_lengths=(128, 1024, 2048))
    tokens, page_table, prompt_lens, start_pos = _inputs(prompt_length=4129)
    prepared = runtime.prepare(
        tokens=tokens,
        page_table=page_table,
        prompt_lens=prompt_lens,
        start_pos=start_pos,
    )[0]
    chunk = prepared.request.chunks[-1]
    assert chunk.chunk_start_idx == 4096
    assert torch.all(prepared.request.page_table >= 0)
    assert torch.any(chunk.chunk_page_table == -1)

    host_calls = []
    monkeypatch.setattr(
        runtime.inputs,
        "prepare_host_inputs",
        lambda token_slice, full_table, **kwargs: host_calls.append((token_slice, full_table, kwargs))
        or PrefillHostInputs("host-token", "host-position", "host-page", "host-chunk", "host-start"),
    )
    copies = []
    monkeypatch.setattr(
        prefill_inputs_module,
        "copy_into_device_tensors",
        lambda host, device=None, mesh_device=None: copies.append((host, device)) or device,
    )
    runtime.config.model.prepare_prefill_rot_mats = lambda positions: ("new-cos", "new-sin")
    rotary_copies = []
    monkeypatch.setattr(
        postprocess_module.ttnn,
        "copy",
        lambda *, input_a, input_b: rotary_copies.append((input_a, input_b)),
    )
    released = []
    monkeypatch.setattr(runtime.inputs, "_release_transient", lambda value: released.append(value) or [])
    persistent = PrefillHiddenPersistentInputs(
        device_inputs=PrefillDeviceInputs("tokens", "cos", "sin", "page", "chunk-page", "positions", "start")
    )
    workspace = PrefillReplayState(
        position_inputs=PrefillPositionInputs("slice-start", "slice-end", "row"),
        kpt=None,
        position_signature=32,
    )

    runtime.refresh_trace(prepared, persistent, workspace, chunk)

    assert host_calls[0][2]["start_pos"] == 4096
    assert host_calls[0][2]["chunk_start_idx"] == 4096
    assert host_calls[0][2]["chunk_page_table"] is chunk.chunk_page_table
    assert copies == [
        (
            ("host-token", "host-position", "host-page", "host-chunk", "host-start"),
            ("tokens", "positions", "page", "chunk-page", "start"),
        )
    ]
    assert rotary_copies == [("new-cos", "cos"), ("new-sin", "sin")]
    assert released == [("new-cos", "new-sin")]


@pytest.mark.host
def test_q128_single_topk_tile_is_program_material_but_not_trace_material():
    runtime = _runtime()
    sampling = SamplingParams(temperature=1.0, top_k=32, top_p=0.08)

    def prepare(prompt_length, sampling_params):
        tokens, page_table, prompt_lens, start_pos = _inputs(prompt_length=prompt_length)
        return runtime.prepare(
            tokens=tokens,
            page_table=page_table,
            prompt_lens=prompt_lens,
            start_pos=start_pos,
            sampling_params=sampling_params,
        )[0]

    first_tile = prepare(32, sampling)
    third_tile = prepare(96, sampling)
    first_program = first_tile.program_signatures[0]
    third_program = third_tile.program_signatures[0]

    assert first_program.last_token_tile_start == 0
    assert third_program.last_token_tile_start == 64
    assert first_program != third_program
    assert first_tile.trace_signature == third_tile.trace_signature
    assert prepare(32, None).program_signatures[0].last_token_tile_start is None


@pytest.mark.host
def test_sampling_variants_of_one_body_share_a_trace_with_distinct_alias_workspaces():
    """Sampling runs after the hidden trace replays, so the logits, argmax and
    top-k variants of one prefill capture the same body. They register one
    trace identity, and each program alias keeps its own postprocess workspace."""
    runtime = _runtime(allow_force_argmax=True)
    tokens, page_table, prompt_lens, start_pos = _inputs(prompt_length=80)

    def prepare(sampling_params):
        return runtime.prepare(
            tokens=tokens,
            page_table=page_table,
            prompt_lens=prompt_lens,
            start_pos=start_pos,
            sampling_params=sampling_params,
        )[0]

    logits = prepare(None)
    argmax = prepare(SamplingParams(temperature=0.0, top_k=1, top_p=1.0))
    topk = prepare(SamplingParams(temperature=1.0, top_k=32, top_p=0.08))
    plans = [runtime.capture_plan(prepared) for prepared in (logits, argmax, topk)]

    assert {prepared.trace_signature.sampling_path for prepared in (logits, argmax, topk)} == {
        "logits",
        "argmax",
        "topk",
    }
    assert len({prepared.trace_signature for prepared in (logits, argmax, topk)}) == 3
    assert len({plan.signature for plan in plans}) == 1
    assert plans[0].signature.sampling_path == "logits"
    assert len({plan.schema_fingerprint for plan in plans}) == 1
    assert len({plan.workspace_fingerprint for plan in plans}) == 3
    assert all("topk" not in repr(plan.schema_fingerprint) for plan in plans)
    assert all("argmax" not in repr(plan.schema_fingerprint) for plan in plans)


@pytest.mark.host
def test_finish_trace_reports_nested_persistent_logprob_and_intermediate_ownership(monkeypatch):
    runtime = _runtime()
    tokens, page_table, prompt_lens, start_pos = _inputs(prompt_length=80)
    prepared = runtime.prepare(
        tokens=tokens,
        page_table=page_table,
        prompt_lens=prompt_lens,
        start_pos=start_pos,
        sampling_params=SamplingParams(temperature=1.0, top_k=32, top_p=0.08),
    )[0]
    hidden = object()
    sampled_output = object()
    sampled_output_alias = object()
    logprob_output = object()
    logits = object()
    selected = object()
    workspace = PrefillReplayState(
        position_inputs=PrefillPositionInputs("start", "end", "row"),
        kpt=("k", "p", "t"),
        sampled_output=sampled_output,
    )

    def finish(*args, owned, **kwargs):
        owned.extend((hidden, logits, selected, (sampled_output_alias, logprob_output)))
        return sampled_output_alias, logprob_output

    monkeypatch.setattr(runtime.postprocessor, "finish_regular_prefill", finish)

    result = runtime.finish_trace(prepared, hidden, workspace)

    assert result.value == (sampled_output_alias, logprob_output)
    assert result.owned == (logits, selected, (logprob_output,))
    assert result.replay_ownership.trace_owned_hidden_output is hidden
    assert result.replay_ownership.nested_persistent_output is sampled_output
    assert result.replay_ownership.new_logprob_output is logprob_output
    assert result.replay_ownership.replay_local_intermediates == (logits, selected)


@pytest.mark.host
def test_cached_chunk_trace_logits_row_pick_the_logical_last_token_for_assembly(monkeypatch):
    runtime = _runtime(trace_lengths=(128, 1024, 2048))
    tokens, page_table, prompt_lens, start_pos = _inputs(prompt_length=160, cached_tokens=32)
    prepared = runtime.prepare(
        tokens=tokens,
        page_table=page_table,
        prompt_lens=prompt_lens,
        start_pos=start_pos,
    )[0]
    assert prepared.request.uses_chunked_prefill
    assert prepared.request.last_token_indices == (159,)
    assert prepared.request.cached_tokens == (32,)

    seen = []

    def postprocess(hidden, last_token, *, last_token_slice, last_token_index):
        seen.append((hidden, last_token, last_token_slice, last_token_index))
        if last_token_index is not None:
            # Device-side row pick: the single output row carries the logical last token (127).
            return torch.full((1, 1, 1, 8), float(last_token))
        return torch.arange(32, dtype=torch.float32).reshape(1, 1, 32, 1).expand(-1, -1, -1, 8)

    runtime.config.model.post_process_prefill_output = postprocess
    monkeypatch.setattr(postprocess_module.ttnn, "untilize", lambda logits, **kwargs: logits)
    workspace = PrefillReplayState(
        position_inputs=PrefillPositionInputs("slice-start", "slice-end", "row-index"),
        kpt=None,
        sampled_output=None,
    )

    result = runtime.finish_trace(prepared, "hidden", workspace)
    output = runtime.assemble([(prepared, result)], batch_size=1)

    assert seen == [("hidden", 127, ("slice-start", "slice-end"), "row-index")]
    assert torch.equal(output[0, 0], torch.full((runtime.config.model.vocab_size,), 127.0))


@pytest.mark.host
def test_static_q128_single_topk_uses_tile_output_and_exact_host_row(monkeypatch):
    runtime = _runtime()
    tokens, page_table, prompt_lens, start_pos = _inputs(prompt_length=80)
    sampling = SamplingParams(temperature=0.0, top_k=1, top_p=1.0)
    prepared = runtime.prepare(
        tokens=tokens,
        page_table=page_table,
        prompt_lens=prompt_lens,
        empty_slots=[0],
        start_pos=start_pos,
        sampling_params=sampling,
    )[0]
    seen = []

    def post_process_prefill_output(
        hidden_states,
        last_token_idx,
        last_token_slice=None,
        last_token_index=None,
    ):
        seen.append(((hidden_states, last_token_idx), {}))
        return hidden_states

    runtime.config.model.post_process_prefill_output = post_process_prefill_output
    sliced = []

    def slice_logits(value, start, end):
        sliced.append((start, end))
        return value[:, :, start[2] : end[2], :]

    sampled = []
    monkeypatch.setattr(postprocess_module.ttnn, "slice", slice_logits)
    monkeypatch.setattr(
        runtime.postprocessor,
        "sample_device",
        lambda logits, kpt, sampling, sampled_output=None, **kwargs: sampled.append((logits, sampled_output))
        or sampled_output,
    )

    assert runtime.postprocessor.sampling_output_rows(prepared) == 32
    assert (
        runtime.postprocessor.finish_regular_prefill(
            prepared,
            torch.zeros(1, 1, 128, runtime.config.model.vocab_size),
            "kpt",
            PrefillPositionInputs("dynamic-start", "dynamic-end", "dynamic-row"),
            sampled_output="sampled",
        )
        == "sampled"
    )
    assert len(seen) == 1
    assert seen[0][0][0].shape == (1, 1, 128, runtime.config.model.vocab_size)
    assert seen[0][0][1] == 79
    assert seen[0][1] == {}
    assert sliced == [((0, 0, 0, 0), (1, 1, 32, runtime.config.model.vocab_size))]
    assert len(sampled) == 1
    assert sampled[0][0].shape == (1, 1, 32, runtime.config.model.vocab_size)
    assert sampled[0][1] == "sampled"

    host_tokens = torch.zeros(1, 1, 32, 1, dtype=torch.int64)
    host_tokens[0, 0, 15, 0] = 123
    host_log_probs = torch.arange(32, dtype=torch.float32).reshape(1, 1, 1, 32)
    released = []
    monkeypatch.setattr(runtime, "_release_or_retain_transient", lambda value: released.append(value) or [])
    output, log_probs = runtime.assemble(
        [(prepared, InvocationResult((host_tokens, host_log_probs), "owned"))],
        batch_size=1,
        sampling_params=sampling,
    )

    assert output.tolist() == [123]
    assert log_probs.item() == 15.0
    assert released == ["owned"]


@pytest.mark.host
def test_static_q128_output_sizing_does_not_change_chunked_or_non_q128_paths():
    sampling = SamplingParams(temperature=0.0, top_k=1, top_p=1.0)

    def prepare(runtime, prompt_length, cached_tokens=0):
        tokens, page_table, prompt_lens, start_pos = _inputs(
            prompt_length=prompt_length,
            cached_tokens=cached_tokens,
        )
        return runtime.prepare(
            tokens=tokens,
            page_table=page_table,
            prompt_lens=prompt_lens,
            empty_slots=[0],
            start_pos=start_pos,
            sampling_params=sampling,
        )[0]

    runtime = _runtime(sampling_batch_size=32)
    static = prepare(runtime, 80)
    assert runtime.postprocessor.sampling_output_rows(static) == 32

    runtime = _runtime(sampling_batch_size=16)
    static = prepare(runtime, 80)
    assert runtime.postprocessor.sampling_output_rows(static) == 16

    runtime = _runtime(sampling_batch_size=1)
    cached = prepare(runtime, 160, cached_tokens=32)
    non_q128 = prepare(runtime, 129)
    assert runtime.postprocessor.sampling_output_rows(cached) == 1
    assert runtime.postprocessor.sampling_output_rows(non_q128) == 1


@pytest.mark.host
def test_prefill_sampling_logits_are_fit_to_runtime_sampling_rows(monkeypatch):
    runtime = _runtime()
    too_many = torch.ones(1, 1, 128, runtime.config.model.vocab_size)
    too_few = torch.ones(1, 1, 1, runtime.config.model.vocab_size)
    exact = torch.ones(1, 1, 32, runtime.config.model.vocab_size)
    sliced = []
    padded = []

    def slice_logits(value, start, end):
        sliced.append((start, end))
        return value[:, :, start[2] : end[2], :]

    def pad_logits(tensor, padding, **kwargs):
        fill = kwargs["value"]
        padded.append((padding, fill))
        pad_rows = padding[2][1]
        return torch.cat(
            [
                tensor,
                torch.full((1, 1, pad_rows, tensor.shape[3]), fill, dtype=tensor.dtype),
            ],
            dim=2,
        )

    monkeypatch.setattr(postprocess_module.ttnn, "slice", slice_logits)
    monkeypatch.setattr(postprocess_module.ttnn, "pad", pad_logits)

    assert fit_prefill_sampling_logits(exact, 32) is exact
    assert fit_prefill_sampling_logits(too_many, 32).shape[2] == 32
    assert sliced == [((0, 0, 0, 0), (1, 1, 32, runtime.config.model.vocab_size))]
    assert fit_prefill_sampling_logits(too_few, 32).shape[2] == 32
    assert padded == [([(0, 0), (0, 0), (0, 31), (0, 0)], 0.0)]


@pytest.mark.host
@pytest.mark.parametrize(
    ("allow_force_argmax", "sampling_params", "expected_path"),
    [
        (True, SamplingParams(temperature=0.0, top_k=32, top_p=0.08), "argmax"),
        (False, SamplingParams(temperature=0.0, top_k=32, top_p=0.08), "topk"),
        (True, SamplingParams(temperature=1.0, top_k=32, top_p=0.08), "topk"),
    ],
)
def test_prepare_selects_single_prefill_sampling_path(allow_force_argmax, sampling_params, expected_path):
    runtime = _runtime(allow_force_argmax=allow_force_argmax)
    tokens, page_table, prompt_lens, start_pos = _inputs(prompt_length=80)

    prepared = runtime.prepare(
        tokens=tokens,
        page_table=page_table,
        prompt_lens=prompt_lens,
        empty_slots=[0],
        start_pos=start_pos,
        sampling_params=sampling_params,
    )[0]

    assert prepared.sampling_path == expected_path
    assert prepared.program_signatures[0].sampling_path == expected_path


@pytest.mark.host
def test_prepare_classifies_once_and_invoke_uses_only_sequence_runner(monkeypatch):
    runtime = _runtime()
    tokens, page_table, prompt_lens, start_pos = _inputs(prompt_length=160, cached_tokens=32)
    prepared = runtime.prepare(
        tokens=tokens,
        page_table=page_table,
        prompt_lens=prompt_lens,
        empty_slots=[0],
        start_pos=start_pos,
    )[0]
    seen = []
    expected = InvocationResult("value", "owned")

    def run_sequence(received, *, count_tokens=True):
        seen.append((received, count_tokens))
        return expected

    monkeypatch.setattr(runtime.sequence_runner, "run", run_sequence)
    assert runtime.invoke(prepared) is expected
    assert seen == [(prepared, True)]
    assert not hasattr(runtime, "_run_regular_prefill")
    assert not hasattr(runtime, "_run_chunked_prefill")


@pytest.mark.host
def test_cached_one_chunk_uses_chunk_model_contract(monkeypatch):
    runtime = _runtime()
    request = _plan(prompt_length=160, cached_tokens=32)[0]
    prepared = SimpleNamespace(request=request, sampling_params=None, sampling_path="logits")
    chunk = request.chunks[0]
    device_inputs = PrefillDeviceInputs("tokens", "cos", "sin", "page", "chunk-page", "pos", "chunk-start")
    position_inputs = PrefillPositionInputs("slice-start", "slice-end", "row")
    seen = []

    def prefill_forward(
        x_embed,
        rot_mats,
        user_id=0,
        page_table=None,
        chunk_page_table=None,
        chunk_start_idx=None,
        get_last_token=-1,
        batch_size=1,
        chunk_start_idx_tensor=None,
        last_token_slice=None,
        last_token_index=None,
    ):
        seen.append(
            (
                (x_embed, rot_mats),
                {
                    "user_id": user_id,
                    "page_table": page_table,
                    "chunk_page_table": chunk_page_table,
                    "chunk_start_idx": chunk_start_idx,
                    "get_last_token": get_last_token,
                    "chunk_start_idx_tensor": chunk_start_idx_tensor,
                    "last_token_slice": last_token_slice,
                    "last_token_index": last_token_index,
                },
            )
        )
        return "output"

    def fail_regular_model_body(request, device_inputs):
        pytest.fail("regular model body used")

    runtime.config.model.prefill_forward = prefill_forward
    monkeypatch.setattr(runtime, "_run_hidden_body", fail_regular_model_body)

    assert runtime.sequence_runner._execute_step(prepared, chunk, device_inputs, position_inputs) == "output"
    assert seen == [
        (
            ("tokens", ["cos", "sin"]),
            {
                "user_id": 0,
                "page_table": "page",
                "chunk_page_table": "chunk-page",
                "chunk_start_idx": 32,
                "get_last_token": -1,
                "chunk_start_idx_tensor": "chunk-start",
                "last_token_slice": ("slice-start", "slice-end"),
                "last_token_index": None,
            },
        )
    ]


@pytest.mark.host
def test_regular_batched_step_and_finalization_preserve_exact_model_contract(monkeypatch):
    runtime = _runtime()
    request = _plan(prompt_length=80, slots=(0, 1, 2))[0]
    prepared = SimpleNamespace(request=request, sampling_params=None, sampling_path="logits")
    chunk = request.chunks[0]
    device_inputs = PrefillDeviceInputs("tokens", "cos", "sin", "page", None, "pos", None)
    position_inputs = PrefillPositionInputs("slice-start", "slice-end", "row")
    calls = []
    runtime.config.model.embed_prefill = lambda tokens: calls.append(("embed", tokens)) or "embedded"

    def prefill_forward(
        x_embed,
        rot_mats,
        user_id=0,
        page_table=None,
        chunk_page_table=None,
        chunk_start_idx=None,
        get_last_token=-1,
        batch_size=1,
        chunk_start_idx_tensor=None,
        last_token_slice=None,
        last_token_index=None,
    ):
        calls.append(
            (
                "forward",
                (x_embed, rot_mats),
                {
                    "user_id": user_id,
                    "page_table": page_table,
                    "chunk_page_table": chunk_page_table,
                    "get_last_token": get_last_token,
                    "batch_size": batch_size,
                    "chunk_start_idx_tensor": chunk_start_idx_tensor,
                },
            )
        )
        return "hidden"

    def post_process_batched_prefill_output(
        hidden_states,
        last_token_idx_list,
        padded_batch,
        prefill_seq_len,
        last_token_slice=None,
        last_token_index=None,
    ):
        calls.append(
            (
                "postprocess",
                (hidden_states, last_token_idx_list, padded_batch, prefill_seq_len),
                {
                    "last_token_slice": last_token_slice,
                    "last_token_index": last_token_index,
                },
            )
        )
        return "logits"

    runtime.config.model.prefill_forward = prefill_forward
    runtime.config.model.post_process_batched_prefill_output = post_process_batched_prefill_output
    # ttnn.untilize is overloaded; this test intentionally records backend options.
    monkeypatch.setattr(
        postprocess_module.ttnn,
        "untilize",
        lambda value, **kwargs: calls.append(("untilize", value, kwargs)) or "output",
    )

    hidden = runtime.sequence_runner._execute_step(prepared, chunk, device_inputs, position_inputs)
    output = runtime.postprocessor.finish_prefill_sequence(
        prepared,
        hidden,
        None,
        position_inputs,
        sampled_output=None,
        owned=[],
    )

    assert output == "output"
    assert calls == [
        ("embed", "tokens"),
        (
            "forward",
            ("embedded", ["cos", "sin"]),
            {
                "user_id": [0, 1, 2],
                "page_table": "page",
                "chunk_page_table": None,
                "get_last_token": -1,
                "batch_size": 4,
                "chunk_start_idx_tensor": None,
            },
        ),
        (
            "postprocess",
            ("hidden", [79, 79, 79, 0], 4, 128),
            {
                "last_token_slice": None,
                "last_token_index": None,
            },
        ),
        ("untilize", "logits", {"use_multicore": True}),
    ]


@pytest.mark.host
def test_partial_batched_group_eager_executes_only_real_kv_users_at_padded_fold_size():
    runtime = _runtime()
    request = _plan(prompt_length=80, slots=(7, 3, 11))[0]
    seen = []

    def prefill_forward(*args, **kwargs):
        seen.append(kwargs)
        return "hidden"

    runtime.config.model.prefill_forward = prefill_forward
    device_inputs = PrefillDeviceInputs("tokens", "cos", "sin", "page", None, "positions", None)

    assert runtime._run_hidden_body(request, device_inputs) == "hidden"
    assert len(request.source_rows) == 3
    assert request.padded_batch_size == 4
    assert seen[0]["user_id"] == [0, 1, 2]
    assert seen[0]["batch_size"] == 4


@pytest.mark.host
def test_batched_postprocess_uses_per_row_last_token_indices_for_mixed_exact_lengths(monkeypatch):
    runtime = _runtime()
    tokens = torch.arange(2 * 128, dtype=torch.long).reshape(2, 128)
    page_table = torch.arange(2 * 256, dtype=torch.int32).reshape(2, 256)
    prepared = runtime.prepare(
        tokens=tokens,
        page_table=page_table,
        prompt_lens=torch.tensor([87, 115]),
        start_pos=torch.zeros(2, dtype=torch.long),
        empty_slots=(7, 3),
    )[0]
    seen = []

    def post_process_batched_prefill_output(
        hidden,
        last_token_indices,
        padded_batch_size,
        padded_sequence_length,
        last_token_slice=None,
        last_token_index=None,
    ):
        seen.append(
            (
                list(last_token_indices),
                padded_batch_size,
                padded_sequence_length,
                last_token_slice,
                last_token_index,
            )
        )
        return "logits"

    runtime.config.model.post_process_batched_prefill_output = post_process_batched_prefill_output
    monkeypatch.setattr(postprocess_module.ttnn, "untilize", lambda logits, **kwargs: "output")

    assert (
        runtime.postprocessor.finish_regular_prefill(
            prepared,
            "hidden",
            None,
            PrefillPositionInputs("shared-start", "shared-end", "shared-row"),
        )
        == "output"
    )
    assert seen == [([86, 114], 2, 128, None, None)]


@pytest.mark.host
def test_partial_batched_group_shares_padded_trace_identity_with_full_group():
    runtime = _runtime()
    tokens, page_table, prompt_lens, start_pos = _inputs(prompt_length=80, rows=3)

    prepared = runtime.prepare(
        tokens=tokens,
        page_table=page_table,
        prompt_lens=prompt_lens,
        start_pos=start_pos,
        empty_slots=(7, 3, 11),
    )

    assert [len(item.request.source_rows) for item in prepared] == [3]
    partial = prepared[0]
    assert partial.request.padded_batch_size == 4
    assert partial.trace_signature is not None

    tokens, page_table, prompt_lens, start_pos = _inputs(prompt_length=80, rows=4)
    full = runtime.prepare(
        tokens=tokens,
        page_table=page_table,
        prompt_lens=prompt_lens,
        start_pos=start_pos,
        empty_slots=(7, 3, 11, 5),
    )[0]
    assert full.trace_signature == partial.trace_signature
    assert full.program_signatures == partial.program_signatures


@pytest.mark.host
@pytest.mark.parametrize(
    ("sampling_path", "sampling_params", "expected_tail"),
    [
        ("logits", None, ["postprocess", "untilize", "slice"]),
        (
            "argmax",
            SamplingParams(temperature=0.0, top_k=1, top_p=1.0),
            ["postprocess", "pad", "sample"],
        ),
    ],
)
def test_regular_logits_and_argmax_preserve_operation_order(
    monkeypatch,
    sampling_path,
    sampling_params,
    expected_tail,
):
    runtime = _runtime()
    request = _plan(prompt_length=129)[0]
    prepared = SimpleNamespace(
        request=request,
        sampling_params=sampling_params,
        sampling_path=sampling_path,
    )
    events = []
    monkeypatch.setattr(
        runtime.inputs,
        "stage_step",
        lambda prepared, chunk, final_relative_last: events.append("stage")
        or ("device", PrefillPositionInputs("start", "end", "row")),
    )
    monkeypatch.setattr(
        runtime.postprocessor,
        "make_device_kpt",
        lambda sampling_params, batch_size, force_topk: events.append("kpt") or None,
    )
    monkeypatch.setattr(
        runtime.sequence_runner,
        "_execute_step",
        lambda prepared, chunk, device_inputs, position_inputs: events.append("execute") or "hidden",
    )

    def post_process_prefill_output(
        hidden_states,
        last_token_idx,
        last_token_slice=None,
        last_token_index=None,
    ):
        events.append("postprocess")
        return "logits"

    runtime.config.model.post_process_prefill_output = post_process_prefill_output
    monkeypatch.setattr(
        postprocess_module,
        "fit_prefill_sampling_logits",
        lambda logits, target_batch: events.append("pad") or "padded",
    )
    monkeypatch.setattr(
        runtime.postprocessor,
        "sample_device",
        lambda logits, kpt, sampling, sampled_output=None, **kwargs: events.append("sample") or "sampled",
    )
    # ttnn.untilize is overloaded; this test only checks operation order.
    monkeypatch.setattr(
        postprocess_module.ttnn,
        "untilize",
        lambda *args, **kwargs: events.append("untilize") or torch.zeros(1, 1, 32, 64),
    )
    monkeypatch.setattr(
        postprocess_module.ttnn,
        "slice",
        lambda *args, **kwargs: events.append("slice") or torch.zeros(1, 1, 1, 64),
    )
    monkeypatch.setattr(
        runtime.postprocessor,
        "make_sampling_output",
        lambda batch_size: pytest.fail("output preallocated"),
    )

    runtime.sequence_runner.run(prepared)

    assert events == ["stage", "kpt", "execute", *expected_tail]


@pytest.mark.host
def test_cached_one_chunk_stages_planned_chunk_metadata(monkeypatch):
    runtime = _runtime()
    request = _plan(prompt_length=160, cached_tokens=32)[0]
    chunk = request.chunks[0]
    seen = []

    def prepare_inputs_host(
        tokens,
        page_table,
        *,
        start_pos=0,
        chunk_page_table=None,
        chunk_start_idx=None,
        last_token_idx=None,
    ):
        seen.append(
            (
                tokens,
                page_table,
                {
                    "start_pos": start_pos,
                    "chunk_page_table": chunk_page_table,
                    "chunk_start_idx": chunk_start_idx,
                    "last_token_idx": last_token_idx,
                },
            )
        )
        return "host"

    monkeypatch.setattr(runtime.inputs, "prepare_host_inputs", prepare_inputs_host)
    monkeypatch.setattr(runtime.inputs, "stage_device_inputs", lambda host_inputs: "device")
    monkeypatch.setattr(
        runtime.inputs,
        "prepare_position_inputs_host",
        lambda relative_last, sequence_length: PrefillPositionInputs(relative_last, sequence_length, "row"),
    )
    monkeypatch.setattr(
        prefill_inputs_module,
        "allocate_device_tensors",
        lambda host_tensors, device_tensors=None, mesh_device=None: host_tensors,
    )

    assert runtime.inputs.stage_step(request, chunk, 127) == (
        "device",
        PrefillPositionInputs(127, 128, "row"),
    )
    assert torch.equal(seen[0][0], request.tokens[:, chunk.token_slice])
    assert seen[0][1] is request.page_table
    assert seen[0][2] == {
        "start_pos": 32,
        "chunk_page_table": chunk.chunk_page_table,
        "chunk_start_idx": 32,
        "last_token_idx": 159,
    }


@pytest.mark.host
def test_chunk_sequence_allocates_kpt_before_steps_and_reuses_final_position(monkeypatch):
    runtime = _runtime()
    request = _plan(prompt_length=4097)[0]
    prepared = SimpleNamespace(request=request, sampling_params=None, sampling_path="logits")
    events = []
    relative_positions = []
    step_outputs = iter(object() for _ in request.chunks)

    monkeypatch.setattr(
        runtime.postprocessor,
        "make_device_kpt",
        lambda sampling_params, batch_size, force_topk: events.append("kpt") or None,
    )

    def stage(_prepared, chunk, relative_last):
        events.append(("stage", chunk.chunk_start_idx))
        relative_positions.append(relative_last)
        return object(), object()

    monkeypatch.setattr(runtime.inputs, "stage_step", stage)
    monkeypatch.setattr(
        runtime.sequence_runner,
        "_execute_step",
        lambda prepared, chunk, device_inputs, position_inputs: events.append(("execute", chunk.chunk_start_idx))
        or next(step_outputs),
    )
    monkeypatch.setattr(runtime, "_release_or_retain_transient", lambda value: events.append("release") or [])
    monkeypatch.setattr(
        runtime.postprocessor,
        "finish_prefill_sequence",
        lambda prepared,
        final_step_output,
        kpt,
        position_inputs,
        *,
        sampled_output,
        owned,
        count_tokens=True: events.append("finish") or final_step_output,
    )

    runtime.sequence_runner.run(prepared)

    assert relative_positions == [0] * len(request.chunks)
    assert events[0] == "kpt"
    assert events[1:] == [
        ("stage", 0),
        ("execute", 0),
        "release",
        ("stage", 2048),
        ("execute", 2048),
        "release",
        ("stage", 4096),
        ("execute", 4096),
        "finish",
    ]


@pytest.mark.host
@pytest.mark.parametrize(
    ("prompt_length", "cached_tokens", "sampling_path", "expect_preallocated"),
    [
        (80, 0, "topk", True),
        (80, 0, "argmax", False),
        (160, 32, "topk", False),
    ],
)
def test_sequence_preserves_sampling_output_preallocation_matrix(
    monkeypatch,
    prompt_length,
    cached_tokens,
    sampling_path,
    expect_preallocated,
):
    runtime = _runtime()
    request = _plan(prompt_length=prompt_length, cached_tokens=cached_tokens)[0]
    prepared = SimpleNamespace(
        request=request,
        sampling_params=SamplingParams(temperature=0.0, top_k=1, top_p=1.0),
        sampling_path=sampling_path,
    )
    allocated = []
    monkeypatch.setattr(runtime.postprocessor, "make_device_kpt", lambda sampling_params, batch_size, force_topk: None)
    monkeypatch.setattr(
        runtime.inputs,
        "stage_step",
        lambda prepared, chunk, final_relative_last: (object(), object()),
    )
    monkeypatch.setattr(
        runtime.sequence_runner,
        "_execute_step",
        lambda prepared, chunk, device_inputs, position_inputs: object(),
    )
    monkeypatch.setattr(
        runtime.postprocessor,
        "make_sampling_output",
        lambda rows: allocated.append(rows) or object(),
    )
    monkeypatch.setattr(
        runtime.postprocessor,
        "finish_prefill_sequence",
        lambda prepared,
        final_step_output,
        kpt,
        position_inputs,
        *,
        sampled_output,
        owned,
        count_tokens=True: final_step_output,
    )

    runtime.sequence_runner.run(prepared)

    assert bool(allocated) is expect_preallocated


@pytest.mark.host
def test_prefill_sequence_consumes_planned_chunks_and_releases_intermediate(monkeypatch):
    runtime = _runtime()
    request = _plan(prompt_length=4097)[0]
    prepared = SimpleNamespace(request=request, sampling_params=None, sampling_path="logits")
    device_inputs = [object() for _ in request.chunks]
    position_inputs = [object() for _ in request.chunks]
    step_outputs = [object() for _ in request.chunks]
    final_output = object()
    released = []
    staged = iter(zip(device_inputs, position_inputs))
    executed = iter(step_outputs)
    monkeypatch.setattr(runtime.postprocessor, "make_device_kpt", lambda sampling_params, batch_size, force_topk: None)
    monkeypatch.setattr(
        runtime.inputs,
        "stage_step",
        lambda prepared, chunk, final_relative_last: next(staged),
    )
    monkeypatch.setattr(
        runtime.sequence_runner,
        "_execute_step",
        lambda prepared, chunk, device_inputs, position_inputs: next(executed),
    )
    # ttnn.untilize is overloaded; this test only verifies its input and output.
    monkeypatch.setattr(
        postprocess_module.ttnn,
        "untilize",
        lambda value, **kwargs: final_output if value is step_outputs[-1] else pytest.fail("wrong final output"),
    )
    monkeypatch.setattr(runtime, "_release_or_retain_transient", lambda value: released.append(value) or [])

    result = runtime.sequence_runner.run(prepared)

    assert released == step_outputs[:-1]
    assert result.value is final_output
    assert result.owned == (
        device_inputs[0],
        position_inputs[0],
        device_inputs[1],
        position_inputs[1],
        device_inputs[2],
        position_inputs[2],
        step_outputs[-1],
        final_output,
    )


@pytest.mark.host
def test_sequence_retains_raw_padded_and_sampled_outputs(monkeypatch):
    runtime = _runtime()
    regular_request = _plan(prompt_length=80)[0]
    regular = SimpleNamespace(
        request=regular_request,
        sampling_params=SamplingParams(temperature=1.0, top_k=32, top_p=0.08),
        sampling_path="topk",
    )
    raw_regular, padded_regular, sampled_regular = object(), object(), object()
    regular_owned = []

    def post_process_prefill_output(
        hidden_states,
        last_token_idx,
        last_token_slice=None,
        last_token_index=None,
    ):
        return raw_regular

    runtime.config.model.post_process_prefill_output = post_process_prefill_output
    monkeypatch.setattr(
        postprocess_module,
        "fit_prefill_sampling_logits",
        lambda logits, target_batch: padded_regular,
    )
    monkeypatch.setattr(
        runtime.postprocessor,
        "sample_device",
        lambda logits, kpt, sampling, sampled_output=None, **kwargs: sampled_regular,
    )

    assert (
        runtime.postprocessor.finish_regular_prefill(
            regular,
            "hidden",
            "kpt",
            PrefillPositionInputs("start", "end", "row"),
            owned=regular_owned,
        )
        is sampled_regular
    )
    assert regular_owned == [raw_regular, padded_regular, sampled_regular]

    chunked_request = _plan(prompt_length=160, cached_tokens=32)[0]
    chunked = SimpleNamespace(
        request=chunked_request,
        sampling_params=regular.sampling_params,
        sampling_path="topk",
    )
    raw_chunked, padded_chunked, sampled_chunked = object(), object(), object()
    chunked_owned = [raw_chunked]
    monkeypatch.setattr(
        postprocess_module,
        "fit_prefill_sampling_logits",
        lambda logits, target_batch: padded_chunked,
    )
    monkeypatch.setattr(
        runtime.postprocessor,
        "sample_device",
        lambda logits, kpt, sampling, sampled_output=None, **kwargs: sampled_chunked,
    )

    assert (
        runtime.postprocessor.finish_prefill_sequence(
            chunked,
            raw_chunked,
            "kpt",
            PrefillPositionInputs("start", "end", "row"),
            sampled_output=None,
            owned=chunked_owned,
        )
        is sampled_chunked
    )
    assert chunked_owned == [raw_chunked, padded_chunked, sampled_chunked]

    alias_owned = []
    runtime.config.model.post_process_prefill_output = post_process_prefill_output
    monkeypatch.setattr(
        postprocess_module,
        "fit_prefill_sampling_logits",
        lambda logits, target_batch: raw_regular,
    )
    monkeypatch.setattr(
        runtime.postprocessor,
        "sample_device",
        lambda logits, kpt, sampling, sampled_output=None, **kwargs: raw_regular,
    )
    assert (
        runtime.postprocessor.finish_regular_prefill(
            regular,
            "hidden",
            "kpt",
            PrefillPositionInputs("start", "end", "row"),
            owned=alias_owned,
        )
        is raw_regular
    )
    assert alias_owned == [raw_regular]


@pytest.mark.host
def test_sampling_output_failure_releases_all_sequence_resources(monkeypatch, expect_error):
    runtime = _runtime()
    request = _plan(prompt_length=80)[0]
    prepared = SimpleNamespace(
        request=request,
        sampling_params=SamplingParams(temperature=1.0, top_k=32, top_p=0.08),
        sampling_path="topk",
    )
    device_inputs, position_inputs, kpt, hidden = object(), object(), object(), object()
    released = []
    monkeypatch.setattr(
        runtime.inputs,
        "stage_step",
        lambda prepared, chunk, final_relative_last: (device_inputs, position_inputs),
    )
    monkeypatch.setattr(
        runtime.postprocessor,
        "make_device_kpt",
        lambda sampling_params, batch_size, force_topk: kpt,
    )
    monkeypatch.setattr(
        runtime.sequence_runner,
        "_execute_step",
        lambda prepared, chunk, device_inputs, position_inputs: hidden,
    )
    monkeypatch.setattr(
        runtime.postprocessor,
        "make_sampling_output",
        lambda batch_size: (_ for _ in ()).throw(RuntimeError("allocation failed")),
    )
    monkeypatch.setattr(runtime, "_release_or_retain_transient", lambda values: released.append(values) or [])

    with expect_error(RuntimeError, "allocation failed"):
        runtime.sequence_runner.run(prepared)

    assert released == [(device_inputs, position_inputs, kpt, hidden)]


@pytest.mark.host
def test_step_execution_failure_releases_staged_sequence_resources(monkeypatch, expect_error):
    runtime = _runtime()
    request = _plan(prompt_length=80)[0]
    prepared = SimpleNamespace(request=request, sampling_params=None, sampling_path="logits")
    device_inputs, position_inputs = object(), object()
    released = []
    monkeypatch.setattr(
        runtime.inputs,
        "stage_step",
        lambda prepared, chunk, final_relative_last: (device_inputs, position_inputs),
    )
    monkeypatch.setattr(runtime.postprocessor, "make_device_kpt", lambda sampling_params, batch_size, force_topk: None)

    def fail_step_execution(prepared, chunk, device_inputs, position_inputs):
        raise RuntimeError("execution failed")

    monkeypatch.setattr(runtime.sequence_runner, "_execute_step", fail_step_execution)
    monkeypatch.setattr(runtime, "_release_or_retain_transient", lambda values: released.append(values) or [])

    with expect_error(RuntimeError, "execution failed"):
        runtime.sequence_runner.run(prepared)

    assert released == [(device_inputs, position_inputs)]


@pytest.mark.host
def test_staging_failure_after_prior_chunk_releases_prior_sequence_resources(monkeypatch, expect_error):
    runtime = _runtime()
    request = _plan(prompt_length=4097)[0]
    prepared = SimpleNamespace(request=request, sampling_params=None, sampling_path="logits")
    device_inputs, position_inputs, intermediate = object(), object(), object()
    stage_calls = 0
    released = []
    monkeypatch.setattr(runtime.postprocessor, "make_device_kpt", lambda sampling_params, batch_size, force_topk: None)

    def stage(prepared, chunk, final_relative_last):
        nonlocal stage_calls
        stage_calls += 1
        if stage_calls == 2:
            raise RuntimeError("second staging failed")
        return device_inputs, position_inputs

    monkeypatch.setattr(runtime.inputs, "stage_step", stage)
    monkeypatch.setattr(
        runtime.sequence_runner,
        "_execute_step",
        lambda prepared, chunk, device_inputs, position_inputs: intermediate,
    )
    monkeypatch.setattr(runtime, "_release_or_retain_transient", lambda values: released.append(values) or [])

    with expect_error(RuntimeError, "second staging failed"):
        runtime.sequence_runner.run(prepared)

    assert released == [intermediate, (device_inputs, position_inputs)]


@pytest.mark.host
@pytest.mark.parametrize("failure_point", ["postprocess", "pad", "sample", "untilize"])
def test_finalization_failure_releases_every_resource_acquired_before_failure(monkeypatch, failure_point, expect_error):
    runtime = _runtime()
    request = _plan(prompt_length=129)[0]
    sampled = failure_point in ("pad", "sample")
    prepared = SimpleNamespace(
        request=request,
        sampling_params=(SamplingParams(temperature=0.0, top_k=1, top_p=1.0) if sampled else None),
        sampling_path="argmax" if sampled else "logits",
    )
    device_inputs, hidden, raw, padded = (object() for _ in range(4))
    position_inputs = PrefillPositionInputs("start", "end", "row")
    released = []
    monkeypatch.setattr(
        runtime.inputs,
        "stage_step",
        lambda prepared, chunk, final_relative_last: (device_inputs, position_inputs),
    )
    monkeypatch.setattr(runtime.postprocessor, "make_device_kpt", lambda sampling_params, batch_size, force_topk: None)
    monkeypatch.setattr(
        runtime.sequence_runner,
        "_execute_step",
        lambda prepared, chunk, device_inputs, position_inputs: hidden,
    )

    def postprocess(
        hidden_states,
        last_token_idx,
        last_token_slice=None,
        last_token_index=None,
    ):
        if failure_point == "postprocess":
            raise RuntimeError("postprocess failed")
        return raw

    def pad(logits, target_batch):
        if failure_point == "pad":
            raise RuntimeError("pad failed")
        return padded

    def sample(logits, kpt, sampling, sampled_output=None, **kwargs):
        if failure_point == "sample":
            raise RuntimeError("sample failed")
        return object()

    # ttnn.untilize is overloaded; the failure hook must accept its backend options.
    def untilize(*args, **kwargs):
        if failure_point == "untilize":
            raise RuntimeError("untilize failed")
        return object()

    runtime.config.model.post_process_prefill_output = postprocess
    monkeypatch.setattr(postprocess_module, "fit_prefill_sampling_logits", pad)
    monkeypatch.setattr(runtime.postprocessor, "sample_device", sample)
    monkeypatch.setattr(postprocess_module.ttnn, "untilize", untilize)
    monkeypatch.setattr(runtime, "_release_or_retain_transient", lambda values: released.append(values) or [])

    with expect_error(RuntimeError, f"{failure_point} failed"):
        runtime.sequence_runner.run(prepared)

    expected = [device_inputs, position_inputs, hidden]
    if failure_point != "postprocess":
        expected.append(raw)
    if failure_point == "sample":
        expected.append(padded)
    assert released == [tuple(expected)]


@pytest.mark.host
def test_unified_path_preserves_primary_error_and_retries_cleanup_orphan(monkeypatch, expect_error):
    runtime = _runtime()
    request = _plan(prompt_length=80)[0]
    prepared = SimpleNamespace(request=request, sampling_params=None, sampling_path="logits")
    primary = RuntimeError("execution failed")
    cleanup_failure = RuntimeError("device busy")
    calls = []
    monkeypatch.setattr(
        runtime.inputs,
        "stage_step",
        lambda prepared, chunk, final_relative_last: ("device", "position"),
    )
    monkeypatch.setattr(runtime.postprocessor, "make_device_kpt", lambda sampling_params, batch_size, force_topk: None)

    def fail_step_execution(prepared, chunk, device_inputs, position_inputs):
        raise primary

    monkeypatch.setattr(runtime.sequence_runner, "_execute_step", fail_step_execution)

    def release(values, completed):
        calls.append(values)
        return [cleanup_failure] if len(calls) == 1 else []

    monkeypatch.setattr(prefill_module, "best_effort_deallocate_owned_tensors", release)
    monkeypatch.setattr(tensor_resources_module, "best_effort_deallocate_owned_tensors", release)

    with expect_error(RuntimeError, "execution failed") as caught:
        runtime.sequence_runner.run(prepared)

    assert caught.value is primary
    assert primary.cleanup_failures == (cleanup_failure,)
    assert runtime.transient_orphan_count == 1
    runtime.cleanup()
    assert calls == [("device", "position"), ("device", "position")]
    assert runtime.transient_orphan_count == 0


@pytest.mark.host
def test_intermediate_release_failure_is_not_reowned_by_sequence(monkeypatch, expect_error):
    runtime = _runtime()
    request = _plan(prompt_length=4097)[0]
    prepared = SimpleNamespace(request=request, sampling_params=None, sampling_path="logits")
    device_inputs, position_inputs, intermediate = object(), object(), object()
    released = []
    monkeypatch.setattr(runtime.postprocessor, "make_device_kpt", lambda sampling_params, batch_size, force_topk: None)
    monkeypatch.setattr(
        runtime.inputs,
        "stage_step",
        lambda prepared, chunk, final_relative_last: (device_inputs, position_inputs),
    )
    monkeypatch.setattr(
        runtime.sequence_runner,
        "_execute_step",
        lambda prepared, chunk, device_inputs, position_inputs: intermediate,
    )

    def release(values):
        released.append(values)
        return [RuntimeError("release failed")] if values is intermediate else []

    monkeypatch.setattr(runtime, "_release_or_retain_transient", release)

    with expect_error(RuntimeError, "release failed"):
        runtime.sequence_runner.run(prepared)

    assert released == [intermediate, (device_inputs, position_inputs)]


@pytest.mark.host
def test_trace_capture_uses_hidden_body_without_eager_sequence(monkeypatch):
    runtime = _runtime()
    tokens, page_table, prompt_lens, start_pos = _inputs(prompt_length=80)
    prepared = runtime.prepare(
        tokens=tokens,
        page_table=page_table,
        prompt_lens=prompt_lens,
        empty_slots=[0],
        start_pos=start_pos,
    )[0]
    persistent = PrefillHiddenPersistentInputs(device_inputs="device-inputs")
    seen = []
    monkeypatch.setattr(
        runtime,
        "_run_hidden_body",
        lambda request, device_inputs, **kwargs: seen.append((request, device_inputs, kwargs)) or "hidden",
    )
    monkeypatch.setattr(runtime.sequence_runner, "run", lambda prepared: pytest.fail("eager sequence used"))

    assert runtime.capture_plan(prepared).capture(persistent) == "hidden"
    assert seen == [(prepared.request, "device-inputs", {"fill_rows": prepared.request.padded_batch_size})]


@pytest.mark.host
@pytest.mark.parametrize("prompt_length", (80, 700), ids=("q128", "q1024"))
def test_trace_capture_prime_uses_padded_body_and_releases_output(monkeypatch, prompt_length):
    padded_length = 128 if prompt_length <= 128 else 1024
    runtime = _runtime(trace_capture_prime_sequence_lengths=(padded_length,))
    tokens, page_table, prompt_lens, start_pos = _inputs(prompt_length=prompt_length, rows=3)
    prepared = runtime.prepare(
        tokens=tokens,
        page_table=page_table,
        prompt_lens=prompt_lens,
        empty_slots=[0, 1, 2],
        start_pos=start_pos,
    )[0]
    persistent = PrefillHiddenPersistentInputs(device_inputs="device-inputs")
    seen = []
    released = []
    monkeypatch.setattr(
        runtime,
        "_run_hidden_body",
        lambda request, device_inputs, **kwargs: seen.append((request, device_inputs, kwargs)) or "hidden",
    )
    monkeypatch.setattr(runtime, "_release_or_retain_transient", lambda value: released.append(value) or [])

    plan = runtime.capture_plan(prepared)
    assert plan.prime is not None
    assert plan.release_prime_output is not None
    output = plan.prime(persistent)
    assert output == "hidden"
    assert plan.release_prime_output(output) == []

    assert seen == [(prepared.request, "device-inputs", {"fill_rows": prepared.request.padded_batch_size})]
    assert prepared.request.padded_batch_size == 4
    assert released == ["hidden"]


@pytest.mark.host
def test_fixed_prefill_primes_the_capture_of_a_lone_row_wave(monkeypatch):
    monkeypatch.delenv("DISABLE_BATCHED_PREFILL", raising=False)
    runtime = _runtime(fixed_prefill_batch_sizes=((128, 4),))
    tokens, page_table, prompt_lens, start_pos = _inputs(prompt_length=80, rows=1)
    prepared = runtime.prepare(
        tokens=tokens,
        page_table=page_table,
        prompt_lens=prompt_lens,
        empty_slots=[0],
        start_pos=start_pos,
    )[0]
    seen = []
    monkeypatch.setattr(
        runtime,
        "_run_hidden_body",
        lambda request, device_inputs, **kwargs: seen.append(kwargs) or "hidden",
    )
    monkeypatch.setattr(runtime, "_release_or_retain_transient", lambda value: [])

    plan = runtime.capture_plan(prepared)

    assert prepared.request.source_rows == (0,)
    assert plan.prime is not None
    plan.prime(PrefillHiddenPersistentInputs(device_inputs="device-inputs"))
    assert seen == [{"fill_rows": 4}]


@pytest.mark.host
def test_single_request_capture_also_primes_exact_body():
    runtime = _runtime(trace_capture_prime_sequence_lengths=(128, 1024))
    tokens, page_table, prompt_lens, start_pos = _inputs(prompt_length=80, rows=1)
    prepared = runtime.prepare(
        tokens=tokens,
        page_table=page_table,
        prompt_lens=prompt_lens,
        empty_slots=[0],
        start_pos=start_pos,
    )[0]

    assert prepared.request.kind == "single"
    assert runtime.capture_plan(prepared).prime is not None


@pytest.mark.host
@pytest.mark.parametrize(
    ("prompt_length", "active_rows", "padded_rows"),
    ((80, 30, 32), (700, 3, 4)),
    ids=("q128-active30-padded32", "q1024-active3-padded4"),
)
def test_partial_wave_primes_every_padded_child_program_before_capture(
    monkeypatch,
    prompt_length,
    active_rows,
    padded_rows,
):
    padded_length = 128 if prompt_length <= 128 else 1024
    runtime = _runtime(max_prefill_batch_size=32)
    tokens, page_table, prompt_lens, start_pos = _inputs(prompt_length=prompt_length, rows=active_rows)
    prepared = runtime.prepare(
        tokens=tokens,
        page_table=page_table,
        prompt_lens=prompt_lens,
        empty_slots=list(range(active_rows)),
        start_pos=start_pos,
    )[0]
    assert prepared.request.kind == "batched"
    assert len(prepared.request.source_rows) == active_rows
    assert prepared.request.padded_batch_size == padded_rows
    operation_plan = runtime.capture_plan(prepared)
    persistent = PrefillHiddenPersistentInputs(device_inputs="persistent-inputs")
    child_programs = set()
    events = []
    capture_active = False

    def run_hidden_body(request, device_inputs, *, fill_rows=None):
        rows = len(request.source_rows) if fill_rows is None else fill_rows
        required = {(request.padded_sequence_length, slot) for slot in range(rows)}
        if capture_active and not required.issubset(child_programs):
            raise RuntimeError("new child program during capture")
        if not capture_active:
            child_programs.update(required)
        events.append(("body", rows, capture_active))
        return "hidden-output"

    monkeypatch.setattr(runtime, "_run_hidden_body", run_hidden_body)
    runtime._run_hidden_body(prepared.request, "eager-inputs")

    monkeypatch.setattr(ttnn, "synchronize_device", lambda mesh: events.append(("sync", mesh)))

    def begin(mesh, cq_id):
        nonlocal capture_active
        capture_active = True
        events.append(("begin",))
        return 7

    def end(mesh, trace_id, cq_id):
        nonlocal capture_active
        capture_active = False
        events.append(("end",))

    monkeypatch.setattr(ttnn, "begin_trace_capture", begin)
    monkeypatch.setattr(ttnn, "end_trace_capture", end)
    monkeypatch.setattr(ttnn, "release_trace", lambda mesh, trace_id: None)
    monkeypatch.setattr(trace_compiler_module, "_trim_host_allocator", lambda: None)
    compiler = ProgramCompiler("mesh", lambda: object())
    program = compiler.compile(
        PrefillProgramSignature("regular-batched", padded_rows, padded_length, 32, None, "logits"),
        lambda context: torch.zeros(1),
    )
    trace = TraceCompiler(compiler)
    trace.register_capture_plan(
        TraceCapturePlan(
            program.key,
            operation_plan.signature,
            "prefill",
            lambda: persistent,
            lambda value: operation_plan.capture(value.values),
            prime=lambda value: operation_plan.prime(value.values),
            release_prime_output=operation_plan.release_prime_output,
        )
    )

    trace.capture_all()

    assert [event for event in events if event[0] == "body"] == [
        ("body", active_rows, False),
        ("body", padded_rows, False),
        ("body", padded_rows, True),
    ]


@pytest.mark.host
def test_assemble_restores_source_rows_and_releases_each_owned_result(monkeypatch):
    runtime = _runtime()
    requests = _plan(prompt_length=80, slots=(7, 3), disable_batched_prefill=True)
    prepared = [SimpleNamespace(request=request, sampling_params=None) for request in requests]
    first = torch.zeros(1, 1, 32, runtime.config.model.vocab_size)
    second = torch.zeros_like(first)
    first[0, 0, 0, :] = 1
    second[0, 0, 0, :] = 2
    released = []
    monkeypatch.setattr(runtime, "_release_or_retain_transient", lambda value: released.append(value) or [])

    output = runtime.assemble(
        [(prepared[0], InvocationResult(first, "owned-0")), (prepared[1], InvocationResult(second, "owned-1"))],
        batch_size=2,
    )

    assert output.shape == (2, 1, runtime.config.model.vocab_size)
    assert torch.equal(output[0, 0], torch.ones(runtime.config.model.vocab_size))
    assert torch.equal(output[1, 0], torch.full((runtime.config.model.vocab_size,), 2.0))
    assert released == ["owned-0", "owned-1"]


@pytest.mark.host
def test_single_logits_prefill_uses_runtime_row_pick_and_skips_host_row_slice(monkeypatch):
    runtime = _runtime()
    request = _plan(prompt_length=80)[0]
    prepared = SimpleNamespace(request=request, sampling_params=None, sampling_path="logits")
    seen = []

    def post_process_prefill_output(
        hidden_states,
        last_token_idx,
        last_token_slice=None,
        last_token_index=None,
    ):
        seen.append((hidden_states, last_token_idx, last_token_slice, last_token_index))
        assert last_token_index is not None
        return torch.ones(1, 1, 1, runtime.config.model.vocab_size)

    runtime.config.model.post_process_prefill_output = post_process_prefill_output
    monkeypatch.setattr(postprocess_module.ttnn, "untilize", lambda logits, **kwargs: logits)
    sliced = []

    def slice_output(value, start, end):
        sliced.append((start, end))
        return value[:, :, start[2] : end[2], :]

    monkeypatch.setattr(postprocess_module.ttnn, "slice", slice_output)
    positions = PrefillPositionInputs("slice-start", "slice-end", "row-index")
    logits = runtime.postprocessor.finish_regular_prefill(prepared, "hidden", None, positions)

    assert seen == [("hidden", 79, ("slice-start", "slice-end"), "row-index")]
    assert sliced == []
    output = runtime.assemble([(prepared, InvocationResult(logits, "owned"))], batch_size=1)
    assert torch.equal(output, logits[:, 0])


@pytest.mark.host
def test_assemble_maps_batched_extract_rows_independently_of_physical_slots(monkeypatch):
    runtime = _runtime()
    request = _plan(prompt_length=80, slots=(7, 3))[0]
    prepared = SimpleNamespace(request=request, sampling_params=None)
    host = torch.zeros(1, 1, 32, runtime.config.model.vocab_size)
    host[0, 0, 0, :] = 1
    host[0, 0, 1, :] = 2
    released = []
    concatenated = []
    original_concat = result_collector_module.concat_host_output
    monkeypatch.setattr(
        result_collector_module,
        "concat_host_output",
        lambda value, shape: concatenated.append((value, shape)) or original_concat(value, shape),
    )
    monkeypatch.setattr(runtime, "_release_or_retain_transient", lambda value: released.append(value) or [])

    output = runtime.assemble(
        [(prepared, InvocationResult(host, "owned"))],
        batch_size=2,
    )

    assert torch.equal(output[0, 0], torch.ones(runtime.config.model.vocab_size))
    assert torch.equal(output[1, 0], torch.full((runtime.config.model.vocab_size,), 2.0))
    assert concatenated == [(host, runtime.config.cluster_shape)]
    assert released == ["owned"]


@pytest.mark.host
def test_transient_cleanup_retries_failed_release(monkeypatch):
    runtime = _runtime()
    calls = []

    def release(value, completed):
        calls.append(value)
        return [RuntimeError("busy")] if len(calls) == 1 else []

    monkeypatch.setattr(prefill_module, "best_effort_deallocate_owned_tensors", release)
    monkeypatch.setattr(tensor_resources_module, "best_effort_deallocate_owned_tensors", release)
    failures = runtime._release_or_retain_transient("tensor")
    assert failures and runtime.transient_orphan_count == 1

    runtime.cleanup()
    assert calls == ["tensor", "tensor"]
    assert runtime.transient_orphan_count == 0


@pytest.mark.host
def test_zero_uncached_tokens_preserve_current_empty_plan_and_output_contract():
    runtime = _runtime()
    tokens, page_table, prompt_lens, start_pos = _inputs(prompt_length=32, cached_tokens=32)
    assert (
        runtime.prepare(
            tokens=tokens,
            page_table=page_table,
            prompt_lens=prompt_lens,
            empty_slots=[0],
            start_pos=start_pos,
        )
        == ()
    )

    logits = runtime.assemble([], batch_size=1)
    assert logits.shape == (1, 1, runtime.config.model.vocab_size)
    sampled, log_probs = runtime.assemble(
        [],
        batch_size=1,
        sampling_params=SamplingParams(temperature=0.0, top_k=1, top_p=1.0),
    )
    assert sampled.dtype == torch.int64
    assert sampled.tolist() == [0]
    assert log_probs is None


@pytest.mark.host
def test_prefill_runtime_config_resolves_frozen_static_capabilities(expect_error):
    runtime = _runtime(allow_force_argmax=True, sampling_batch_size=16)
    config = runtime.config

    assert config.cluster_shape == (1, 1)
    assert config.allow_force_argmax
    assert config.sampling_batch_size == 16
    assert not config.static_q128_topk_supported
    assert config.supports_batched_prefill
    assert not config.disable_batched_prefill
    assert config.max_prefill_batch_size == 8
    assert config.batched_prefill_batched_extract
    with expect_error(FrozenInstanceError, "cannot assign to field"):
        config.max_batch_size = 8


@pytest.mark.host
def test_prefill_runtime_config_rejects_mesh_and_sampler_mismatches(expect_error):
    mesh_device = SimpleNamespace(shape=(1, 1))
    other_mesh = SimpleNamespace(shape=(1, 1))
    model = FakeModel(mesh_device)
    reader = FakeReader(mesh_device)
    layout = PageTableLayout(32, 256, 264, 256)
    arguments = dict(
        model=model,
        output_reader=reader,
        page_table_layout=layout,
        max_batch_size=32,
        max_prefill_chunk_size=2048,
        device_sampling_enabled=True,
        can_enable_trace=lambda length, cached: True,
    )

    with expect_error(ValueError, "model and prefill runtime"):
        PrefillRuntimeConfig.resolve(**(arguments | {"output_reader": FakeReader(other_mesh)}))
    model.sampling = None
    with expect_error(TypeError, "model.sampling.config"):
        PrefillRuntimeConfig.resolve(**arguments)


@pytest.mark.host
def test_prefill_runtime_config_rejects_non_power_of_two_batched_prefill_cap(expect_error):
    mesh_device = SimpleNamespace(shape=(1, 1))

    with expect_error(ValueError, "max_prefill_batch_size must be one of"):
        PrefillRuntimeConfig.resolve(
            model=FakeModel(mesh_device),
            output_reader=FakeReader(mesh_device),
            page_table_layout=PageTableLayout(32, 256, 264, 256),
            max_batch_size=32,
            max_prefill_chunk_size=2048,
            supports_batched_prefill=True,
            max_prefill_batch_size=3,
            device_sampling_enabled=True,
            can_enable_trace=lambda length, cached: True,
        )


@pytest.mark.host
def test_page_table_layout_replacement_is_immutable_and_bounded(expect_error):
    runtime = _runtime()
    original = runtime.config
    smaller = PageTableLayout(32, 128, 136, 128)

    runtime.configure_page_table_layout(smaller)

    assert runtime.config is not original
    assert runtime.config.page_table_layout is smaller
    assert original.page_table_layout.raw_capacity_width == 256
    with expect_error(ValueError, "block_size"):
        runtime.configure_page_table_layout(PageTableLayout(16, 128, 136, 128))
    with expect_error(ValueError, "capacity ceiling"):
        runtime.configure_page_table_layout(PageTableLayout(32, 512, 520, 512))
    with expect_error(ValueError, "canonical geometry"):
        runtime.configure_page_table_layout(PageTableLayout(32, 128, 520, 128))


@pytest.mark.host
def test_disabled_device_sampling_rejects_sampling_at_runtime_boundary(expect_error):
    runtime = _runtime(device_sampling_enabled=False)
    tokens, page_table, prompt_lens, start_pos = _inputs(prompt_length=80)

    with expect_error(ValueError, "device sampling is disabled"):
        runtime.prepare(
            tokens=tokens,
            page_table=page_table,
            prompt_lens=prompt_lens,
            empty_slots=[0],
            start_pos=start_pos,
            sampling_params=SamplingParams(temperature=0.0, top_k=1, top_p=1.0),
        )


@pytest.mark.host
def test_prefill_runtime_request_signatures_are_exact():
    empty = inspect.Parameter.empty
    positional = inspect.Parameter.POSITIONAL_OR_KEYWORD
    keyword_only = inspect.Parameter.KEYWORD_ONLY
    expected = {
        PrefillRuntime.can_trace: (
            (
                ("self", positional, empty, empty),
                ("tokens", keyword_only, empty, "torch.Tensor"),
                ("prompt_lens", keyword_only, None, "torch.Tensor | None"),
                ("start_pos", keyword_only, None, "torch.Tensor | None"),
            ),
            "bool",
        ),
        PrefillRuntime.prepare: (
            (
                ("self", positional, empty, empty),
                ("tokens", keyword_only, empty, "torch.Tensor"),
                ("page_table", keyword_only, empty, "torch.Tensor"),
                ("prompt_lens", keyword_only, None, "torch.Tensor | None"),
                ("start_pos", keyword_only, None, "torch.Tensor | None"),
                ("empty_slots", keyword_only, None, "Sequence[int] | None"),
                ("sampling_params", keyword_only, None, "SamplingParams | None"),
                ("prompt_tokens", keyword_only, None, "Any"),
                ("output_tokens", keyword_only, None, "Any"),
                ("slot_remap", keyword_only, None, "Any"),
            ),
            "tuple[PreparedPrefill, ...]",
        ),
    }

    for method, (expected_parameters, expected_return) in expected.items():
        signature = inspect.signature(method)
        parameters = tuple(
            (parameter.name, parameter.kind, parameter.default, parameter.annotation)
            for parameter in signature.parameters.values()
        )
        assert parameters == expected_parameters
        assert signature.return_annotation == expected_return


@pytest.mark.host
def test_prefill_runtime_is_plain_orchestration_with_one_config_surface():
    source = inspect.getsource(prefill_module)
    assert hasattr(prefill_module, "PrefillRuntimeConfig")
    assert not hasattr(PrefillRuntime, "from_config")
    assert "LightweightModule" not in source
    assert PrefillRuntime.__bases__ == (object,)
    assert tuple(inspect.signature(PrefillRuntime).parameters) == ("config",)


@pytest.mark.host
def test_prefill_package_has_no_compatibility_barrel():
    prefill_package = importlib.import_module("tt_transformers.llm_runtime.prefill")
    assert not hasattr(prefill_package, "PrefillRuntime")
    assert not hasattr(prefill_package, "PrefillRequest")
    assert not hasattr(prefill_package, "__all__")


@pytest.mark.host
@pytest.mark.parametrize(
    ("chunk_cap", "max_seq_len"), [(2048, 4096), (4096, 4096), (6144, 16384), (2048, 1500), (4096, 3000)]
)
def test_prefill_bucket_ladder_covers_every_invocation_a_served_prompt_reaches(chunk_cap, max_seq_len):
    ladder = prefill_bucket_ladder(chunk_cap, max_seq_len)
    assert ladder == tuple(sorted(set(ladder)))
    for length in (*range(1, max_seq_len + 1, 37), max_seq_len):
        padded = _padded_prefill_length(length)
        invocation = _max_prefill_chunk_size(padded, chunk_cap) if padded > chunk_cap else padded
        assert invocation in ladder, (length, padded, invocation)


@pytest.mark.host
def test_a_prompt_below_an_unaligned_max_seq_len_is_served_at_the_bucket_above_it():
    # 1500 is not a bucket, so a 1300-token prompt pads past it to 2048. The
    # paged-KV capacity checks still admit it: prepare() raises if they do not.
    layout = PageTableLayout.resolve(
        block_size=32, model_max_sequence_length=1500, physical_num_blocks=48, max_prefill_chunk_size=2048
    )
    runtime = _runtime(page_table_layout=layout)
    tokens, page_table, prompt_lens, start_pos = _inputs(prompt_length=1300, page_width=layout.raw_capacity_width)

    (prepared,) = runtime.prepare(tokens=tokens, page_table=page_table, prompt_lens=prompt_lens, start_pos=start_pos)

    assert prepared.request.padded_sequence_length == 2048
    assert [chunk.chunk_size for chunk in prepared.request.chunks] == [2048]
    assert prepared.program_signatures[0].invocation_sequence_length == 2048

    # Warmup builds this bucket's prompt at the servable length (47 blocks of 32).
    # It pads to the same bucket, so it compiles the program the 1300 prompt runs.
    servable_length = layout.raw_capacity_width * layout.block_size
    tokens, page_table, prompt_lens, start_pos = _inputs(prompt_length=servable_length, page_width=47)
    (warmup,) = runtime.prepare(tokens=tokens, page_table=page_table, prompt_lens=prompt_lens, start_pos=start_pos)
    assert servable_length == 1504
    assert warmup.program_signatures == prepared.program_signatures


@pytest.mark.host
@pytest.mark.parametrize("max_seq_len", [160, 256, 500, 512, 600, 768, 1000])
def test_every_cached_prefix_plans_inside_the_page_table_below_1024_tokens(max_seq_len):
    # Below 1024 tokens a 129-token tail already pads to the 1024 bucket, longer
    # than max_seq_len, and a cached prefix shifts that chunk further along the
    # page table. The layout the executors resolve must hold every such chunk.
    layout = PageTableLayout.resolve(
        block_size=32,
        model_max_sequence_length=max_seq_len,
        physical_num_blocks=fit_paged_kv_num_blocks(1, max_seq_len=max_seq_len, block_size=32),
        max_prefill_chunk_size=min(2048, max_seq_len),
    )
    runtime = _runtime(page_table_layout=layout)
    servable_length = layout.raw_capacity_width * layout.block_size
    planned_buckets = set()
    for cached_tokens in range(0, servable_length, layout.block_size):
        for uncached_length in sorted({1, 128, 129, servable_length - cached_tokens}):
            if uncached_length > servable_length - cached_tokens:
                continue
            tokens, page_table, prompt_lens, start_pos = _inputs(
                prompt_length=cached_tokens + uncached_length,
                cached_tokens=cached_tokens,
                page_width=layout.raw_capacity_width,
            )

            (prepared,) = runtime.prepare(
                tokens=tokens, page_table=page_table, prompt_lens=prompt_lens, start_pos=start_pos
            )

            request = prepared.request
            assert request.padded_sequence_length == _padded_prefill_length(uncached_length)
            assert request.page_table_width == layout.prefill_width
            last_chunk = request.chunks[-1]
            assert last_chunk.chunk_start_idx + last_chunk.chunk_size <= layout.prefill_width * layout.block_size
            planned_buckets.add((cached_tokens > 0, request.padded_sequence_length))
    # A cached prefix leaves room for a 1024-bucket tail once one block plus 129 tokens fit.
    cached_reaches_1024 = servable_length - layout.block_size > 128
    assert planned_buckets == {(False, 128), (False, 1024), (True, 128)} | (
        {(True, 1024)} if cached_reaches_1024 else set()
    )


@pytest.mark.host
def test_prefill_bucket_ladder_stops_at_the_chunk_cap_and_max_seq_len():
    assert prefill_bucket_ladder(2048, 4096) == (128, 1024, 2048)
    assert prefill_bucket_ladder(4096, 8192) == (128, 1024, 2048, 4096)
    assert prefill_bucket_ladder(2048, 1024) == (128, 1024)
    assert prefill_bucket_ladder(2048, 64) == (64,)


@pytest.fixture
def warnings_logged():
    messages = []
    handler = logger.add(lambda message: messages.append(message.record["message"]), level="WARNING")
    try:
        yield messages
    finally:
        logger.remove(handler)


@pytest.mark.host
def test_eager_degrade_warns_once_per_bucket(warnings_logged):
    runtime = _runtime(trace_lengths=(128, 1024))
    tokens, _, prompt_lens, start_pos = _inputs(prompt_length=1500)

    runtime.note_eager_degrade(tokens=tokens, prompt_lens=prompt_lens, start_pos=start_pos)
    assert len(warnings_logged) == 1
    assert warnings_logged[0].startswith("Prefill bucket 2048 is served eager although trace was requested")

    # A second request at the same bucket, even a different length, adds nothing.
    tokens, _, prompt_lens, start_pos = _inputs(prompt_length=1900)
    runtime.note_eager_degrade(tokens=tokens, prompt_lens=prompt_lens, start_pos=start_pos)
    assert len(warnings_logged) == 1

    # A resumed prompt degrades at the bucket of its uncached suffix, clamped to the chunk cap.
    tokens, _, prompt_lens, start_pos = _inputs(prompt_length=5000, cached_tokens=32)
    runtime.note_eager_degrade(tokens=tokens, prompt_lens=prompt_lens, start_pos=start_pos)
    assert len(warnings_logged) == 1

    # The dedupe is per runtime, so each lane reports its own first degrade.
    tokens, _, prompt_lens, start_pos = _inputs(prompt_length=1500)
    _runtime(trace_lengths=(128, 1024)).note_eager_degrade(tokens=tokens, prompt_lens=prompt_lens, start_pos=start_pos)
    assert len(warnings_logged) == 2


@pytest.mark.host
def test_eager_degrade_ignores_malformed_request_metadata(warnings_logged):
    runtime = _runtime()
    runtime.note_eager_degrade(tokens=torch.zeros(4, dtype=torch.long))
    assert warnings_logged == []


def _returns_hidden_without_slice_guard(function: ast.FunctionDef) -> bool:
    for node in ast.walk(function):
        if not isinstance(node, ast.If) or not any(isinstance(stmt, ast.Return) for stmt in node.body):
            continue
        names = {child.id for child in ast.walk(node.test) if isinstance(child, ast.Name)}
        if "get_last_token" in names and "last_token_slice" not in names:
            return True
    return False


@pytest.mark.host
@pytest.mark.parametrize(
    "model_path",
    sorted((Path(__file__).parents[2] / "src/tt_transformers/models").glob("*/model.py")),
    ids=lambda path: path.parent.name,
)
def test_model_prefill_honours_runtime_last_token_slice(model_path):
    # The eager chunk body passes get_last_token=-1 with a runtime last_token_slice
    # and expects last-token logits. A model that returns the full hidden state
    # whenever get_last_token is -1 hands the collector a hidden-width row.
    tree = ast.parse(model_path.read_text(encoding="utf-8"))
    offenders = [
        node.name
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef)
        and node.name == "prefill_forward"
        and "last_token_slice" in {arg.arg for arg in node.args.args + node.args.kwonlyargs}
        and _returns_hidden_without_slice_guard(node)
    ]
    assert not offenders


@pytest.mark.host
def test_trace_workspace_prime_uses_persistent_output_and_releases_only_transients(monkeypatch):
    runtime = _runtime()
    tokens, page_table, prompt_lens, start_pos = _inputs(prompt_length=80)
    prepared = runtime.prepare(
        tokens=tokens, page_table=page_table, prompt_lens=prompt_lens, empty_slots=[0], start_pos=start_pos
    )[0]
    persistent = PrefillHiddenPersistentInputs(device_inputs="device-inputs")
    state = PrefillReplayState(position_inputs="positions", kpt=None, sampled_output="persistent-output")
    events = []
    monkeypatch.setattr(
        runtime,
        "_prepare_sampling_state",
        lambda value, *, count_tokens: events.append(("sampling", value, count_tokens)),
    )
    monkeypatch.setattr(runtime, "_run_hidden_body", lambda *args, **kwargs: "temporary-hidden")

    def finish(value, hidden, workspace):
        assert value is prepared
        assert hidden == "temporary-hidden"
        assert workspace is state
        return InvocationResult(value="persistent-output", owned=("temporary-logits",))

    monkeypatch.setattr(runtime.trace, "finish", finish)
    monkeypatch.setattr(ttnn, "synchronize_device", lambda _: events.append(("sync",)))
    monkeypatch.setattr(
        runtime, "_release_or_retain_transient", lambda values: events.append(("release", values)) or []
    )
    plan = runtime.capture_plan(prepared)

    plan.prime_workspace(persistent, state)

    assert events == [
        ("sampling", prepared, True),
        ("sync",),
        ("release", ("temporary-hidden", ("temporary-logits",))),
        ("sync",),
    ]
