# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Device grammar through a data-parallel lane group: Llama 3.2 1B as two lanes on one N300.

The vLLM facade drives a ``tt_data_parallel=2`` group the way vLLM's TT plugin
drives a model that folds data parallelism into lanes: enable grammar, warm up
with grammar twins, prefill, then defer each decode step and sample it through
a synthetic allowed-token mask. Lane 0's rows and lane 1's rows get disjoint
allowed sets, so a mask row that reached the wrong lane, or the wrong row of a
lane, samples a token outside its set. No grammar engine is involved.
"""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch
import ttnn
from transformers import AutoConfig

from tt_transformers.models.llama32_1b.hf_generator import DEFAULT_HF_MODEL, DEFAULT_HF_REVISION
from tt_transformers.models.llama32_1b.vllm_generator import Llama32_1BGenerator
from tt_transformers.sampling import SamplingParams
from tt_transformers.sampling.grammar_bitmask import packed_grammar_width

pytestmark = [
    pytest.mark.usefixtures("skip_on_galaxy_system"),
    pytest.mark.parametrize(
        "ttnn_mesh_device",
        [
            {
                "mesh_shape": (1, 2),
                "trace_region_size": 64 << 20,
                "num_command_queues": 1,
                "fabric_config": ttnn.FabricConfig.FABRIC_1D,
            }
        ],
        indirect=True,
        scope="module",
        ids=["1x2"],
    ),
]

_LANES = 2
_BATCH = 64  # 32 rows per lane
_PER_LANE = _BATCH // _LANES
_MAX_SEQ_LEN = 2048
_BLOCK_SIZE = 32
_PAGE_TABLE_WIDTH = _MAX_SEQ_LEN // _BLOCK_SIZE
_PROMPT_LEN = 16


def _lane_of(row: int) -> int:
    return row // _PER_LANE


def _single_tokens(lane_bases: tuple[int, int]) -> dict[int, list[int]]:
    """One allowed token per row, from a different range on each lane."""

    return {row: [lane_bases[_lane_of(row)] + row % _PER_LANE] for row in range(_BATCH)}


def _token_sets(lane_bases: tuple[int, int]) -> dict[int, list[int]]:
    """Three allowed tokens per row, from a different range on each lane."""

    return {
        row: [lane_bases[_lane_of(row)] + 3 * (row % _PER_LANE) + offset for offset in range(3)]
        for row in range(_BATCH)
    }


def _mask(allowed: dict[int, list[int]] | None, vocab_size: int) -> torch.Tensor | None:
    if allowed is None:
        return None
    width = packed_grammar_width(vocab_size)
    mask = torch.full((_BATCH, width), -1, dtype=torch.int32)
    for row, token_ids in allowed.items():
        words = torch.zeros(width, dtype=torch.int64)
        for token_id in token_ids:
            words[token_id // 32] |= 1 << (token_id % 32)
        mask[row] = words.to(torch.int32)
    return mask


def _sampling(*, temperature: float, top_k: int, top_p: float) -> SamplingParams:
    return SamplingParams(
        temperature=[temperature] * _BATCH,
        top_k=[top_k] * _BATCH,
        top_p=[top_p] * _BATCH,
        presence_penalty=[0.0] * _BATCH,
        frequency_penalty=[0.0] * _BATCH,
        repetition_penalty=[1.0] * _BATCH,
        seed=[None] * _BATCH,
        enable_log_probs=[False] * _BATCH,
        num_logprobs=[0] * _BATCH,
    )


_GREEDY = _sampling(temperature=0.0, top_k=1, top_p=1.0)
_TOP_K_32 = _sampling(temperature=0.8, top_k=32, top_p=0.9)


def _token_list(output) -> list[int]:
    tokens = output[0] if isinstance(output, tuple) else output
    return [int(token) for token in torch.as_tensor(tokens).reshape(-1)[:_BATCH]]


@pytest.fixture(scope="module")
def hf_model() -> str:
    return os.environ.get("HF_MODEL", DEFAULT_HF_MODEL)


@pytest.fixture(scope="module")
def generator(ttnn_mesh_device, hf_model):
    if ttnn_mesh_device.get_num_devices() != 2:
        pytest.skip("two Llama 3.2 1B lanes need a two-device mesh")
    model = Llama32_1BGenerator.initialize_vllm_model(
        SimpleNamespace(_name_or_path=hf_model),
        ttnn_mesh_device,
        max_batch_size=_BATCH,
        max_seq_len=_MAX_SEQ_LEN,
        tt_data_parallel=_LANES,
        trace_mode="all",
        device_sampling_enabled=True,
    )
    try:
        yield model
    finally:
        model.cleanup()


@pytest.mark.device
@pytest.mark.model
@pytest.mark.wormhole
@pytest.mark.n300
def test_a_two_lane_group_samples_each_lane_through_its_own_mask_rows(generator, hf_model):
    hf_config = AutoConfig.from_pretrained(
        hf_model, revision=DEFAULT_HF_REVISION if hf_model == DEFAULT_HF_MODEL else None
    )
    vocab_size = int(hf_config.vocab_size)
    head_dim = hf_config.hidden_size // hf_config.num_attention_heads

    # The plugin's order: KV allocation, grammar, eager then traced warmup.
    blocks_per_lane = _PER_LANE * _PAGE_TABLE_WIDTH
    kv_cache = generator.allocate_kv_cache(
        (blocks_per_lane, hf_config.num_key_value_heads, _BLOCK_SIZE, head_dim),
        torch.bfloat16,
        hf_config.num_hidden_layers,
    )
    generator.enable_device_grammar()
    assert generator.device_grammar_enabled
    prefill_warmup = {"kv_cache": kv_cache, "can_sample_on_device": True}
    decode_warmup = {
        "kv_cache": kv_cache,
        "max_batch_size": _BATCH,
        "num_blocks": _PAGE_TABLE_WIDTH,
        "can_sample_on_device": True,
        "can_sample_device_grammar": True,
    }
    generator.warmup_model_prefill(enable_trace=False, **prefill_warmup)
    generator.warmup_model_decode(enable_trace=False, **decode_warmup)
    generator.already_warmed_up_prefill = False
    generator.warmup_model_prefill(enable_trace=True, **prefill_warmup)
    generator.warmup_model_decode(enable_trace=True, **decode_warmup)

    # Each lane owns its own block pool, so both lanes use the same lane-local table.
    lane_table = torch.arange(blocks_per_lane, dtype=torch.int32).reshape(_PER_LANE, _PAGE_TABLE_WIDTH)
    page_table = lane_table.repeat(_LANES, 1)
    prompts = torch.randint(1000, 30000, (_BATCH, _PROMPT_LEN), generator=torch.Generator().manual_seed(0))
    first = generator.prefill_forward(
        prompts,
        page_table,
        enable_trace=True,
        prompt_lens=[_PROMPT_LEN] * _BATCH,
        empty_slots=list(range(_BATCH)),
        kv_cache=kv_cache,
        sampling_params=_GREEDY,
    )
    tokens = _token_list(first)
    position = _PROMPT_LEN

    def step(allowed, *, sampling, reload_inputs, async_read):
        """One deferred step in the plugin's synchronous or asynchronous order.

        A step that reloads its inputs also reloads and resets its sampling
        state, as the plugin does when the batch changes; a steady step does
        neither.
        """

        nonlocal tokens, position
        payload = generator.decode_forward(
            torch.tensor(tokens, dtype=torch.long),
            torch.full((_BATCH,), position, dtype=torch.long),
            page_table,
            enable_trace=True,
            kv_cache=kv_cache,
            read_from_device=False,
            reload_inputs=reload_inputs,
            reload_sampling_params=reload_inputs,
            reset_sampling_state=reload_inputs,
            defer_device_sampling=True,
        )
        sampled = generator.sample_deferred_decode(
            payload, sampling_params=sampling, grammar_bitmask=_mask(allowed, vocab_size)
        )
        if async_read:
            host_outputs, events = generator.read_decode_output(sampled, async_read=True)
            for event in events:
                ttnn.event_synchronize(event)
            output = generator.process_decode_output_host(host_outputs, is_tokens=True)
        else:
            output = generator.process_decode_output_host(sampled, is_tokens=True)
        tokens = _token_list(output)
        position += 1
        return tokens

    # Greedy with one allowed token per row: every row must sample exactly that token.
    lane_a = _single_tokens((1000, 50000))
    lane_b = _single_tokens((70000, 2000))
    assert step(lane_a, sampling=_GREEDY, reload_inputs=True, async_read=False) == [
        lane_a[row][0] for row in range(_BATCH)
    ]
    unmasked = step(None, sampling=_GREEDY, reload_inputs=False, async_read=True)
    assert any(token != lane_a[row][0] for row, token in enumerate(unmasked)), "the None step kept a stale mask"
    assert step(lane_b, sampling=_GREEDY, reload_inputs=False, async_read=True) == [
        lane_b[row][0] for row in range(_BATCH)
    ]

    # A None mask samples unmasked: the same step through an all-allowed mask and
    # through the immediate device-sampled decode gives the same greedy tokens.
    replay_tokens, replay_position = tokens, position
    none_step = step(None, sampling=_GREEDY, reload_inputs=True, async_read=False)
    tokens, position = replay_tokens, replay_position
    all_allowed = step({}, sampling=_GREEDY, reload_inputs=True, async_read=False)
    immediate = generator.decode_forward(
        torch.tensor(replay_tokens, dtype=torch.long),
        torch.full((_BATCH,), replay_position, dtype=torch.long),
        page_table,
        enable_trace=True,
        kv_cache=kv_cache,
        sampling_params=_GREEDY,
        reload_inputs=True,
        reload_sampling_params=True,
        reset_sampling_state=True,
    )
    assert none_step == all_allowed == _token_list(immediate)

    # top-k 32 over three allowed tokens per row; constrained, None and back across replays.
    sets_c = _token_sets((3000, 60000))
    sets_d = _token_sets((90000, 20000))
    schedule = [(sets_c, True), (sets_d, False), (None, False), (sets_c, False), (sets_d, False), (sets_c, False)]
    for index, (allowed, async_read) in enumerate(schedule):
        sampled = step(
            allowed,
            sampling=_TOP_K_32,
            reload_inputs=index == 0,
            async_read=async_read,
        )
        if allowed is None:
            continue
        outside = [(row, token) for row, token in enumerate(sampled) if token not in allowed[row]]
        assert not outside, f"step {index}: rows sampled outside their allowed set: {outside[:8]}"
