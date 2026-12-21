# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Static configuration and resolved geometry for the LLM runtime toolkit."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import ttnn

from tt_transformers.llm_runtime.prefill.plan import _padded_prefill_length

TraceMode = Literal["none", "decode_only", "all"]

_PAGE_TABLE_WIDTH_ALIGNMENT = 8


@dataclass(frozen=True)
class TraceConfig:
    """Select which already-compiled graphs receive trace artifacts."""

    mode: TraceMode = "decode_only"

    def __post_init__(self) -> None:
        if self.mode not in ("none", "decode_only", "all"):
            raise ValueError(f"Unsupported trace mode: {self.mode!r}")

    @property
    def prefill_enabled(self) -> bool:
        return self.mode == "all"

    @property
    def decode_enabled(self) -> bool:
        return self.mode in ("decode_only", "all")


@dataclass(frozen=True)
class WarmupConfig:
    """Select graph coverage while retaining model-derived defaults.

    ``prefill_seq_lens=None`` asks the executor for the model's default: every
    prefill bucket up to the chunk cap when any trace is configured, otherwise
    the runtime's supported trace lengths, falling back to 128 (see
    `resolve_prefill_warmup_seq_lens`). Logits coverage is always
    required. Forced-top-k prefill and greedy decode coverage are added when
    dynamic warmup enables device sampling. Additional top-k decode coverage is
    explicitly opt in.

    ``prefill_batch_sizes`` is the batch ladder warmed at the 128 bucket under
    dynamic batched prefill. It is not consulted when the prefill runtime has
    fixed ``(bucket, F)`` waves: each bucket then warms batch 1, plus ``F`` where
    one is fixed, because no other batch size can be planned.
    """

    prefill_seq_lens: tuple[int, ...] | None = None
    prefill_batch_sizes: tuple[int, ...] = (1, 2, 4, 8, 16, 32)
    include_decode_top_k: bool = False

    def __post_init__(self) -> None:
        if self.prefill_seq_lens is not None:
            self._validate_positive_tuple("prefill_seq_lens", self.prefill_seq_lens)
        self._validate_positive_tuple("prefill_batch_sizes", self.prefill_batch_sizes)

    @staticmethod
    def _validate_positive_tuple(name: str, values: tuple[int, ...]) -> None:
        if not isinstance(values, tuple):
            raise TypeError(f"{name} must be a tuple so WarmupConfig remains immutable")
        if not values:
            raise ValueError(f"{name} must not be empty")
        if any(not isinstance(value, int) or isinstance(value, bool) or value <= 0 for value in values):
            raise ValueError(f"{name} values must be positive integers")
        if len(set(values)) != len(values):
            raise ValueError(f"{name} values must be unique")


@dataclass(frozen=True)
class PagedKVCacheConfig:
    """Static paged-KV policy plus an optional resolved physical capacity."""

    block_size: int
    max_num_blocks: int
    dtype: ttnn.DataType
    memory_config: ttnn.MemoryConfig = ttnn.DRAM_MEMORY_CONFIG
    num_blocks: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.block_size, int) or isinstance(self.block_size, bool) or self.block_size <= 0:
            raise ValueError("block_size must be a positive integer")
        if (
            not isinstance(self.max_num_blocks, int)
            or isinstance(self.max_num_blocks, bool)
            or self.max_num_blocks <= 0
        ):
            raise ValueError("max_num_blocks must be a positive integer")
        if self.num_blocks is not None:
            if not isinstance(self.num_blocks, int) or isinstance(self.num_blocks, bool) or self.num_blocks <= 0:
                raise ValueError("num_blocks must be a positive integer when resolved")
            if self.num_blocks > self.max_num_blocks:
                raise ValueError(f"num_blocks ({self.num_blocks}) exceeds max_num_blocks ({self.max_num_blocks})")

    def is_resolved(self) -> bool:
        return self.num_blocks is not None


@dataclass(frozen=True)
class PageTableLayout:
    """Resolved page-table geometry shared by prefill, decode, and warmup."""

    block_size: int
    raw_capacity_width: int
    prefill_width: int
    decode_width: int

    @classmethod
    def resolve(
        cls,
        *,
        block_size: int,
        model_max_sequence_length: int,
        physical_num_blocks: int,
        max_prefill_chunk_size: int,
    ) -> PageTableLayout:
        values = {
            "block_size": block_size,
            "model_max_sequence_length": model_max_sequence_length,
            "physical_num_blocks": physical_num_blocks,
            "max_prefill_chunk_size": max_prefill_chunk_size,
        }
        for name, value in values.items():
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")

        model_width = _ceil_div(model_max_sequence_length, block_size)
        raw_width = min(model_width, physical_num_blocks)
        decode_width = _round_up(raw_width, _PAGE_TABLE_WIDTH_ALIGNMENT)
        if decode_width > physical_num_blocks:
            # The paged-cache update refuses a page table wider than the cache,
            # so every decode step would fail. Refuse the geometry at load.
            raise ValueError(
                f"The paged KV cache has {physical_num_blocks} blocks, fewer than the {decode_width}-block decode "
                f"page table ({raw_width} blocks of {block_size} tokens, padded to a multiple of "
                f"{_PAGE_TABLE_WIDTH_ALIGNMENT}). Allocate at least {decode_width} blocks."
            )
        # The prefill table pads the servable blocks by the most a chunk can run
        # past them: max_prefill_chunk_size - 1 tokens for a cap-sized slice, or
        # a bucket's padding for a whole bucket. From 1024 tokens up the chunk
        # bound also covers that padding: a bucket above 1024 is less than twice
        # the prompt that pads to it, and the 1024 bucket pads by at most 895
        # tokens. A shorter bound does not, because a 129-token tail runs the
        # whole 1024 bucket even when max_seq_len is 512, so pad by the bucket
        # the bound pads to.
        chunk_bound = (
            max_prefill_chunk_size if max_prefill_chunk_size >= 1024 else _padded_prefill_length(max_prefill_chunk_size)
        )
        padding_blocks = _ceil_div(chunk_bound - 1, block_size)
        prefill_width = _round_up(raw_width + padding_blocks, _PAGE_TABLE_WIDTH_ALIGNMENT)
        return cls(
            block_size=block_size,
            raw_capacity_width=raw_width,
            prefill_width=prefill_width,
            decode_width=decode_width,
        )

    def __post_init__(self) -> None:
        if self.block_size <= 0 or self.raw_capacity_width <= 0:
            raise ValueError("page-table block size and capacity width must be positive")
        if self.prefill_width < self.raw_capacity_width or self.decode_width < self.raw_capacity_width:
            raise ValueError("canonical page-table widths cannot be smaller than raw capacity")
        if self.prefill_width % _PAGE_TABLE_WIDTH_ALIGNMENT or self.decode_width % _PAGE_TABLE_WIDTH_ALIGNMENT:
            raise ValueError("canonical page-table widths must satisfy alignment")


def fit_paged_kv_num_blocks(num_blocks: int, *, max_seq_len: int, block_size: int) -> int:
    """Return ``num_blocks`` raised, if needed, to hold one sequence's decode page table.

    The decode page table is ``ceil(max_seq_len / block_size)`` blocks padded to
    a multiple of 8, and the cache must have at least that many blocks. One
    sequence's worth of blocks falls short of it whenever ``max_seq_len`` is not
    a multiple of ``8 * block_size``. Any count that already fits is unchanged.
    """

    return max(int(num_blocks), _round_up(_ceil_div(int(max_seq_len), int(block_size)), _PAGE_TABLE_WIDTH_ALIGNMENT))


def _ceil_div(value: int, divisor: int) -> int:
    return (value + divisor - 1) // divisor


def _round_up(value: int, alignment: int) -> int:
    return _ceil_div(value, alignment) * alignment
