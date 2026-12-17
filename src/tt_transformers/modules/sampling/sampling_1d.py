# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""
Sampling1D: Top-k/top-p/temperature sampling for 1D mesh topologies.

TTTv2 module — declarative config, lazy buffer allocation, k/p/temp as per-call args.
No mutable sampling state stored on the module.

See also: src/tt_transformers/sampling/tt_sampling.py (TTTv1 source)
"""

from __future__ import annotations

import inspect
import sys
from dataclasses import dataclass, replace
from typing import Any

import ttnn
from loguru import logger

from tt_transformers.device_ownership import compatibility_default_device
from tt_transformers.modules.lazy_buffer import LazyBuffer, resolve_lazy_buffer
from tt_transformers.modules.lightweightmodule import LightweightModule
from tt_transformers.modules.tt_ccl import get_tt_ccl
from tt_transformers.sampling.grammar_bitmask import (
    GRAMMAR_WORD_BITS,
    all_allowed_grammar_bitmask,
    format_grammar_bitmask,
    grammar_layout_error,
)
from tt_transformers.sampling.vocab_padding import (
    build_invalid_vocab_mask,
    build_tail_invalid_vocab_mask,
    get_vocab_num_shards,
    get_vocab_shard_dims,
)

# ---------------------------------------------------------------------------
# Power-of-2 helpers (local copies; keep this TTTv2 module self-contained)
# ---------------------------------------------------------------------------


def _is_power_of_2(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def _upper_power_of_2(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


# ---------------------------------------------------------------------------
# Width limits: ttnn.topk and ttnn.untilize both cap the row width they accept
# in a single program, so the single-device sampler must cut wide vocabularies
# into chunks. The adaptive top-k split is from tt-metal #53167; the chunked
# untilize (including its acceptance of an uneven trailing chunk) is from
# tt-metal #55343.
# ---------------------------------------------------------------------------

# Widest input ttnn.topk accepts in one call; vocabs beyond it must be chunked.
TOPK_MAX_WIDTH = 64 * 1024

# ---------------------------------------------------------------------------
# Greedy tie-break (port of TTTv1 TTSampling._adjust_values_for_tiebreak,
# tt-metal #50687 / #52177). ttnn.sampling breaks exact value ties by candidate
# position, and the position a tied logit lands at after the unstable top-k and
# the all-gather is not stable, so a greedy (k == 1) user can flip between two
# tied tokens across slots and runs. Boosting the lowest-global-index tied
# maximum makes the greedy pick equal torch.argmax's.
# ---------------------------------------------------------------------------

# bfloat16 spacing at magnitude |x| is between |x| * 2^-8 and |x| * 2^-7, so a 2^-6
# relative boost is at least 2 ULP at every magnitude; a power of two keeps it exact.
TIEBREAK_DELTA_SCALE = 2**-6
# Keeps the boost strictly positive when the tied maximum is exactly 0.0.
TIEBREAK_DELTA_FLOOR = 1e-30
# Added to the global index of every non-maximum so the row min over indices lands on
# a tied maximum. A power of two (exact in bfloat16), above any padded vocabulary.
TIEBREAK_INDEX_SENTINEL = 2**24


def _num_single_device_vocab_splits(padded_vocab_size: int) -> int | None:
    """Fewest power-of-two same-device chunks whose width fits ttnn.topk.

    Two chunks preserve the historical behaviour for every vocab up to 128K;
    larger vocabs get four (e.g. the 152064-wide Qwen 7B tokenizers, whose
    half-split of 76032 is over the cap). Returns None when no tile-aligned cut
    exists, in which case the caller must fall back to host sampling instead of
    constructing the device sampler.
    """
    num_splits = 2
    while padded_vocab_size // num_splits > TOPK_MAX_WIDTH:
        num_splits *= 2
    chunk_width = padded_vocab_size // num_splits
    if padded_vocab_size % num_splits != 0 or chunk_width % ttnn.TILE_SIZE != 0:
        return None
    return num_splits


def _untilize_chunk_count(width: int) -> int:
    """Fewest tile-aligned chunks of at most TOPK_MAX_WIDTH each, or 1 when the
    row is narrow enough (<= 2 * TOPK_MAX_WIDTH, the widest row known to untilize
    in one program before its circular buffers clash with resident L1 buffers).

    Prefer an even cut so every chunk is at least half of TOPK_MAX_WIDTH wide
    (the search is bounded to twice the minimum count); the caller's split
    accepts an uneven trailing chunk when no even cut exists.
    """
    if width <= 2 * TOPK_MAX_WIDTH:
        return 1
    min_chunks = (width + TOPK_MAX_WIDTH - 1) // TOPK_MAX_WIDTH  # ceil(width / TOPK_MAX_WIDTH)
    num_chunks = min_chunks
    max_chunks = 2 * num_chunks
    while num_chunks <= max_chunks:
        if width % num_chunks == 0 and (width // num_chunks) % ttnn.TILE_SIZE == 0:
            return num_chunks
        num_chunks += 1
    return min_chunks


def _untilize_chunk_width(width: int, num_chunks: int) -> int:
    """Tile-aligned ttnn.split size that cuts ``width`` into ``num_chunks`` pieces
    (the last one shorter when the row does not divide evenly)."""
    per_chunk = (width + num_chunks - 1) // num_chunks  # ceil(width / num_chunks)
    return (per_chunk + ttnn.TILE_SIZE - 1) // ttnn.TILE_SIZE * ttnn.TILE_SIZE  # round up to a tile


def _greedy_column(k, rows: int, sub_core_grids=None):
    """[1, 1, rows, 1] bfloat16 TILE mask, 1.0 where the per-user ``k`` is 1 (greedy).

    Derived on device from the ``k`` tensor ttnn.sampling consumes, so it can never
    disagree with it and needs no extra host-to-device write before a trace replay.
    ``k`` is the [B] ROW_MAJOR uint32 per-user tensor; B >= rows.
    """
    batch = int(k.shape[-1])
    k_row = ttnn.reshape(k, (1, 1, 1, batch))
    k_tile = ttnn.to_layout(k_row, ttnn.TILE_LAYOUT)
    k_bf16 = ttnn.typecast(k_tile, ttnn.bfloat16, sub_core_grids=sub_core_grids)  # k <= max_top_k: exact
    ttnn.deallocate(k_tile)
    is_greedy_row = ttnn.eq(k_bf16, 1.0, sub_core_grids=sub_core_grids)
    ttnn.deallocate(k_bf16)
    greedy_col = ttnn.transpose(is_greedy_row, -2, -1)  # [1, 1, batch, 1]
    ttnn.deallocate(is_greedy_row)
    if rows == batch:
        return greedy_col
    sliced = ttnn.slice(greedy_col, [0, 0, 0, 0], [1, 1, rows, 1])
    ttnn.deallocate(greedy_col)
    return sliced


def _adjust_values_for_tiebreak(values, global_indices, greedy_col, sub_core_grids=None):
    """Boost, for greedy rows only, the lowest-global-index candidate among the tied maxima.

    ``values`` is the [1, 1, B, W] bfloat16 TILE candidate set ttnn.sampling reads and
    ``global_indices`` the matching int32 TILE global vocab ids. The boost is >= 2 bf16 ULP of
    the row maximum, so ttnn.sampling's pick for a k == 1 row is the lowest tied id whatever
    position the candidates arrived in. Rows with ``greedy_col == 0`` get a zero boost, so
    their values, and therefore their sampling, are bit-identical.

    The value half runs in bfloat16, where the max and the comparisons against it are exact.
    The index half must run in int32: min/max over a float tensor go to the FPU, which
    truncates to a 10-bit mantissa, so every index above 2**11 would round to a value equal to
    no real index and the boost would silently become a no-op.

    Known limitation (as in TTTv1): the pick is the lowest id among the gathered candidates.
    If one device shard holds more than ``max_top_k`` maxima tied at the same value, its local
    top-k drops some of them before the gather.
    """
    scg = sub_core_grids
    maxv = ttnn.max(values, dim=3, keepdim=True, sub_core_grids=scg)  # [1, 1, B, 1]
    is_max = ttnn.eq(values, maxv, sub_core_grids=scg)
    not_max = ttnn.lt(values, maxv, sub_core_grids=scg)

    abs_max = ttnn.abs(maxv, sub_core_grids=scg)
    ttnn.deallocate(maxv)
    delta_scaled = ttnn.multiply(abs_max, TIEBREAK_DELTA_SCALE, sub_core_grids=scg)
    ttnn.deallocate(abs_max)
    delta = ttnn.add(delta_scaled, TIEBREAK_DELTA_FLOOR, sub_core_grids=scg)  # [1, 1, B, 1]
    ttnn.deallocate(delta_scaled)

    idx = ttnn.typecast(global_indices, ttnn.int32, sub_core_grids=scg)
    offset = ttnn.multiply(not_max, TIEBREAK_INDEX_SENTINEL, sub_core_grids=scg)  # bf16, exact
    ttnn.deallocate(not_max)
    offset_i32 = ttnn.typecast(offset, ttnn.int32, sub_core_grids=scg)
    ttnn.deallocate(offset)
    masked_idx = ttnn.add(idx, offset_i32, sub_core_grids=scg)
    ttnn.deallocate(offset_i32)
    lowest_idx = ttnn.min(masked_idx, dim=3, keepdim=True, sub_core_grids=scg)  # [1, 1, B, 1] int32
    ttnn.deallocate(masked_idx)

    is_lowidx_i32 = ttnn.eq(idx, lowest_idx, sub_core_grids=scg)
    ttnn.deallocate(idx)
    ttnn.deallocate(lowest_idx)
    is_lowidx = ttnn.typecast(is_lowidx_i32, ttnn.bfloat16, sub_core_grids=scg)
    ttnn.deallocate(is_lowidx_i32)
    is_winner = ttnn.multiply(is_max, is_lowidx, sub_core_grids=scg)  # 1.0 at exactly one candidate
    ttnn.deallocate(is_max)
    ttnn.deallocate(is_lowidx)

    winner_gated = ttnn.multiply(is_winner, greedy_col, sub_core_grids=scg)
    ttnn.deallocate(is_winner)
    boost = ttnn.multiply(winner_gated, delta, sub_core_grids=scg)
    ttnn.deallocate(winner_gated)
    ttnn.deallocate(delta)

    adjusted = ttnn.add(values, boost, sub_core_grids=scg)
    ttnn.deallocate(boost)
    return adjusted


# Additive block value for a disallowed grammar token: the bf16 maximum, so a
# blocked logit lands at the bf16 minimum like a padded vocab column. The plugin
# contract says -inf; a finite minimum selects the same tokens (argmax never
# picks it over an allowed token and its probability is zero), and scaling by
# inf would turn every allowed token's 0 into NaN.
_BF16_MAX = 3.3895313892515355e38

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


@dataclass
class Sampling1DConfig:
    """Declarative config for Sampling1D.

    Buffer fields use the triple-type pattern: ``LazyBuffer | ttnn.Tensor | None``.
    k/p/temp are NOT stored here — they are per-call forward args.
    """

    vocab_size: int  # Required. Padded logits width; caller pre-pads to be divisible by num_devices.
    valid_vocab_size: int | None = None  # Real token vocabulary size. Defaults to vocab_size.
    mesh_device: ttnn.MeshDevice | None = None  # None → audited compatibility default
    tt_ccl: Any = None  # None → get_tt_ccl(mesh_device) if multi-device
    max_batch_size: int = 32
    max_top_k: int = 32
    sub_core_grids: Any = None
    sub_core_grid_topk: Any = None
    start_core: ttnn.CoreCoord | None = None  # None → CoreCoord(0,0)
    num_gather_links: int = 1
    sampling_memory_config: ttnn.MemoryConfig | None = None  # None → DRAM_MEMORY_CONFIG
    allow_force_argmax: bool = False
    num_argmax_gather_links: int | None = None  # None → same as num_gather_links
    ag_topology: ttnn.Topology | None = None  # None → Topology.Linear
    argmax_chunks_per_sync: int = 10
    argmax_num_workers_per_link: int = 1
    # Pad each per-device logit shard up to the next power of 2 before ttnn.topk. Big device-perf
    # win for non-power-of-2 vocab on the multi-device path (TTTv1's pad_logits_to_power_of_2).
    # Strict TTTv1 parity: only the multi-device path is padded — the 1×1 multi_step split path
    # is left unpadded.
    pad_to_power_of_2: bool = False

    # --- Persistent buffer specs (LazyBuffer | ttnn.Tensor | None) ---
    # Static index buffers (computed from vocab_size + num_devices, never mutated)
    index_offsets: LazyBuffer | ttnn.Tensor | None = None  # [1,1,32,max_top_k*num_devices], int32, TILE
    invalid_vocab_mask: LazyBuffer | ttnn.Tensor | None = None  # Full fallback mask, sharded like logits
    invalid_vocab_tail_mask: LazyBuffer | ttnn.Tensor | None = None  # Compact [1,1,32,tail] local mask
    invalid_vocab_tail_width: int = 0
    # Seed/ID buffers (seeds mutable via LazyBuffer.update(), user_ids static)
    seeds: LazyBuffer | ttnn.Tensor | None = None  # [32], uint32, ROW_MAJOR
    user_ids: LazyBuffer | ttnn.Tensor | None = None  # [32], uint32, ROW_MAJOR

    @staticmethod
    def _buf_resolved(buf) -> bool:
        if buf is None:
            return False
        if isinstance(buf, ttnn.Tensor):
            return True
        return buf.is_resolved()

    def is_resolved(self) -> bool:
        if self.mesh_device is None:
            return False
        if self.mesh_device.get_num_devices() > 1 and self.tt_ccl is None:
            return False
        required_buffers = ["index_offsets", "seeds", "user_ids"]
        if not all(self._buf_resolved(getattr(self, f)) for f in required_buffers):
            return False
        if self.valid_vocab_size is not None and self.valid_vocab_size < self.vocab_size:
            return self._buf_resolved(self.invalid_vocab_mask) or self._buf_resolved(self.invalid_vocab_tail_mask)
        return True


# ---------------------------------------------------------------------------
# Module
# ---------------------------------------------------------------------------


class Sampling1D(LightweightModule):
    """Top-k/top-p/temperature sampling for 1D mesh topologies.

    k/p/temp are per-call forward args — NOT stored on the module. This eliminates
    mutable sampling state.

    Device grammar sampling (vLLM structured outputs) is opt-in: after
    ``enable_device_grammar`` allocates the packed-mask buffer,
    ``update_grammar_bitmask`` stages a mask and ``decode_forward(apply_grammar=True)``
    blocks every disallowed token before the argmax or top-k selection.
    """

    # Persistent packed grammar mask and the [0, 32) shift vector that unpacks it.
    # None until enable_device_grammar(); class defaults so from_config() needs no setup.
    _grammar_bitmask: ttnn.Tensor | None = None
    _grammar_shift: ttnn.Tensor | None = None

    def __init__(self, vocab_size: int, mesh_device: ttnn.MeshDevice | None = None, **kwargs):
        """Happy path — minimal required args."""
        super().__init__()
        self.config = _resolve_sampling1d_config(
            Sampling1DConfig(vocab_size=vocab_size, mesh_device=mesh_device, **kwargs)
        )
        self._device_buffers_loaded = False
        self._bind_strategy()

    @classmethod
    def from_config(cls, config: Sampling1DConfig) -> Sampling1D:
        """Power path — fully custom config."""
        instance = object.__new__(cls)
        super(Sampling1D, instance).__init__()
        instance.config = _resolve_sampling1d_config(config)
        instance._device_buffers_loaded = False
        instance._bind_strategy()
        return instance

    # -- Strategy binding (TTTv2: no if-else in forward) ----------------------

    def _bind_strategy(self):
        """Bind self._topk to the correct strategy based on mesh topology."""
        cluster_shape = self.config.mesh_device.shape
        self._multi_step_reduction = list(cluster_shape) == [1, 1]
        if self._multi_step_reduction:
            # Same-device top-k runs the vocab in chunks that each fit ttnn.topk.
            # _resolve_sampling1d_config already validated this cut and built
            # index_offsets to match, so a None here would be a caller bug.
            self._num_vocab_splits = _num_single_device_vocab_splits(self.config.vocab_size)
            if self._num_vocab_splits is None:
                raise ValueError(
                    f"padded vocab_size={self.config.vocab_size} cannot be cut into tile-aligned "
                    f"single-device top-k chunks of at most {TOPK_MAX_WIDTH}"
                )
            self._topk = self._topk_single_device
        else:
            self._num_vocab_splits = None
            self._topk = self._topk_multi_device

        # Argmax strategy: single vs multi-device
        num_devices = self.config.mesh_device.get_num_devices()
        if num_devices > 1:
            self._pre_argmax_gather = self._argmax_all_gather
        else:
            self._pre_argmax_gather = self._argmax_noop

        # Memory config strategy for top-k post-processing
        cfg = self.config
        if cfg.sampling_memory_config is not None and cfg.sampling_memory_config != ttnn.DRAM_MEMORY_CONFIG:
            self._prepare_topk_memory = self._topk_memory_sharded_roundtrip
        else:
            self._prepare_topk_memory = self._topk_memory_noop

        # CCL introspection (port from TTSampling.__init__ lines 77-91)
        self._line_all_gather = getattr(self.config.tt_ccl, "line_all_gather", None) if self.config.tt_ccl else None
        self._line_all_gather_supports_buffer_key = False
        if callable(self._line_all_gather):
            try:
                sig = inspect.signature(self._line_all_gather)
                params = sig.parameters
                self._line_all_gather_supports_buffer_key = "buffer_key" in params or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
                )
            except (TypeError, ValueError):
                logger.warning("Unable to inspect line_all_gather signature")

    # -- Device buffers (idempotent) ------------------------------------------

    def load_device_buffers(self):
        """Materialize all LazyBuffer fields from resolved config."""
        if self._device_buffers_loaded:
            return

        assert self.config.is_resolved(), "config must be resolved before loading device buffers!"
        cfg = self.config

        try:
            self._index_offsets = _materialize(cfg.index_offsets)
            self._invalid_vocab_mask = (
                _materialize(cfg.invalid_vocab_mask) if cfg.invalid_vocab_mask is not None else None
            )
            self._invalid_vocab_tail_mask = (
                _materialize(cfg.invalid_vocab_tail_mask) if cfg.invalid_vocab_tail_mask is not None else None
            )
            self._invalid_vocab_tail_width = cfg.invalid_vocab_tail_width
            self._seeds = _materialize(cfg.seeds)
            self._user_ids = _materialize(cfg.user_ids)
            from tt_transformers.sampling.logprobs import LogProbsCalculator  # lazy: transitively imports torch

            self._log_probs_calculator = LogProbsCalculator(cfg.mesh_device, cfg.sub_core_grids, cfg.tt_ccl)

            # Pre-compute static sub_core_grids for ttnn.sampling()
            self._sampling_sub_core_grids = (
                ttnn.num_cores_to_corerangeset_in_subcoregrids(
                    cfg.start_core, cfg.max_batch_size, cfg.sub_core_grids, row_wise=True
                )
                if cfg.sub_core_grids is not None
                else None
            )
        except BaseException as primary:
            try:
                self.release()
            except BaseException as cleanup_error:
                failures = (cleanup_error,) + tuple(getattr(cleanup_error, "cleanup_failures", ()))
                _attach_cleanup_failures(primary, failures)
            raise

        self._device_buffers_loaded = True

    def release(self) -> None:
        """Release model-owned buffers idempotently and permit rematerialization."""
        failures = []
        calculator = getattr(self, "_log_probs_calculator", None)
        if calculator is not None:
            try:
                calculator.release()
            except BaseException as error:
                failures.append(error)
            else:
                self._log_probs_calculator = None

        for name in (
            "index_offsets",
            "invalid_vocab_mask",
            "invalid_vocab_tail_mask",
            "seeds",
            "user_ids",
        ):
            specification = getattr(self.config, name, None)
            if isinstance(specification, LazyBuffer):
                try:
                    specification.release()
                except BaseException as error:
                    failures.append(error)
            if not isinstance(specification, LazyBuffer) or specification._value is None:
                setattr(self, f"_{name}", None)

        for name in ("_grammar_bitmask", "_grammar_shift"):
            tensor = getattr(self, name, None)
            if tensor is None:
                continue
            try:
                ttnn.deallocate(tensor)
            except BaseException as error:
                failures.append(error)
            else:
                setattr(self, name, None)

        self._sampling_sub_core_grids = None
        self._device_buffers_loaded = False
        if failures:
            _raise_cleanup_failures(failures)

    # -- Device grammar (vLLM structured outputs) -----------------------------

    @property
    def grammar_vocab_size(self) -> int:
        """Vocabulary size vLLM packs grammar masks for: the real, unpadded vocab."""
        return int(self.config.valid_vocab_size)

    @property
    def device_grammar_enabled(self) -> bool:
        return self._grammar_bitmask is not None

    def _num_grammar_vocab_shards(self) -> int:
        return get_vocab_num_shards(tuple(self.config.mesh_device.shape))

    def device_grammar_layout_error(self) -> str | None:
        """Why this sampler's logits layout cannot apply a grammar mask, or ``None``."""
        return grammar_layout_error(int(self.config.vocab_size), self._num_grammar_vocab_shards())

    def enable_device_grammar(self) -> None:
        """Allocate the persistent packed-mask buffer, all-allowed, before any trace capture.

        Idempotent. Raises ``ValueError`` when a vocab shard would split a mask word.
        """
        error = self.device_grammar_layout_error()
        if error is not None:
            raise ValueError(error)
        if self._grammar_bitmask is not None:
            return
        import torch  # lazy, like _resolve_sampling1d_config

        cfg = self.config
        mesh_device = cfg.mesh_device
        initial = all_allowed_grammar_bitmask(int(cfg.max_batch_size), int(cfg.vocab_size))
        bitmask = ttnn.from_torch(
            initial,
            device=mesh_device,
            dtype=ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=self._grammar_bitmask_mapper(),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        try:
            shift = ttnn.from_torch(
                torch.arange(GRAMMAR_WORD_BITS, dtype=torch.int32),
                device=mesh_device,
                dtype=ttnn.int32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
        except BaseException:
            ttnn.deallocate(bitmask)
            raise
        self._grammar_bitmask = bitmask
        self._grammar_shift = shift

    def validate_grammar_bitmask(self, grammar_bitmask):
        """Return the fixed-shape mask for a vLLM mask, or raise before any state changes."""
        cfg = self.config
        return format_grammar_bitmask(
            grammar_bitmask,
            vocab_size=self.grammar_vocab_size,
            padded_vocab_size=int(cfg.vocab_size),
            max_batch_size=int(cfg.max_batch_size),
        )

    def update_grammar_bitmask(self, grammar_bitmask) -> None:
        """Replace the whole staged mask. ``None`` stages an all-allowed mask.

        Rows past the mask's batch become all-allowed, so a row whose request
        finished keeps no stale constraint. The copy reuses the persistent
        buffer and compiles nothing, so it is safe between trace replays.
        """
        if self._grammar_bitmask is None:
            raise RuntimeError("device grammar buffers were not enabled; call enable_device_grammar() first")
        cfg = self.config
        if grammar_bitmask is None:
            formatted = all_allowed_grammar_bitmask(int(cfg.max_batch_size), int(cfg.vocab_size))
        else:
            formatted = self.validate_grammar_bitmask(grammar_bitmask)
        host = ttnn.from_torch(
            formatted,
            dtype=ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=self._grammar_bitmask_mapper(),
        )
        ttnn.copy_host_to_device_tensor(host, self._grammar_bitmask)

    def _grammar_bitmask_mapper(self):
        """Shard the 2D packed mask on its word axis exactly like the logits' vocab axis."""
        mesh_device = self.config.mesh_device
        cluster_shape = tuple(mesh_device.shape)
        dims = tuple(1 if dim == 3 or dim == -1 else dim for dim in get_vocab_shard_dims(cluster_shape))
        return ttnn.ShardTensor2dMesh(mesh_device, dims=dims, mesh_shape=cluster_shape)

    def _apply_grammar_bitmask(self, logits):
        """Return bf16 logits with every disallowed token pushed to the bf16 minimum.

        Out of place: a traced decode body keeps its logits for every tail, so the
        caller's tensor must not change.
        """
        bitmask, shift = self._grammar_bitmask, self._grammar_shift
        if bitmask is None or shift is None:
            raise RuntimeError("device grammar buffers were not enabled before sampling")
        cfg = self.config
        rows = int(cfg.max_batch_size)
        local_words = int(bitmask.shape[-1])
        local_width = local_words * GRAMMAR_WORD_BITS
        if int(logits.shape[2]) != rows or int(logits.shape[-1]) != local_width:
            raise ValueError(
                "grammar mask does not cover the logits: "
                f"mask is [{rows}, {local_width}] per device, logits are {tuple(logits.shape)}"
            )
        scg = {} if cfg.sub_core_grids is None else {"sub_core_grids": cfg.sub_core_grids}

        packed = ttnn.reshape(bitmask, (rows, local_words, 1))
        shifted = ttnn.bitwise_right_shift(packed, shift, **scg)
        bits = ttnn.bitwise_and(shifted, 1, **scg)
        ttnn.deallocate(shifted)
        unpacked = ttnn.reshape(bits, (1, 1, rows, local_width))
        bits_tiled = ttnn.to_layout(unpacked, ttnn.TILE_LAYOUT)
        ttnn.deallocate(bits)
        allowed = ttnn.typecast(bits_tiled, ttnn.bfloat16, **scg)
        ttnn.deallocate(bits_tiled)
        # (allowed - 1) is 0 for an allowed token and -1 for a blocked one; scaling by the
        # bf16 maximum gives the same additive block value the invalid-vocab mask uses.
        blocked = ttnn.subtract(allowed, 1.0, **scg)
        ttnn.deallocate(allowed)
        additive = ttnn.multiply(blocked, _BF16_MAX, **scg)
        ttnn.deallocate(blocked)

        x_bf16 = logits if logits.dtype == ttnn.bfloat16 else ttnn.typecast(logits, ttnn.bfloat16, **scg)
        masked = ttnn.add(x_bf16, additive, **scg)
        ttnn.deallocate(additive)
        if x_bf16 is not logits:
            ttnn.deallocate(x_bf16)
        return masked

    # -- Forward methods ------------------------------------------------------

    def decode_forward(
        self,
        logits: ttnn.Tensor,
        *,
        k: ttnn.Tensor | None = None,
        p: ttnn.Tensor | None = None,
        temp: ttnn.Tensor | None = None,
        seeds: ttnn.Tensor | None = None,
        tt_out_tok: ttnn.Tensor | None = None,
        enable_log_probs: bool | list[bool] = False,
        log_prob_logits: ttnn.Tensor | None = None,
        apply_grammar: bool = False,
    ):
        """Sample tokens from logits.

        Args:
            logits: Input logits tensor (sharded across devices)
            k, p, temp: Per-call sampling parameters. All None + allow_force_argmax → argmax path.
                All provided → top-k sampling path.
            seeds: Optional per-call seed override. If None, uses config seeds buffer.
            tt_out_tok: Optional output tensor to write results to.
            enable_log_probs: Per-call logprobs toggle (bool, or per-user list of bool — if any
                user is enabled the whole batch computes logprobs). Refreshed every call, so no
                mutable logprobs state is stored on the module. Only the top-k path emits logprobs
                (sampled-token logprob); the argmax path never does (see ``_sample_argmax``). The
                calculator returns ``None`` on 1×2 even when enabled.
            log_prob_logits: Logits the logprobs are taken from when they differ from the
                sampled ones. A caller that applies penalties to a copy of the logits passes
                the unpenalised logits here, since logprobs describe the model's distribution
                before any logits processor. Defaults to ``logits``.
            apply_grammar: Block the tokens the staged grammar mask disallows (see
                ``update_grammar_bitmask``) before selection. Requires
                ``enable_device_grammar``; cannot be combined with logprobs.

        Returns:
            (token_ids, log_probs_or_none)
        """
        # Route: argmax or top-k. Checked before any device work.
        use_argmax = k is None and p is None and temp is None
        if use_argmax and not self.config.allow_force_argmax:
            raise ValueError("k/p/temp are all None but allow_force_argmax is False")
        if not use_argmax and (k is None or p is None or temp is None):
            raise ValueError("k, p, temp must all be provided, or all be None (for argmax)")
        if apply_grammar:
            if self._grammar_bitmask is None:
                raise RuntimeError("apply_grammar=True requires enable_device_grammar() first")
            log_probs_requested = (
                any(enable_log_probs) if isinstance(enable_log_probs, (list, tuple)) else bool(enable_log_probs)
            )
            if log_probs_requested:
                raise ValueError("device grammar sampling does not support logprobs")

        self.load_device_buffers()
        # Per-call logprobs mode — refreshed each forward from the arg, never persisted on the
        # module (TTTv2 principle: no mutable sampling state). Mirrors main's reset_params path.
        self._log_probs_calculator.set_log_probs_mode(enable_log_probs)

        if not apply_grammar:
            return self._select(logits, use_argmax, k, p, temp, seeds, tt_out_tok, log_prob_logits)
        masked = self._apply_grammar_bitmask(logits)
        try:
            return self._select(masked, use_argmax, k, p, temp, seeds, tt_out_tok, log_prob_logits)
        finally:
            ttnn.deallocate(masked)

    def _select(self, logits, use_argmax, k, p, temp, seeds, tt_out_tok, log_prob_logits):
        if use_argmax:
            return self._sample_argmax(logits, tt_out_tok)
        tokens, log_probs = self._sample_topk(logits, k, p, temp, seeds, tt_out_tok, log_prob_logits)
        # The calculator reuses its output buffer. Runtime outputs are owned
        # by the caller and are released after warmup, readback, or trace cleanup.
        if log_probs is not None:
            log_probs = ttnn.clone(log_probs)
        return tokens, log_probs

    def forward(self, logits, **kwargs):
        """Dispatcher."""
        return self.decode_forward(logits, **kwargs)

    # -- Argmax path (port of the argmax branch of TTSampling.forward) --------

    def _sample_argmax(self, logits, tt_out_tok):
        slice_valid_vocab = self._can_slice_valid_vocab_for_argmax()
        if not slice_valid_vocab:
            logits = self._mask_invalid_vocab_logits(logits)
        logits = self._pre_argmax_gather(logits)
        if slice_valid_vocab:
            logits = self._slice_valid_vocab_for_argmax(logits)
        x_untilized = self._untilize_for_argmax(logits)
        tt_out_tok = ttnn.argmax(
            x_untilized,
            dim=-1,
            output_tensor=tt_out_tok,
            keepdim=False,
        )
        # Argmax path never emits logprobs (main's contract: force-argmax is disabled whenever
        # logprobs are requested). Return None unconditionally — do not call the calculator.
        return tt_out_tok, None

    def _untilize_for_argmax(self, logits):
        """Untilize a vocabulary row in bounded chunks while preserving its exact width.

        A single ttnn.untilize needs a static circular-buffer region proportional to the
        row width; past roughly 150K elements it clashes with the model's resident L1
        buffers at compile. Cut the row into tile-aligned chunks, untilize each, and
        concat — freeing each tiled chunk as soon as its row-major copy exists so peak
        memory holds about one full-vocab buffer less. Port of tt-metal #55343, including
        its acceptance of an uneven trailing chunk. Narrow rows stay a single program, so
        the common case is unchanged."""
        num_chunks = _untilize_chunk_count(logits.shape[-1])
        if num_chunks == 1:
            return ttnn.untilize(logits, use_multicore=True)
        chunks = ttnn.split(logits, _untilize_chunk_width(logits.shape[-1], num_chunks), dim=3)
        untilized_chunks = []
        for chunk in chunks:
            untilized_chunks.append(ttnn.untilize(chunk, use_multicore=True))
            chunk.deallocate()
        x_untilized = ttnn.concat(untilized_chunks, dim=3)
        for chunk in untilized_chunks:
            ttnn.deallocate(chunk)
        return x_untilized

    def _get_argmax_all_gather_config(self, cluster_axis):
        """Clamp the tuned all-gather config to what the actual submesh supports.

        Port of main's ``_get_force_argmax_all_gather_config`` (#44246): bound num_links to the
        links available on the submesh, and force Linear topology below 8 devices (Ring routing
        like D0→D12 only wraps cleanly on T3K-class 8-device groups).
        """
        cfg = self.config
        num_links = cfg.num_argmax_gather_links
        if hasattr(cfg.tt_ccl, "get_num_links"):
            num_links = min(num_links, cfg.tt_ccl.get_num_links(cluster_axis))
        topology = cfg.ag_topology
        if cfg.mesh_device.get_num_devices() < 8:
            topology = ttnn.Topology.Linear
        return max(1, num_links), topology

    def _argmax_all_gather(self, logits):
        """Multi-device: all-gather logits before argmax.

        On ring-capable meshes (e.g. T3K 1×8) use Ring topology with no barrier semaphore to match the
        model's logits gather and avoid trace-capture issues seen with some barrier-based configurations.
        For other meshes, fall back to the clamped Linear+barrier path.
        """
        cfg = self.config
        cluster_axis = None if 1 in cfg.mesh_device.shape else 1
        num_links, topology = self._get_argmax_all_gather_config(cluster_axis)
        kwargs = {}
        if cluster_axis is not None:
            kwargs["cluster_axis"] = cluster_axis
        return ttnn.experimental.all_gather_async(
            logits,
            persistent_output_buffer=None,
            dim=3,
            multi_device_global_semaphore=cfg.tt_ccl.get_and_cycle_ag_semaphore_handles(cluster_axis),
            num_links=num_links,
            memory_config=logits.memory_config(),
            topology=topology,
            barrier_semaphore=cfg.tt_ccl.get_and_cycle_barrier_semaphore_handle(cluster_axis),
            chunks_per_sync=cfg.argmax_chunks_per_sync,
            num_workers_per_link=cfg.argmax_num_workers_per_link,
            num_buffers_per_channel=2,
            **kwargs,
        )

    @staticmethod
    def _argmax_noop(logits):
        """Single-device: no gather needed."""
        return logits

    # -- Top-k memory strategies (bound at init, no if-else in forward) -------

    def _topk_memory_sharded_roundtrip(self, topk_values, topk_indices_int32):
        """Non-DRAM sampling_memory_config: round-trip through sharded memory."""
        cfg = self.config
        topk_values_sharded = ttnn.to_memory_config(
            topk_values, memory_config=cfg.sampling_memory_config, dtype=ttnn.bfloat16
        )
        topk_values = ttnn.to_memory_config(topk_values_sharded, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(topk_values_sharded)
        topk_indices_int32 = ttnn.to_memory_config(topk_indices_int32, cfg.sampling_memory_config)
        return topk_values, topk_indices_int32

    @staticmethod
    def _topk_memory_noop(topk_values, topk_indices_int32):
        """DRAM memory config: no extra round-trip needed."""
        return topk_values, topk_indices_int32

    # -- Top-k sampling (port of the top-k branch of TTSampling.forward) ------

    def _sample_topk(self, logits, k, p, temp, seeds, tt_out_tok, log_prob_logits=None):
        cfg = self.config

        x_bf16 = ttnn.typecast(logits, dtype=ttnn.bfloat16, sub_core_grids=cfg.sub_core_grids)
        x_bf16 = self._mask_invalid_vocab_logits(x_bf16)

        # Strategy-dispatched top-k
        topk_values, topk_indices = self._topk(x_bf16)

        # Convert indices to int32
        topk_indices_int32 = ttnn.typecast(topk_indices, dtype=ttnn.int32, sub_core_grids=cfg.sub_core_grids)

        topk_values, topk_indices_int32 = self._prepare_topk_memory(topk_values, topk_indices_int32)

        # Add device offsets for global vocabulary indices
        index_offsets, sliced_offsets = self._slice_user_rows(
            self._index_offsets, int(topk_indices_int32.shape[2]), cfg.sampling_memory_config
        )
        topk_global_indices = ttnn.add(
            index_offsets,
            topk_indices_int32,
            dtype=ttnn.int32,
            memory_config=cfg.sampling_memory_config,
            sub_core_grids=cfg.sub_core_grids,
        )
        ttnn.deallocate(topk_indices_int32)
        if sliced_offsets:
            ttnn.deallocate(index_offsets)

        # Use distinct names so we can free the interleaved intermediate after untilize
        topk_global_indices_interleaved = ttnn.to_memory_config(topk_global_indices, ttnn.DRAM_MEMORY_CONFIG)

        # Greedy tie-break on the TILE-domain candidates, before seeding: its int32 reduce
        # runs on the SFPU, and SFPU work between manual_seed and the draw can perturb it.
        greedy_col = _greedy_column(k, int(topk_values.shape[2]), sub_core_grids=cfg.sub_core_grids)
        tiebroken_values = _adjust_values_for_tiebreak(
            topk_values, topk_global_indices_interleaved, greedy_col, sub_core_grids=cfg.sub_core_grids
        )
        ttnn.deallocate(greedy_col)
        ttnn.deallocate(topk_values)
        topk_values = tiebroken_values

        topk_global_indices = ttnn.untilize(
            topk_global_indices_interleaved, use_multicore=True, sub_core_grids=cfg.sub_core_grids
        )
        ttnn.deallocate(topk_global_indices_interleaved)

        # Seed the RNG
        seeds_tensor = seeds if seeds is not None else self._seeds
        ttnn.manual_seed(
            seeds=seeds_tensor,
            user_ids=self._user_ids,
            sub_core_grids=self._sampling_sub_core_grids,
        )

        # Sample
        tt_out_tok = ttnn.sampling(
            topk_values,
            topk_global_indices,
            k=k,
            p=p,
            temp=temp,
            sub_core_grids=self._sampling_sub_core_grids,
            output_tensor=tt_out_tok,
        )

        ttnn.deallocate(topk_values)
        ttnn.deallocate(topk_global_indices)

        # Logprobs (old path: single sampled-token logprob). Gated on enable_log_probs so the
        # disabled case incurs zero extra ops. The calculator itself returns None unless
        # num_devices ∈ {1, 8, 32}.
        if self._log_probs_calculator.enable_log_probs:
            # The calculator normalises over every column it is given, so it takes logits
            # masked to the real vocabulary: padded columns would otherwise join the sum.
            if log_prob_logits is None:
                calculator_logits = x_bf16
            else:
                calculator_logits = self._mask_invalid_vocab_logits(
                    ttnn.typecast(log_prob_logits, dtype=ttnn.bfloat16, sub_core_grids=cfg.sub_core_grids)
                )
            # No explicit deallocate: with bf16 logits and an unpadded vocabulary the
            # typecast and mask may return the caller's logits, which a traced decode
            # body retains for its tails.
            log_probs = self._log_probs_calculator.calculate_log_probs(calculator_logits, tt_out_tok)
        else:
            log_probs = None
        return tt_out_tok, log_probs

    def _mask_invalid_vocab_logits(self, logits):
        if self._invalid_vocab_tail_mask is not None:
            return self._mask_invalid_vocab_tail_logits(logits)
        if self._invalid_vocab_mask is None:
            return logits
        return ttnn.add(
            logits,
            self._invalid_vocab_mask,
            memory_config=logits.memory_config(),
            sub_core_grids=self.config.sub_core_grids,
        )

    def _mask_invalid_vocab_tail_logits(self, logits):
        cfg = self.config
        tail_width = self._invalid_vocab_tail_width
        local_width = logits.shape[-1]
        valid_width = local_width - tail_width
        if tail_width <= 0 or valid_width < 0:
            return self._mask_invalid_vocab_logits_fallback(logits)
        if valid_width == 0:
            return ttnn.add(
                logits,
                self._invalid_vocab_tail_mask,
                memory_config=logits.memory_config(),
                sub_core_grids=cfg.sub_core_grids,
            )

        valid_logits = ttnn.slice(
            logits,
            [0, 0, 0, 0],
            [logits.shape[0], logits.shape[1], logits.shape[2], valid_width],
            memory_config=logits.memory_config(),
            sub_core_grids=cfg.sub_core_grids,
        )
        tail_logits = ttnn.slice(
            logits,
            [0, 0, 0, valid_width],
            [logits.shape[0], logits.shape[1], logits.shape[2], local_width],
            memory_config=logits.memory_config(),
            sub_core_grids=cfg.sub_core_grids,
        )
        masked_tail_logits = ttnn.add(
            tail_logits,
            self._invalid_vocab_tail_mask,
            memory_config=logits.memory_config(),
            sub_core_grids=cfg.sub_core_grids,
        )
        masked_logits = ttnn.concat(
            [valid_logits, masked_tail_logits],
            dim=3,
            memory_config=logits.memory_config(),
            sub_core_grids=cfg.sub_core_grids,
        )
        ttnn.deallocate(valid_logits)
        ttnn.deallocate(tail_logits)
        ttnn.deallocate(masked_tail_logits)
        return masked_logits

    def _mask_invalid_vocab_logits_fallback(self, logits):
        if self._invalid_vocab_mask is None:
            return logits
        return ttnn.add(
            logits,
            self._invalid_vocab_mask,
            memory_config=logits.memory_config(),
            sub_core_grids=self.config.sub_core_grids,
        )

    def _can_slice_valid_vocab_for_argmax(self):
        cfg = self.config
        return cfg.valid_vocab_size < cfg.vocab_size and cfg.valid_vocab_size % ttnn.TILE_SIZE == 0

    def _slice_valid_vocab_for_argmax(self, logits):
        cfg = self.config
        if not self._can_slice_valid_vocab_for_argmax() or logits.shape[-1] != cfg.vocab_size:
            return logits
        return ttnn.slice(
            logits,
            [0, 0, 0, 0],
            [logits.shape[0], logits.shape[1], logits.shape[2], cfg.valid_vocab_size],
            memory_config=logits.memory_config(),
            sub_core_grids=cfg.sub_core_grids,
        )

    def _slice_user_rows(self, tensor, active_batch, memory_config):
        if int(tensor.shape[2]) == active_batch:
            return tensor, False
        return (
            ttnn.slice(
                tensor,
                [0, 0, 0, 0],
                [tensor.shape[0], tensor.shape[1], active_batch, tensor.shape[3]],
                memory_config=memory_config,
                sub_core_grids=self.config.sub_core_grids,
            ),
            True,
        )

    # -- Top-k strategies (bound at init, no if-else in forward) --------------

    def _topk_single_device(self, x_bf16):
        """Split the vocab into ``_num_vocab_splits`` tile-aligned chunks that each
        fit ttnn.topk, run top-k per chunk, and concat. The split count is adaptive
        (tt-metal #53167): two chunks for vocabs up to 128K, four for wider ones so
        no chunk exceeds TOPK_MAX_WIDTH. index_offsets, built for the same count in
        _resolve_sampling1d_config, restores the global vocab positions downstream."""
        cfg = self.config
        x_list = ttnn.split(x_bf16, x_bf16.shape[-1] // self._num_vocab_splits, dim=3)

        values_parts = []
        indices_parts = []
        for i in range(len(x_list)):
            vals, idxs = ttnn.topk(
                x_list[i],
                k=cfg.max_top_k,
                dim=-1,
                sub_core_grids=cfg.sub_core_grid_topk,
            )
            values_parts.append(vals)
            indices_parts.append(idxs)
            x_list[i].deallocate()

        gathered_values = ttnn.concat(values_parts, dim=3)
        gathered_indices = ttnn.concat(indices_parts, dim=3)

        for v, i in zip(values_parts, indices_parts):
            ttnn.deallocate(v)
            ttnn.deallocate(i)

        return gathered_values, gathered_indices

    def _topk_multi_device(self, x_bf16):
        """Local topk → all_gather across devices. Port of tt_sampling.py:372-421."""
        cfg = self.config
        cluster_shape = cfg.mesh_device.shape

        # Pad the per-device shard up to the next power of 2 so ttnn.topk hits its fast path.
        # Padded entries get -inf so they are never selected. Mirrors the padding in TTSampling.forward.
        if cfg.pad_to_power_of_2 and not _is_power_of_2(x_bf16.shape[-1]):
            padded_width = _upper_power_of_2(x_bf16.shape[-1])
            x_bf16 = ttnn.pad(
                x_bf16,
                [(0, 0), (0, 0), (0, 0), (0, padded_width - x_bf16.shape[-1])],
                value=-sys.float_info.max,
                sub_core_grids=cfg.sub_core_grids,
            )

        topk_values, topk_indices = ttnn.topk(
            x_bf16,
            k=cfg.max_top_k,
            dim=-1,
            sub_core_grids=cfg.sub_core_grid_topk,
        )

        # For 1D meshes use cluster_axis=None
        sampling_cluster_axis = None if 1 in cluster_shape else 0

        # Gather values
        gathered_values = self._perform_all_gather(
            topk_values,
            dim=3,
            cluster_axis=sampling_cluster_axis,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            num_links=cfg.num_gather_links,
            buffer_key="SAMPLING_VALUES",
        )
        ttnn.deallocate(topk_values)

        # Gather indices
        gathered_indices = self._perform_all_gather(
            topk_indices,
            dim=3,
            cluster_axis=sampling_cluster_axis,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            num_links=cfg.num_gather_links,
            buffer_key="SAMPLING_INDICES",
        )
        ttnn.deallocate(topk_indices)

        return gathered_values, gathered_indices

    # -- CCL helper -----------------------------------------------------------

    def _perform_all_gather(self, tensor, dim, cluster_axis, memory_config, num_links, buffer_key=None):
        """Flexible all-gather: prefer line_all_gather if available, else ttnn.all_gather.

        Port of TTSampling._perform_all_gather.
        """
        if callable(self._line_all_gather):
            kwargs = {
                "dim": dim,
                "cluster_axis": cluster_axis,
                "memory_config": memory_config,
                "num_links": num_links,
            }
            if self._line_all_gather_supports_buffer_key and buffer_key is not None:
                kwargs["buffer_key"] = buffer_key
            return self._line_all_gather(tensor, **kwargs)

        return ttnn.all_gather(
            tensor,
            dim=dim,
            num_links=num_links,
            memory_config=memory_config,
            cluster_axis=cluster_axis,
            topology=ttnn.Topology.Linear,
        )

    # -- (Backward compat) Model args factory ----------------------------------


# ---------------------------------------------------------------------------
# Config resolution
# ---------------------------------------------------------------------------


def _resolve_sampling1d_config(config: Sampling1DConfig) -> Sampling1DConfig:
    """Fill None fields with topology-aware defaults."""
    import torch

    to_set: dict = {}

    # Phase 1: Device and CCL
    mesh_device = config.mesh_device or compatibility_default_device(
        ttnn, owner="modules.sampling._resolve_sampling1d_config"
    )
    to_set["mesh_device"] = mesh_device

    cluster_shape = mesh_device.shape
    num_devices = mesh_device.get_num_devices()
    multi_step_reduction = list(cluster_shape) == [1, 1]

    if num_devices > 1 and config.tt_ccl is None:
        to_set["tt_ccl"] = get_tt_ccl(mesh_device)

    # Phase 2: Scalar config defaults
    valid_vocab_size = config.valid_vocab_size if config.valid_vocab_size is not None else config.vocab_size
    if valid_vocab_size > config.vocab_size:
        raise ValueError(f"valid_vocab_size ({valid_vocab_size}) must be <= vocab_size ({config.vocab_size})")
    to_set["valid_vocab_size"] = valid_vocab_size
    if config.start_core is None:
        to_set["start_core"] = ttnn.CoreCoord(0, 0)
    if config.sampling_memory_config is None:
        to_set["sampling_memory_config"] = ttnn.DRAM_MEMORY_CONFIG
    if config.num_argmax_gather_links is None:
        to_set["num_argmax_gather_links"] = config.num_gather_links
    if config.ag_topology is None:
        to_set["ag_topology"] = ttnn.Topology.Linear

    # Phase 3: Buffer specs
    B = config.max_batch_size
    K = config.max_top_k
    V = config.vocab_size
    replicate_mapper = ttnn.ShardTensor2dMesh(mesh_device, dims=(None, None), mesh_shape=cluster_shape)

    # num_devices_in_mesh for index computation. On a 1×1 mesh the "devices" are
    # the same-device top-k chunks; their count is the adaptive vocab split
    # (tt-metal #53167), which _topk_single_device and index_offsets must agree on.
    if multi_step_reduction:
        num_devices_in_mesh = _num_single_device_vocab_splits(V)
        if num_devices_in_mesh is None:
            raise ValueError(
                f"padded vocab_size={V} cannot be cut into tile-aligned single-device "
                f"top-k chunks of at most {TOPK_MAX_WIDTH}"
            )
    else:
        num_devices_in_mesh = max(cluster_shape[0], cluster_shape[1])
    per_device_vocab = V // num_devices_in_mesh

    def _resolve_buf(field_val, defaults, source_factory):
        if field_val is None:
            return LazyBuffer(source=source_factory(), **defaults)
        if isinstance(field_val, ttnn.Tensor):
            return field_val
        return resolve_lazy_buffer(field_val, **defaults)

    # index_offsets: [1, 1, B, K * num_devices_in_mesh]
    def _make_index_offsets():
        offsets = torch.ones(1, 1, B, K * num_devices_in_mesh, dtype=torch.int64)
        for device_id in range(num_devices_in_mesh):
            offsets[:, :, :, device_id * K : (device_id + 1) * K] = device_id * per_device_vocab
        return offsets

    idx_defaults = dict(
        dtype=ttnn.int32,
        layout=ttnn.TILE_LAYOUT,
        device=mesh_device,
        mesh_mapper=replicate_mapper,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    to_set["index_offsets"] = _resolve_buf(config.index_offsets, idx_defaults, _make_index_offsets)

    vocab_shard_dims = get_vocab_shard_dims(cluster_shape)
    invalid_vocab_defaults = dict(
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh_device,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, dims=vocab_shard_dims, mesh_shape=cluster_shape),
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    invalid_vocab_tail_mask = build_tail_invalid_vocab_mask(
        valid_vocab_size,
        V,
        B,
        cluster_shape,
        tile_size=ttnn.TILE_SIZE,
    )
    if config.invalid_vocab_mask is None and (
        invalid_vocab_tail_mask is not None or config.invalid_vocab_tail_mask is not None
    ):
        to_set["invalid_vocab_tail_width"] = (
            invalid_vocab_tail_mask.tail_width
            if invalid_vocab_tail_mask is not None
            else config.invalid_vocab_tail_width
        )
        to_set["invalid_vocab_tail_mask"] = _resolve_buf(
            config.invalid_vocab_tail_mask,
            invalid_vocab_defaults,
            lambda: invalid_vocab_tail_mask.mask,
        )
    else:
        invalid_vocab_mask = build_invalid_vocab_mask(valid_vocab_size, V, B)
        if invalid_vocab_mask is not None or config.invalid_vocab_mask is not None:
            to_set["invalid_vocab_mask"] = _resolve_buf(
                config.invalid_vocab_mask,
                invalid_vocab_defaults,
                lambda: invalid_vocab_mask,
            )

    # seeds and user_ids: [B], uint32, ROW_MAJOR
    seed_defaults = dict(
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    to_set["seeds"] = _resolve_buf(
        config.seeds, seed_defaults, lambda: torch.arange(B, dtype=torch.int64).to(torch.int32)
    )
    to_set["user_ids"] = _resolve_buf(
        config.user_ids, seed_defaults, lambda: torch.arange(B, dtype=torch.int64).to(torch.int32)
    )

    resolved = replace(config, **to_set)
    assert resolved.is_resolved(), "Config not fully resolved after _resolve_sampling1d_config"
    return resolved


# -- Helper functions -------------------------------------------------------


def _materialize(buf):
    """Materialize a buffer field: ttnn.Tensor passthrough, LazyBuffer → get_device_buffer()."""
    if isinstance(buf, ttnn.Tensor):
        return buf
    return buf.get_device_buffer()


def _attach_cleanup_failures(primary, failures):
    if not failures:
        return
    previous = tuple(getattr(primary, "cleanup_failures", ()))
    primary.cleanup_failures = previous + tuple(failures)
    add_note = getattr(primary, "add_note", None)
    if callable(add_note):
        add_note(f"cleanup also encountered {len(failures)} failure(s)")


def _raise_cleanup_failures(failures):
    primary = failures[0]
    if len(failures) > 1:
        previous = tuple(getattr(primary, "cleanup_failures", ()))
        primary.cleanup_failures = previous + tuple(failures[1:])
        add_note = getattr(primary, "add_note", None)
        if callable(add_note):
            add_note(f"cleanup also encountered {len(failures) - 1} additional failure(s)")
    raise primary
