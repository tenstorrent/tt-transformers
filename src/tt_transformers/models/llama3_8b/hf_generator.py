# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Hugging Face generation and loading for the TTTv2 Llama-3.1-8B path."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field, replace
from pathlib import Path

import torch
import ttnn
from loguru import logger
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from tt_transformers.cache_environment import (
    environment_flag,
    environment_int,
    environment_value,
    hf_model_name,
    offline_mode,
    report_model_preflight,
    resolve_model_cache,
)
from tt_transformers.device_utils import cleanup_object_graph, get_device_name
from tt_transformers.llm_runtime.config import PagedKVCacheConfig, TraceConfig, WarmupConfig, fit_paged_kv_num_blocks
from tt_transformers.llm_runtime.tensor_resources import attach_cleanup_failures
from tt_transformers.models.llama3_8b.model import Llama31_8BPagedAttentionConfig
from tt_transformers.models.llama3_executor import Llama3Executor, Llama3ExecutorConfig
from tt_transformers.tensor_utils import nearest_multiple, single_threaded_torch

DEFAULT_HF_MODEL = "meta-llama/Llama-3.1-8B-Instruct"
DEFAULT_HF_REVISION = "0e9e39f249a16976918f6564b8830bc894c89659"


def _resolve_hf_revision(hf_model: str, hf_revision: str | None) -> str | None:
    """Pin the default checkpoint without applying its revision to custom IDs."""

    if hf_revision is not None:
        return hf_revision
    return DEFAULT_HF_REVISION if hf_model == DEFAULT_HF_MODEL else None


@dataclass(frozen=True)
class RopeScaling:
    rope_type: str
    factor: float
    original_max_position_embeddings: int
    low_freq_factor: float
    high_freq_factor: float


def llama3_rope_scaling(rope_parameters: dict) -> RopeScaling:
    rope_type = rope_parameters["rope_type"]
    if rope_type != "llama3":
        raise ValueError(f"Unsupported RoPE scaling type for Llama-3.1-8B TTTv2 path: {rope_type}")

    return RopeScaling(
        rope_type=rope_type,
        factor=rope_parameters["factor"],
        original_max_position_embeddings=rope_parameters["original_max_position_embeddings"],
        low_freq_factor=rope_parameters["low_freq_factor"],
        high_freq_factor=rope_parameters["high_freq_factor"],
    )


def _permute_to_meta_format(cos: torch.Tensor, sin: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    cos = cos[:, : cos.shape[1] // 2]
    cos = torch.stack((cos, cos), dim=-1).flatten(-2)

    sin = sin[:, : sin.shape[1] // 2]
    sin = torch.stack((sin, sin), dim=-1).flatten(-2)

    return cos.unsqueeze(0).unsqueeze(0), sin.unsqueeze(0).unsqueeze(0)


def _gather_cos_sin(position_ids: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    position_id_expanded = position_ids.unsqueeze(1).expand(-1, cos.shape[-1])
    cos = cos.gather(0, position_id_expanded)
    sin = sin.gather(0, position_id_expanded)
    cos = torch.stack([cos, cos], dim=-1).flatten(-2).unsqueeze(0).unsqueeze(0)
    sin = torch.stack([sin, sin], dim=-1).flatten(-2).unsqueeze(0).unsqueeze(0)
    return cos, sin


def _llama3_scaled_inv_freq(freqs: torch.Tensor, scaling: RopeScaling) -> torch.Tensor:
    low_freq_wavelen = scaling.original_max_position_embeddings / scaling.low_freq_factor
    high_freq_wavelen = scaling.original_max_position_embeddings / scaling.high_freq_factor
    new_freqs = []
    for freq in freqs:
        wavelen = 2 * math.pi / freq
        if wavelen < high_freq_wavelen:
            new_freqs.append(freq)
        elif wavelen > low_freq_wavelen:
            new_freqs.append(freq / scaling.factor)
        else:
            smooth = (scaling.original_max_position_embeddings / wavelen - scaling.low_freq_factor) / (
                scaling.high_freq_factor - scaling.low_freq_factor
            )
            new_freqs.append((1 - smooth) * freq / scaling.factor + smooth * freq)
    return torch.tensor(new_freqs, dtype=freqs.dtype, device=freqs.device)


def compute_gather_cos_sin(
    dhead: int, end: int, theta: float, rope_scaling: RopeScaling
) -> tuple[torch.Tensor, torch.Tensor]:
    seq_len = end // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, dhead, 2).float() / dhead))

    if rope_scaling.rope_type != "llama3":
        raise ValueError(f"Unsupported RoPE scaling type for Llama-3.1-8B TTTv2 path: {rope_scaling.rope_type}")
    inv_freq = _llama3_scaled_inv_freq(inv_freq, rope_scaling)

    t = torch.arange(seq_len * 2.0)
    freqs = torch.outer(t, inv_freq).float()
    with single_threaded_torch():
        cos, sin = torch.cos(freqs), torch.sin(freqs)
    return _gather_cos_sin(torch.arange(seq_len), cos, sin)


def should_pad_sampling_logits_to_power_of_2(padded_vocab_size: int, sampling_splits: int) -> bool:
    if sampling_splits < 1:
        raise ValueError(f"sampling_splits must be >= 1, got {sampling_splits}")
    per_device_vocab = padded_vocab_size // sampling_splits
    return per_device_vocab > 0 and (per_device_vocab & (per_device_vocab - 1)) != 0


def resolve_hf_model_id(hf_model: str | None = None) -> str:
    return hf_model or environment_value("HF_MODEL") or DEFAULT_HF_MODEL


def _replace_keys(state_dict, replacements):
    output = {}
    for key, value in state_dict.items():
        new_key = key
        for pattern, repl in replacements:
            new_key = re.sub(pattern, repl, new_key)
        output[new_key] = value
    return output


def _standardize_hf_keys(state_dict):
    key_meta = "lm_head.weight"
    key_hf = "model.embed_tokens.weight"
    if key_meta not in state_dict and key_hf in state_dict:
        state_dict[key_meta] = state_dict[key_hf]
        del state_dict[key_hf]
    return state_dict


def _split_hf_keys(loaded_weights, n_heads=None, n_kv_heads=None):
    converted_weights = {}
    for key, tensor in loaded_weights.items():
        if "qkv_proj" in key:
            q_key = key.replace("qkv_proj", "q_proj")
            k_key = key.replace("qkv_proj", "k_proj")
            v_key = key.replace("qkv_proj", "v_proj")
            if n_heads is not None and n_kv_heads is not None and n_heads != n_kv_heads:
                head_dim = tensor.shape[0] // (n_heads + 2 * n_kv_heads)
                q_size = n_heads * head_dim
                kv_size = n_kv_heads * head_dim
                q_tensor = tensor[:q_size]
                k_tensor = tensor[q_size : q_size + kv_size]
                v_tensor = tensor[q_size + kv_size : q_size + 2 * kv_size]
            else:
                q_tensor, k_tensor, v_tensor = torch.split(tensor, tensor.shape[0] // 3, dim=0)
            converted_weights[q_key] = q_tensor
            converted_weights[k_key] = k_tensor
            converted_weights[v_key] = v_tensor
        elif "gate_up_proj" in key:
            gate_key = key.replace("gate_up_proj", "gate_proj")
            up_key = key.replace("gate_up_proj", "up_proj")
            gate_tensor, up_tensor = torch.split(tensor, tensor.shape[0] // 2, dim=0)
            converted_weights[gate_key] = gate_tensor
            converted_weights[up_key] = up_tensor
        else:
            converted_weights[key] = tensor
    return converted_weights


def _reverse_permute(tensor, n_heads, dim1, dim2):
    return tensor.view(n_heads, 2, dim1 // n_heads // 2, dim2).transpose(1, 2).reshape(dim1, dim2)


def _reverse_permute_1d(tensor):
    dim = tensor.shape[-1]
    assert dim % 2 == 0, "Last dimension must be even"
    reals = tensor[..., : dim // 2]
    imags = tensor[..., dim // 2 :]
    return torch.stack((reals, imags), dim=-1).flatten(start_dim=len(tensor.shape) - 1)


def _convert_hf_qkv_to_meta_format(loaded_weights, head_dim):
    converted_weights = {}
    for key, tensor in loaded_weights.items():
        if "q_proj.weight" in key or "k_proj.weight" in key:
            n_heads = tensor.shape[0] // head_dim
            converted_weights[key] = _reverse_permute(tensor, n_heads, tensor.shape[0], tensor.shape[1])
        elif "q_proj.bias" in key or "k_proj.bias" in key:
            n_heads = tensor.shape[0] // head_dim
            converted_weights[key] = _reverse_permute(tensor, n_heads, tensor.shape[0], 1).squeeze(-1)
        elif "q_norm.weight" in key or "k_norm.weight" in key:
            converted_weights[key] = _reverse_permute_1d(tensor)
        else:
            converted_weights[key] = tensor
    return converted_weights


def _map_hf_to_meta_keys(loaded_weights):
    replacements = [
        ("^emb.weight", "weight"),
        ("model.", ""),
        ("embed_tokens", "tok_embeddings"),
        ("lm_head", "output"),
        ("input_layernorm", "attention_norm"),
        ("post_attention_layernorm", "ffn_norm"),
        ("self_attn", "attention"),
        ("mlp", "feed_forward"),
        ("gate_proj", "w1"),
        ("down_proj", "w2"),
        ("up_proj", "w3"),
        ("q_proj", "wq"),
        ("k_proj", "wk"),
        ("v_proj", "wv"),
        ("o_proj", "wo"),
        ("q_norm", "q_norm"),
        ("k_norm", "k_norm"),
    ]
    return _replace_keys(loaded_weights, replacements)


def convert_hf_state_dict_to_meta(state_dict, *, head_dim: int, n_heads: int, n_kv_heads: int):
    state_dict = _split_hf_keys(state_dict, n_heads, n_kv_heads)
    state_dict = _convert_hf_qkv_to_meta_format(state_dict, head_dim)
    return _map_hf_to_meta_keys(state_dict)


def load_tokenizer(
    hf_model: str,
    *,
    hf_revision: str | None = None,
    trust_remote_code: bool = False,
):
    hf_revision = _resolve_hf_revision(hf_model, hf_revision)
    tokenizer = AutoTokenizer.from_pretrained(
        hf_model,
        revision=hf_revision,
        local_files_only=offline_mode(),
        trust_remote_code=trust_remote_code,
    )
    if not hasattr(tokenizer, "stop_tokens") or tokenizer.stop_tokens is None:
        tokenizer.stop_tokens = [tokenizer.eos_token_id]
    return tokenizer


@dataclass(frozen=True)
class Llama3GenerationConfig:
    """Text-generation defaults for the Llama 3.1-8B product model."""

    max_decode_tokens: int = 128
    temperature: float = 0.0
    top_k: int = 32
    top_p: float = 0.08
    stop_token_ids: tuple[int, ...] = ()


@dataclass(frozen=True)
class Llama3RuntimeConfig:
    """Executor/runtime metadata kept outside the tensor graph config."""

    model_name: str
    model_cache_path: Path
    max_prefill_chunk_size: int
    max_context_len: int
    max_seq_len: int
    trace_prefill_supported_seq_lens: tuple[int, ...] = (128, 1024)
    supports_batched_prefill: bool = True
    max_prefill_batch_size: int = 32
    disable_batched_prefill: bool = False
    batched_prefill_batched_extract: bool = True

    def can_enable_trace(self, prefill_seq_len, num_cached_tokens=0):
        return (
            num_cached_tokens == 0
            and prefill_seq_len in self.trace_prefill_supported_seq_lens
            and prefill_seq_len <= self.max_prefill_chunk_size
        )


def _chat_template_ids(encoded):
    if hasattr(encoded, "keys") and "input_ids" in encoded:
        encoded = encoded["input_ids"]
    if hasattr(encoded, "ids"):
        return list(encoded.ids)
    if hasattr(encoded, "tolist"):
        encoded = encoded.tolist()
    if isinstance(encoded, (list, tuple)) and len(encoded) == 1 and isinstance(encoded[0], (list, tuple)):
        encoded = encoded[0]
    return list(encoded)


def _encode_prompt_with_chat_template(tokenizer, prompt_text, system_prompt_text=None):
    chat = []
    if isinstance(prompt_text, str):
        if system_prompt_text:
            chat.append({"role": "system", "content": system_prompt_text})
        if prompt_text:
            chat.append({"role": "user", "content": prompt_text})
        encoded = tokenizer.apply_chat_template(chat, add_generation_prompt=True, tokenize=True)
    else:
        encoded = tokenizer.apply_chat_template(prompt_text, add_generation_prompt=True, tokenize=True)
    return _chat_template_ids(encoded)


def encode_prompt(tokenizer, prompt_text, system_prompt_text=None, *, instruct=True):
    if instruct:
        try:
            return _encode_prompt_with_chat_template(tokenizer, prompt_text, system_prompt_text)
        except ValueError as exc:
            logger.warning(f"Failed to encode chat prompt, falling back to base encoding: {exc}")
    return tokenizer.encode(prompt_text, add_special_tokens=False)


@dataclass
class Llama3ForCausalLM:
    """Usable Llama 3.1-8B model product: tokenizer plus TT tensor model.

    The tokenizer interface is intentionally documented rather than enforced
    through a Protocol for now. The object must provide encode/decode behavior,
    EOS/stop token IDs, and chat-template application for instruct models.
    """

    model: object
    tokenizer: object
    runtime_config: Llama3RuntimeConfig
    instruct: bool
    generation_config: Llama3GenerationConfig = field(default_factory=Llama3GenerationConfig)
    executor: object | None = field(default=None, repr=False)

    def __post_init__(self):
        self.model.model_args = self.runtime_config
        if not self.generation_config.stop_token_ids:
            stop_tokens = tuple(getattr(self.tokenizer, "stop_tokens", []) or [])
            self.generation_config = Llama3GenerationConfig(
                max_decode_tokens=self.generation_config.max_decode_tokens,
                temperature=self.generation_config.temperature,
                top_k=self.generation_config.top_k,
                top_p=self.generation_config.top_p,
                stop_token_ids=stop_tokens,
            )

    @property
    def model_name(self):
        return self.runtime_config.model_name

    @property
    def model_cache_path(self):
        return self.runtime_config.model_cache_path

    @property
    def max_seq_len(self):
        return self.model.config.max_seq_len

    @property
    def max_context_len(self):
        return self.runtime_config.max_context_len

    def encode_prompt(self, prompt_text, system_prompt_text=None, instruct=None):
        use_instruct = self.instruct if instruct is None else instruct
        return encode_prompt(self.tokenizer, prompt_text, system_prompt_text, instruct=use_instruct)

    def encode_chat(self, messages):
        return self.encode_prompt(messages, instruct=True)

    def generate(self, input_ids, attention_mask=None, **kwargs):
        """Generate CPU token IDs using the model's internally owned executor."""
        from tt_transformers.models.hf_generation import generate

        return generate(self, input_ids, attention_mask=attention_mask, **kwargs)

    def cleanup(self):
        """Release execution and model resources while leaving the supplied mesh open."""
        from tt_transformers.models.hf_generation import cleanup

        return cleanup(self)


def load_converted_state_dict(
    hf_model: str,
    *,
    hf_revision: str | None = None,
    head_dim: int,
    n_heads: int,
    n_kv_heads: int,
    n_layers: int,
    trust_remote_code: bool = False,
):
    hf_revision = _resolve_hf_revision(hf_model, hf_revision)
    model = AutoModelForCausalLM.from_pretrained(
        hf_model,
        revision=hf_revision,
        torch_dtype="auto",
        trust_remote_code=trust_remote_code,
        local_files_only=offline_mode(),
    )
    state_dict = model.state_dict()
    state_dict = _standardize_hf_keys(state_dict)
    state_dict = convert_hf_state_dict_to_meta(
        state_dict,
        head_dim=head_dim,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
    )
    for key in list(state_dict.keys()):
        if "layers." in key:
            layer_num = int(key.split("layers.")[1].split(".")[0])
            if layer_num >= n_layers:
                state_dict.pop(key)
    return state_dict


def _model_cache_path(hf_model: str, mesh_device, *, hf_revision: str | None = None, dtype=None) -> Path:
    device_name = get_device_name(mesh_device)
    resolution = resolve_model_cache(
        hf_model_id=hf_model,
        hf_revision=hf_revision,
        topology=device_name,
        append_topology_to_tt_cache_path=True,
        create_mode="explicit_only",
        permission_fallback=True,
        mesh_device=mesh_device,
        dtype=dtype,
    )
    if resolution.fallback_from is not None:
        logger.warning(
            f"Configured TT cache is not writable at {resolution.fallback_from}; "
            f"using job-local tensor cache {resolution.path}"
        )
    if dtype is not None:
        report_model_preflight(
            hf_model_id=hf_model,
            hf_revision=hf_revision,
            cache_path=resolution.path,
            topology=device_name,
            mesh_device=mesh_device,
            dtype=dtype,
            cache_resolution=resolution,
        )
    return resolution.path


def _max_prefill_chunk_size(mesh_device) -> int:
    override = environment_int("MAX_PREFILL_CHUNK_SIZE")
    if override is not None:
        return int(override) * 1024
    return {
        "N150": 4,
        "N300": 64,
        "N150x4": 4,
        "T3K": 128,
        "P100": 32,
        "P150": 64,
        "P300": 4,
        "P150x4": 128,
    }[get_device_name(mesh_device)] * 1024


def _trace_prefill_supported_seq_lens(
    device_name: str, max_prefill_chunk_size: int, max_seq_len: int
) -> tuple[int, ...]:
    supported_seq_lens_by_device = {
        "N150": (128, 1024),
        "P100": (128, 1024),
        "P150": (128, 1024),
        "P300": (128, 1024),
        "P150x4": (128, 1024),
        "N300": (128, 1024, 2048, 4096, 8192),
        "N150x4": (128, 1024, 2048, 4096, 8192),
        "T3K": (128, 1024, 2048, 4096, 8192),
    }
    supported_seq_lens = supported_seq_lens_by_device[device_name]
    return tuple(seq_len for seq_len in supported_seq_lens if seq_len <= min(max_prefill_chunk_size, max_seq_len))


def _disable_batched_prefill(mesh_device) -> bool:
    """Resolve the model/SKU half of the sequential-prefill policy."""

    return get_device_name(mesh_device) in {"P150", "P300", "P150x4", "P150x8"} or bool(
        environment_flag("DISABLE_BATCHED_PREFILL")
    )


def _weight_cache_path(model_cache_path: Path, *, instruct: bool, dtype):
    if instruct:
        return (
            model_cache_path
            / {
                ttnn.bfloat16: "tensor_cache_instruct_bf16",
                ttnn.bfloat8_b: "tensor_cache_instruct_bfp8",
            }[dtype]
        )
    return model_cache_path / {ttnn.bfloat16: "tensor_cache_bf16", ttnn.bfloat8_b: "tensor_cache_bfp8"}[dtype]


def _load_model(
    mesh_device,
    *,
    hf_model: str | None = None,
    hf_revision: str | None = None,
    instruct: bool | None = None,
    max_batch_size: int,
    max_seq_len: int,
    optimizations="performance",
    n_layers: int | None = None,
    dtype=ttnn.bfloat8_b,
    paged_attention_config=None,
    converted_state_dict: dict[str, torch.Tensor] | None = None,
):
    """Build a product-level TTTv2 Llama-3.1-8B model from an HF checkpoint."""
    from tt_transformers.models.llama3_8b.model import Llama3Transformer1D, build_llama3_transformer_1d_config

    hf_model = resolve_hf_model_id(hf_model)
    hf_revision = _resolve_hf_revision(hf_model, hf_revision)
    if instruct is None:
        instruct = "Instruct" in hf_model_name(hf_model)

    hf_config = AutoConfig.from_pretrained(
        hf_model,
        revision=hf_revision,
        local_files_only=offline_mode(),
    )
    text_config = hf_config.to_dict()
    model_name = hf_model_name(hf_model)
    tokenizer = load_tokenizer(hf_model, hf_revision=hf_revision)
    num_hidden_layers = n_layers if n_layers is not None else text_config["num_hidden_layers"]

    rope_cos, rope_sin = compute_gather_cos_sin(
        dhead=text_config["hidden_size"] // text_config["num_attention_heads"],
        end=2 * max_seq_len,
        theta=text_config["rope_parameters"]["rope_theta"],
        rope_scaling=llama3_rope_scaling(text_config["rope_parameters"]),
    )
    model_cache_path = _model_cache_path(hf_model, mesh_device, hf_revision=hf_revision, dtype=dtype)

    model_config = build_llama3_transformer_1d_config(
        mesh_device=mesh_device,
        instruct=instruct,
        max_batch_size=max_batch_size,
        max_seq_len=max_seq_len,
        model_name=model_name,
        dim=text_config["hidden_size"],
        n_heads=text_config["num_attention_heads"],
        n_kv_heads=text_config["num_key_value_heads"],
        n_layers=num_hidden_layers,
        head_dim=text_config["hidden_size"] // text_config["num_attention_heads"],
        hidden_dim=text_config["intermediate_size"],
        vocab_size=text_config["vocab_size"],
        norm_eps=text_config["rms_norm_eps"],
        padded_vocab_size=nearest_multiple(text_config["vocab_size"], ttnn.TILE_SIZE * mesh_device.get_num_devices()),
        rope_cos=rope_cos,
        rope_sin=rope_sin,
        model_cache_path=model_cache_path,
        state_dict=(
            converted_state_dict
            if converted_state_dict is not None
            else load_converted_state_dict(
                hf_model,
                hf_revision=hf_revision,
                head_dim=text_config["hidden_size"] // text_config["num_attention_heads"],
                n_heads=text_config["num_attention_heads"],
                n_kv_heads=text_config["num_key_value_heads"],
                n_layers=num_hidden_layers,
            )
        ),
        optimizations=optimizations,
        weight_cache_path=_weight_cache_path(model_cache_path, instruct=instruct, dtype=dtype),
        dtype=dtype,
        paged_attention_config=paged_attention_config,
        pad_logits_to_power_of_2=list(mesh_device.shape) != [1, 1]
        and should_pad_sampling_logits_to_power_of_2(
            nearest_multiple(text_config["vocab_size"], ttnn.TILE_SIZE * mesh_device.get_num_devices()),
            mesh_device.get_num_devices() if list(mesh_device.shape) != [1, 1] else 2,
        ),
    )
    max_prefill_chunk_size = _max_prefill_chunk_size(mesh_device)
    trace_prefill_supported_seq_lens = _trace_prefill_supported_seq_lens(
        get_device_name(mesh_device),
        max_prefill_chunk_size,
        max_seq_len,
    )
    runtime_config = Llama3RuntimeConfig(
        model_name=model_name,
        model_cache_path=model_cache_path,
        max_prefill_chunk_size=max_prefill_chunk_size,
        max_context_len=text_config["max_position_embeddings"],
        max_seq_len=max_seq_len,
        trace_prefill_supported_seq_lens=trace_prefill_supported_seq_lens,
        # TTTv1 disables batched prefill for Llama-3.1-8B on every supported
        # BlackHole SKU because BH prefill reductions are batch-variant. The
        # executor independently disables it for device sampling so serving
        # also has finite program/trace coverage on every architecture.
        disable_batched_prefill=_disable_batched_prefill(mesh_device),
        batched_prefill_batched_extract=not environment_flag("DISABLE_BATCHED_EXTRACT"),
    )
    model = Llama3Transformer1D(model_config)
    try:
        llm = Llama3ForCausalLM(
            model=model,
            tokenizer=tokenizer,
            runtime_config=runtime_config,
            instruct=instruct,
        )
        llm._hf_model_config = hf_config
        return llm
    except BaseException as primary:
        try:
            cleanup_object_graph(model)
        except BaseException as error:
            attach_cleanup_failures(primary, (error,))
        raise


def build_llama3_executor(llm: Llama3ForCausalLM, config: Llama3ExecutorConfig) -> Llama3Executor:
    """Build one executor around an already-loaded Llama 3.1-8B adapter."""

    return Llama3Executor(llm.model, llm.runtime_config, config)


def from_pretrained(
    mesh_device,
    *,
    hf_model: str | None = None,
    hf_revision: str | None = None,
    instruct: bool | None = None,
    max_batch_size: int,
    max_seq_len: int,
    optimizations="performance",
    n_layers: int | None = None,
    dtype=ttnn.bfloat8_b,
    paged_attention_config=None,
    converted_state_dict: dict[str, torch.Tensor] | None = None,
    executor_config: Llama3ExecutorConfig | None = None,
):
    """Load a text model with one executor ready for ``generate()``.

    Inputs and generated IDs are CPU PyTorch tensors. The supplied mesh remains
    caller-owned. By default execution is eager with host token selection; pass
    the existing ``Llama3ExecutorConfig`` for explicit trace/sampling policy.
    """
    if executor_config is not None and not isinstance(executor_config, Llama3ExecutorConfig):
        raise TypeError("executor_config must be a Llama3ExecutorConfig")
    for name, value in (("max_batch_size", max_batch_size), ("max_seq_len", max_seq_len)):
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if paged_attention_config is None:
        block_size = executor_config.paged_kv_cache.block_size if executor_config is not None else 32
        max_num_blocks = (
            executor_config.paged_kv_cache.max_num_blocks
            if executor_config is not None
            else fit_paged_kv_num_blocks(
                ((max_seq_len + block_size - 1) // block_size) * max_batch_size,
                max_seq_len=max_seq_len,
                block_size=block_size,
            )
        )
        paged_attention_config = Llama31_8BPagedAttentionConfig(block_size=block_size, max_num_blocks=max_num_blocks)
    if executor_config is not None:
        kv_config = executor_config.paged_kv_cache
        if (kv_config.block_size, kv_config.max_num_blocks) != (
            paged_attention_config.block_size,
            paged_attention_config.max_num_blocks,
        ):
            raise ValueError("paged_attention_config must match executor_config.paged_kv_cache geometry")
        if kv_config.num_blocks is None:
            executor_config = replace(
                executor_config,
                paged_kv_cache=replace(kv_config, num_blocks=kv_config.max_num_blocks),
            )
    hf_model = resolve_hf_model_id(hf_model)
    hf_revision = _resolve_hf_revision(hf_model, hf_revision)
    llm = _load_model(
        mesh_device,
        hf_model=hf_model,
        hf_revision=hf_revision,
        instruct=instruct,
        max_batch_size=max_batch_size,
        max_seq_len=max_seq_len,
        optimizations=optimizations,
        n_layers=n_layers,
        dtype=dtype,
        paged_attention_config=paged_attention_config,
        converted_state_dict=converted_state_dict,
    )
    try:
        if executor_config is None:
            executor_config = Llama3ExecutorConfig(
                trace=TraceConfig(mode="none"),
                warmup=WarmupConfig(),
                paged_kv_cache=PagedKVCacheConfig(
                    block_size=paged_attention_config.block_size,
                    max_num_blocks=paged_attention_config.max_num_blocks,
                    num_blocks=paged_attention_config.max_num_blocks,
                    dtype=llm.model.layers[0].attention.config.kv_cache_dtype,
                ),
                device_sampling_enabled=False,
            )
        llm.executor = build_llama3_executor(llm, executor_config)
        try:
            llm._hf_generation_config = GenerationConfig.from_pretrained(
                hf_model,
                revision=hf_revision,
                local_files_only=offline_mode(),
            )
        except OSError:
            # Reuse the config already loaded with the weights. Older checkpoints
            # can store generation defaults (including EOS) in config.json.
            hf_config = getattr(llm, "_hf_model_config", None)
            llm._hf_generation_config = GenerationConfig.from_model_config(hf_config) if hf_config is not None else None
        return llm
    except BaseException as primary:
        try:
            llm.cleanup()
        except BaseException as error:
            attach_cleanup_failures(primary, (error,))
        raise
