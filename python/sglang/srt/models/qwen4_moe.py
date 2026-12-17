# SPDX-License-Identifier: Apache-2.0
"""Text inference for Qwen4-35B-A3B with KT CPU experts.

The model owns routing, hyper-connections and PLE. KT owns both expert paths
and their same-layer reduction. All dense weights are BF16 in both releases.
"""

import torch
import torch.nn.functional as F
from torch import nn

from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.layers.moe.quant_method_registry import is_wrapped_method
from sglang.srt.layers.moe.topk import TopK, TopKOutputFormat
from sglang.srt.layers.qwen4_ple import Qwen4PLE, Qwen4RMSNorm
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.models.qwen3_5 import Qwen3_5GatedDeltaNet
from sglang.srt.server_args import get_global_server_args


def _validate_config(config, args):
    text = config.text_config
    quant = getattr(config, "quantization_config", None) or {}
    if quant and (
        quant.get("quant_method") != "fp8"
        or quant.get("weight_block_size") != [128, 128]
    ):
        raise ValueError("Qwen4 supports BF16 or the official block-FP8 checkpoint")
    method = "FP8" if quant else "BF16"
    if not args.kt_weight_path or args.kt_method != method:
        raise ValueError(f"Qwen4 requires --kt-weight-path and --kt-method {method}")
    if (
        args.kt_num_gpu_experts != 0
        or args.kt_gpu_experts_ratio is not None
        or args.kt_gpu_prefill_token_threshold
        or args.kt_enable_dynamic_expert_update
        or args.kt_max_deferred_experts_per_token
    ):
        raise ValueError(
            "Qwen4 requires --kt-num-gpu-experts 0 and same-layer CPU routing"
        )
    pools = args.kt_threadpool_count
    if not pools or pools < 1 or not args.kt_cpuinfer or args.kt_cpuinfer < pools:
        raise ValueError("Qwen4 requires --kt-cpuinfer >= --kt-threadpool-count >= 1")
    if text.moe_intermediate_size % pools:
        raise ValueError("--kt-threadpool-count must divide the expert width")
    if method == "FP8" and pools not in (1, 2, 4):
        raise ValueError("Qwen4 FP8 requires --kt-threadpool-count 1, 2 or 4")
    if (
        args.tp_size != 1
        or args.pp_size != 1
        or torch.get_default_dtype() != torch.bfloat16
    ):
        raise ValueError("Qwen4 requires TP=PP=1 and BF16 activations")
    if args.kv_cache_dtype not in ("auto", "bf16", "bfloat16"):
        raise ValueError("Qwen4 requires BF16 KV cache")
    if args.get_attention_backends() != ("triton", "triton") or args.page_size != 64:
        raise ValueError("Qwen4 requires --attention-backend triton --page-size 64")
    if not args.max_total_tokens or not args.max_running_requests:
        raise ValueError("Set --max-total-tokens and --max-running-requests for Qwen4")
    if not args.disable_radix_cache or args.mamba_scheduler_strategy != "no_buffer":
        raise ValueError(
            "Qwen4 requires --disable-radix-cache --mamba-scheduler-strategy no_buffer"
        )
    if (
        args.speculative_algorithm
        or args.enable_piecewise_cuda_graph
        or args.enable_mixed_chunk
    ):
        raise ValueError("Qwen4 supports regular prefill and decode only")
    if not args.disable_cuda_graph and not args.disable_cuda_graph_padding:
        raise ValueError("Qwen4 decode graphs require --disable-cuda-graph-padding")
    if (
        text.indexer_compress_ratio,
        text.indexer_n_heads,
        text.indexer_kv_heads,
        text.indexer_head_dim,
        text.indexer_budget,
        text.ngram_size,
        text.ple_layer_ids,
        text.output_gate_type,
    ) != (4, 4, 1, 128, 2048, 3, [2], "sigmoid"):
        raise ValueError("Unsupported Qwen4 QSA, PLE or GDN configuration")
    return method == "FP8"


class Qwen4HyperConnection(nn.Module):
    def __init__(self, config, final=False):
        super().__init__()
        self.groups = config.hc_count
        width = config.hidden_size * self.groups
        self.hc_norm = Qwen4RMSNorm(width, config.rms_norm_eps, self.groups)
        self.input_mix_weight_down = nn.Linear(width, config.hc_lowrank, bias=False)
        self.input_mix_weight_up = nn.Linear(config.hc_lowrank, width, bias=False)
        self.block_inject_weight = (
            None if final else nn.Linear(width, self.groups, bias=False)
        )

    def forward(self, residual):
        x = self.hc_norm(residual)
        low = F.silu(self.input_mix_weight_down(x).float() / self.groups)
        mix = self.input_mix_weight_up(low.to(x.dtype)).float().sigmoid()
        hidden = (mix * x.float()).unflatten(1, (self.groups, -1)).mean(1)
        inject = (
            self.block_inject_weight(x)
            if self.block_inject_weight is not None
            else None
        )
        return hidden.to(x.dtype), inject

    def combine(self, residual, y, inject):
        weight = 2 * (inject.float() / self.groups).sigmoid()
        streams = residual.float().unflatten(1, (self.groups, -1))
        return (
            (streams + weight.unsqueeze(-1) * y.float().unsqueeze(1))
            .flatten(1)
            .to(y.dtype)
        )


def _rotate(x, rope):
    # For text the three M-RoPE positions agree. Rotate only the first 64
    # features of both the attention heads and the smaller index heads.
    cos, sin = rope
    width = cos.shape[-1]
    a, b = x[..., :width].float(), x[..., width : 2 * width].float()
    return torch.cat(
        (a * cos - b * sin, b * cos + a * sin, x[..., 2 * width :]), -1
    ).bfloat16()


class Qwen4Indexer(nn.Module):
    def __init__(self, config, slots):
        super().__init__()
        self.dim = config.indexer_head_dim
        self.heads = config.indexer_n_heads
        self.index_qk_proj = nn.Linear(
            config.hidden_size, (self.heads + 1) * self.dim, bias=False
        )
        self.q_layernorm = Qwen4RMSNorm(self.dim, config.rms_norm_eps)
        self.k_layernorm = Qwen4RMSNorm(self.dim, config.rms_norm_eps)
        self.register_buffer(
            "history", torch.zeros(slots, 3, self.dim), persistent=False
        )

    def forward(self, x, meta, rope, group_rope):
        qk = self.index_qk_proj(x).view(-1, self.heads + 1, self.dim)
        q, k = qk[:, :-1], qk[:, -1]
        history = meta.with_history(k, self.history)
        # Pool *raw* keys before normalization. Only group-closing rows are
        # stored by the backend, even if a group crosses a chunk boundary.
        pooled = (history(3).float() + history(2) + history(1) + k) / 4
        q = self.q_layernorm(q, round_output=False)
        k = self.k_layernorm(pooled.to(x.dtype).unsqueeze(1), round_output=False)
        return _rotate(q, rope), _rotate(k, group_rope).squeeze(1)


class Qwen4Attention(nn.Module):
    def __init__(self, config, layer_id, slots):
        super().__init__()
        hidden, dim = config.hidden_size, config.head_dim
        self.heads = config.num_attention_heads
        self.kv_heads = config.num_key_value_heads
        self.q_proj = nn.Linear(hidden, 2 * self.heads * dim, bias=False)
        self.k_proj = nn.Linear(hidden, self.kv_heads * dim, bias=False)
        self.v_proj = nn.Linear(hidden, self.kv_heads * dim, bias=False)
        self.o_proj = nn.Linear(self.heads * dim, hidden, bias=False)
        self.q_norm = Qwen4RMSNorm(dim, config.rms_norm_eps)
        self.k_norm = Qwen4RMSNorm(dim, config.rms_norm_eps)
        self.indexer = Qwen4Indexer(config, slots)
        self.attn = RadixAttention(self.heads, dim, dim**-0.5, self.kv_heads, layer_id)

    def forward(self, x, batch, meta, rope, group_rope):
        q, gate = self.q_proj(x).view(x.shape[0], self.heads, -1).chunk(2, dim=-1)
        k = self.k_proj(x).view(x.shape[0], self.kv_heads, -1)
        q = _rotate(self.q_norm(q), rope)
        k = _rotate(self.k_norm(k), rope)
        index_q, index_k = self.indexer(x, meta, rope, group_rope)
        out = self.attn(
            q, k, self.v_proj(x), batch, index_q=index_q, index_k=index_k, meta=meta
        )
        return self.o_proj(out * gate.flatten(1).sigmoid())


class Qwen4DecoderLayer(nn.Module):
    def __init__(self, config, layer_id, slots, fp8):
        super().__init__()
        from kt_kernel.qwen4_moe import Qwen4Experts

        self.ple = (
            Qwen4PLE(config, slots, fp8)
            if layer_id + 1 in config.ple_layer_ids
            else None
        )
        self.attn_hyper_connection = Qwen4HyperConnection(config)
        self.mlp_hyper_connection = Qwen4HyperConnection(config)
        if layer_id in config.linear_layer_ids:
            self.linear_attn = Qwen3_5GatedDeltaNet(config, layer_id)
            # The GDN output gate changes. Its convolution still uses SiLU.
            self.linear_attn.norm.activation = config.output_gate_type
            self.self_attn = None
        else:
            self.self_attn = Qwen4Attention(config, layer_id, slots)
        self.router = nn.Linear(config.hidden_size, config.num_experts, bias=False)
        self.topk = TopK(
            top_k=config.num_experts_per_tok,
            layer_id=layer_id,
            renormalize=True,
            output_format=TopKOutputFormat.STANDARD,
        )
        # The CPU wrapper loads routed weights from --kt-weight-path. No
        # quantized GPU expert weights or FP8 dense projections are needed.
        experts = FusedMoE(
            num_experts=config.num_experts,
            hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size,
            layer_id=layer_id,
            top_k=config.num_experts_per_tok,
            prefix=f"model.layers.{layer_id}.mlp.experts",
        )
        if (
            not is_wrapped_method(experts.quant_method, "kt_ep")
            or experts.quant_method.num_gpu_experts
        ):
            raise RuntimeError("Qwen4 requires KT with all routed experts on CPU")
        self.mlp = Qwen4Experts(
            experts, config.hidden_size, config.shared_expert_intermediate_size
        )

    def forward(self, residual, ids, batch, meta, rope, group_rope):
        if self.ple is not None:
            residual = residual + self.ple(residual, ids, meta)
        x, inject = self.attn_hyper_connection(residual)
        if self.self_attn is None:
            y = self.linear_attn(x, batch)
        else:
            y = self.self_attn(x, batch, meta, rope, group_rope)
        residual = self.attn_hyper_connection.combine(residual, y, inject)
        x, inject = self.mlp_hyper_connection(residual)
        routes = self.topk(x, self.router(x))
        y = self.mlp(x, routes)
        return self.mlp_hyper_connection.combine(residual, y, inject)


class Qwen4MoeForConditionalGeneration(nn.Module):
    def __init__(self, config, quant_config=None, prefix=""):
        super().__init__()
        args = get_global_server_args()
        fp8 = _validate_config(config, args)
        # Register the existing plugin only when constructing this KT model.
        from sglang.srt.layers.moe import kt_ep_wrapper  # noqa: F401

        self.config = config
        text = config.text_config
        self.num_slots = args.max_running_requests
        self.embed_tokens = VocabParallelEmbedding(text.vocab_size, text.hidden_size)
        self.layers = nn.ModuleList(
            Qwen4DecoderLayer(text, i, self.num_slots * 2, fp8)
            for i in range(text.num_hidden_layers)
        )
        self.hyper_connection_mixer = Qwen4HyperConnection(text, final=True)
        self.lm_head = ParallelLMHead(text.vocab_size, text.hidden_size)
        self.logits_processor = LogitsProcessor(text)
        dim = int(text.head_dim * text.partial_rotary_factor)
        freq = 1 / text.rope_theta ** (
            torch.arange(0, dim, 2, dtype=torch.float32) / dim
        )
        self.register_buffer("inv_freq", freq, persistent=False)

    def get_input_embeddings(self):
        return self.embed_tokens

    def _rope(self, positions):
        angles = positions[:, None, None].float() * self.inv_freq
        return angles.cos(), angles.sin()

    @torch.no_grad()
    def forward(self, input_ids, positions, forward_batch, input_embeds=None):
        from sglang.srt.layers.attention.qwen4_qsa_backend import Qwen4Batch

        if input_embeds is not None:
            raise ValueError("Qwen4 PLE requires text token IDs")
        meta = Qwen4Batch(forward_batch, self.num_slots)
        rope = self._rope(meta.positions)
        group_rope = self._rope(meta.positions // 4 * 4)
        x = self.embed_tokens(input_ids).repeat(1, self.config.text_config.hc_count)
        for layer in self.layers:
            x = layer(x, input_ids, forward_batch, meta, rope, group_rope)
        hidden, _ = self.hyper_connection_mixer(x)
        return self.logits_processor(input_ids, hidden, self.lm_head, forward_batch)

    def load_weights(self, weights):
        params = {k: p for k, p in self.named_parameters() if ".mlp.experts." not in k}
        ple = self.layers[1].ple.ple_embedding
        params.update(
            (f"layers.1.ple.ple_embedding.{name}", buf)
            for name, buf in ple.state_dict().items()
        )
        for name, weight in weights:
            if name.startswith(("model.visual.", "mtp.")) or ".mlp.experts." in name:
                continue
            if ".ple_embedding.ngram_embedding." in name:
                ple.load_table(name.split(".ngram_embedding.", 1)[1], weight)
                continue
            name = name.removeprefix("model.language_model.").replace(
                ".mlp.gate.", ".router."
            )
            # TP=1: all QKV/GDN tensors already have their full local layout.
            default_weight_loader(params.pop(name), weight)
        if params:
            raise ValueError(f"Missing Qwen4 weights: {list(params)[:5]}")
        ple.check_table()


EntryClass = Qwen4MoeForConditionalGeneration
