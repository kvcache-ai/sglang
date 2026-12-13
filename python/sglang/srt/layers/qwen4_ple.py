# SPDX-License-Identifier: Apache-2.0
"""Qwen4 per-layer embedding (PLE) and grouped, zero-centred RMSNorm."""

import math
import re

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch import nn


class Qwen4RMSNorm(nn.Module):
    def __init__(self, width, eps, groups=1):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(width))
        self.eps = eps
        self.groups = groups

    def forward(self, x, *, round_output=True):
        y = x.float().unflatten(-1, (self.groups, -1))
        y = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + self.eps)
        y = y.flatten(-2) * (1 + self.weight.float())
        return y.to(x.dtype) if round_output else y


@triton.jit
def _gather_ple(Table, Ids, Out, nrows, Codebook, D: tl.constexpr):
    # Like FreeToken's PLE gather, read only selected rows over CUDA UVA.
    # Table is the address of a live pinned CPU allocation, not a CUDA tensor.
    i = tl.program_id(0)
    row = tl.load(Ids + i).to(tl.int64)
    cols = tl.arange(0, D)
    valid = (row >= 0) & (row < nrows)
    if Codebook is None:
        ptr = Table.to(tl.pointer_type(tl.bfloat16))
        data = tl.load(ptr + row * D + cols, valid, other=0.0)
    else:
        ptr = Table.to(tl.pointer_type(tl.uint8))
        codes = tl.load(ptr + row * D + cols, valid, other=0)
        data = tl.load(Codebook + codes.to(tl.int32))
    tl.store(Out + i * D + cols, data)


class Qwen4NGramEmbedding(nn.Module):
    def __init__(self, config, num_slots, fp8):
        super().__init__()
        self.eos = config.eos_token_id
        self.heads = config.heads_per_ngram
        self.parts = config.split_ngram_parts
        self.dim = config.ple_embed_dim // (2 * self.heads)
        self.fp8 = fp8
        self.loaded = set()
        self.scale = None if fp8 else 1.0
        self.table = None
        self.register_buffer("codebook", None, persistent=False)
        # Persistent checkpoint buffers are distinct from live request history.
        self.register_buffer("layer_multipliers", torch.empty(3, dtype=torch.long))
        self.register_buffer(
            "ngram_heads_offsets", torch.empty(2 * self.heads, dtype=torch.long)
        )
        self.register_buffer(
            "ngram_heads_vocab_sizes", torch.empty(2 * self.heads, dtype=torch.long)
        )
        self.register_buffer(
            "history", torch.zeros(num_slots, 2, dtype=torch.long), persistent=False
        )

    def load_table(self, name, weight):
        if name == "weight_scale" and self.fp8 and weight.numel() == 1:
            self.scale = weight.item()
            return
        match = re.fullmatch(r"shard_(\d+)\.weight", name)
        if not match or weight.ndim != 2 or weight.shape[1] != self.dim:
            raise ValueError(f"Invalid Qwen4 PLE table entry {name}")
        shard = int(match[1])
        if shard >= self.parts or shard in self.loaded:
            raise ValueError(f"Invalid or duplicate Qwen4 PLE shard {shard}")
        dtype = torch.float8_e4m3fn if self.fp8 else torch.bfloat16
        if weight.dtype != dtype:
            raise ValueError(f"Expected {dtype} PLE table, got {weight.dtype}")
        if self.table is None:
            self.table = torch.empty(
                self.parts * weight.shape[0],
                self.dim,
                dtype=dtype,
                device="cpu",
                pin_memory=True,
            )
        if weight.shape[0] * self.parts != self.table.shape[0]:
            raise ValueError("Inconsistent Qwen4 PLE shard sizes")
        self.table.view(self.parts, -1, self.dim)[shard].copy_(weight)
        self.loaded.add(shard)

    def check_table(self):
        if len(self.loaded) != self.parts or self.scale is None:
            raise ValueError("Incomplete Qwen4 PLE table or missing FP8 weight_scale")
        if (self.ngram_heads_vocab_sizes <= 0).any() or (
            self.ngram_heads_offsets < 0
        ).any():
            raise ValueError("Invalid Qwen4 n-gram vocabulary")
        if (
            self.ngram_heads_offsets + self.ngram_heads_vocab_sizes
        ).max() > self.table.shape[0]:
            raise ValueError("Qwen4 n-gram vocabulary exceeds the PLE table")

        if self.fp8:
            # One checkpoint scale for the entire table. Precompute the 256
            # scaled E4M3 values once, avoiding an SM89-only FP8 instruction.
            codes = torch.arange(256, dtype=torch.uint8, device="cpu")
            values = codes.view(torch.float8_e4m3fn).float() * self.scale
            self.codebook = values.to(self.history.device, dtype=torch.bfloat16)

    def row_ids(self, ids, meta):
        ids = ids.long()
        history = meta.with_history(ids, self.history, self.eos)
        prev = history(1)
        prev2 = torch.where(prev == self.eos, self.eos, history(2))
        a, b, c = self.layer_multipliers.unbind()
        bigram = (ids * a) ^ (prev * b)
        trigram = bigram ^ (prev2 * c)
        hashes = torch.stack((bigram, trigram), dim=1).repeat_interleave(
            self.heads, dim=1
        )
        return hashes.remainder(self.ngram_heads_vocab_sizes) + self.ngram_heads_offsets

    def forward(self, ids, meta):
        rows = self.row_ids(ids, meta)
        out = torch.empty(
            (*rows.shape, self.dim), dtype=torch.bfloat16, device=ids.device
        )
        _gather_ple[(rows.numel(),)](
            self.table.data_ptr(),
            rows,
            out,
            self.table.shape[0],
            self.codebook,
            self.dim,
            num_warps=1,
        )
        return out.flatten(1)


class Qwen4PLE(nn.Module):
    def __init__(self, config, num_slots, fp8):
        super().__init__()
        self.hidden = config.hidden_size
        self.groups = config.hc_count
        self.dilation = config.ngram_size
        width = self.hidden * self.groups
        self.ple_embedding = Qwen4NGramEmbedding(config, num_slots, fp8)
        self.key_proj = nn.Linear(config.ple_embed_dim, width, bias=False)
        self.value_proj = nn.Linear(config.ple_embed_dim, self.hidden, bias=False)
        for name in ("norm_key", "norm_query", "norm_conv"):
            setattr(self, name, Qwen4RMSNorm(width, config.rms_norm_eps, self.groups))
        self.conv1d = nn.Conv1d(
            width, width, config.ple_conv_kernel_size, groups=width, bias=False
        )
        self.register_buffer(
            "history",
            torch.zeros(
                num_slots, self.dilation * (config.ple_conv_kernel_size - 1), width
            ),
            persistent=False,
        )

    def forward(self, x, ids, meta):
        embedding = self.ple_embedding(ids, meta)
        key = self.norm_key(self.key_proj(embedding))
        query = self.norm_query(x)
        score = (key * query).view(-1, self.groups, self.hidden).sum(-1, keepdim=True)
        score = score / math.sqrt(self.hidden)
        gate = (score.sign() * score.abs().clamp_min(1e-6).sqrt()).sigmoid()
        value = (gate * self.value_proj(embedding).unsqueeze(1)).flatten(1)

        # Causal depthwise convolution with dilation equal to the n-gram size.
        current = self.norm_conv(value)
        history = meta.with_history(current, self.history)
        weights = self.conv1d.weight[:, 0].float().unbind(-1)
        conv = current.float() * weights[-1]
        for delay, weight in enumerate(reversed(weights[:-1]), start=1):
            conv.addcmul_(history(delay * self.dilation).float(), weight)
        return value + F.silu(conv.to(x.dtype))
