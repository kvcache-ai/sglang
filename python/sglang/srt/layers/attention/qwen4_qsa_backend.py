# SPDX-License-Identifier: Apache-2.0
"""Qwen4 sparse attention over the regular hybrid pool.

Follow FreeToken's QSA semantics (FlashML-org/FreeToken, kernel/triton/qsa):
score only complete groups, break ties by logical position, retain the causal
tail. The selected rows feed SGLang's existing paged GQA kernel.
"""

import torch
import triton
import triton.language as tl

from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
from sglang.srt.layers.attention.triton_ops.decode_attention import decode_attention_fwd


class Qwen4Batch:
    """Packed request boundaries shared by PLE and the QSA indexers.

    Built inside forward, so graph replay reads the current input buffers.
    No new request fields or scheduler-managed state.
    """

    def __init__(self, batch, num_slots):
        positions = batch.positions
        self.positions = positions
        self.max_blocks = None
        self.rows = torch.arange(positions.numel(), device=positions.device)
        if batch.forward_mode.is_decode():
            self.lane = self.starts = self.rows
            self.ends = self.rows + 1
            # Graph warmup uses page zero and repeated request IDs. Give each
            # synthetic lane a separate state slot outside the live pool.
            self.slots = torch.where(
                batch.out_cache_loc == 0,
                num_slots + self.rows,
                batch.req_pool_indices.long(),
            )
        else:
            # Only prefill may narrow the score matrix using CPU lengths.
            # A captured decode must work for any subsequent sequence length.
            if batch.seq_lens_cpu is not None:
                self.max_blocks = int(batch.seq_lens_cpu.max()) // 4
            self.starts = batch.extend_start_loc.long()
            self.ends = self.starts + batch.extend_seq_lens
            self.lane = torch.searchsorted(self.ends, self.rows, right=True)
            self.slots = batch.req_pool_indices.long()
        self.fresh = positions[self.starts] == 0
        self.requests = batch.req_pool_indices[self.lane]
        self.start = self.starts[self.lane]

    def with_history(self, x, state, fill=0):
        """Return a delayed-row reader and commit each request's last H rows."""
        h = state.shape[1]
        old = state.index_select(0, self.slots)
        old.masked_fill_(self.fresh.view(-1, *([1] * (old.ndim - 1))), fill)
        data = torch.cat((x, old.flatten(0, 1)))
        # Negative local offsets read the previous chunk of *this* request.
        base = x.shape[0] + (self.rows[: self.slots.numel()] + 1) * h
        tail = self.ends[:, None] - torch.arange(h, 0, -1, device=x.device)
        local = tail - self.starts[:, None]
        tail = torch.where(local < 0, base[:, None] + local, tail)
        state.index_copy_(0, self.slots, data[tail])

        def read(delay):
            src = self.rows - delay
            local = src - self.start
            return data[torch.where(local < 0, base[self.lane] + local, src)]

        return read


@triton.jit
def _store_groups(K, Pos, Loc, Cache, D: tl.constexpr):
    t = tl.program_id(0)
    if tl.load(Pos + t) % 4 == 3:
        row = tl.load(Loc + t).to(tl.int64) // 4
        d = tl.arange(0, D)
        tl.store(Cache + row * D + d, tl.load(K + t * D + d))


@triton.jit
def _score_groups(
    Q,
    Cache,
    Table,
    Requests,
    Pos,
    Scores,
    stride_table,
    width,
    D: tl.constexpr,
    N: tl.constexpr,
):
    t = tl.program_id(0)
    blocks = tl.program_id(1) * N + tl.arange(0, N)
    visible = (tl.load(Pos + t) + 1) // 4
    valid = (blocks < visible) & (blocks < width)
    req = tl.load(Requests + t).to(tl.int64)
    # Groups never straddle pages. Resolve the current logical-to-physical
    # mapping here, including on every replay of the same decode graph.
    loc = tl.load(Table + req * stride_table + blocks * 4, valid, other=0)
    d = tl.arange(0, D)
    k = tl.load(
        Cache + (loc.to(tl.int64) // 4)[:, None] * D + d[None, :],
        valid[:, None],
        other=0.0,
    )
    h = tl.arange(0, 16)
    q = tl.load(Q + (t * 4 + h[:, None]) * D + d[None, :], h[:, None] < 4, other=0.0)
    dots = tl.dot(k, tl.trans(q))
    score = tl.sum(tl.maximum(dots, 0.0), axis=1) * (D**-0.5)
    tl.store(
        Scores + t * width + blocks,
        tl.where(valid, score, -float("inf")),
        blocks < width,
    )


@triton.jit
def _expand_groups(
    Selected,
    Pos,
    Table,
    Requests,
    Indptr,
    Indices,
    stride_table,
    BUDGET: tl.constexpr,
    N: tl.constexpr,
):
    t = tl.program_id(0)
    j = tl.program_id(1) * N + tl.arange(0, N)
    n = tl.load(Pos + t).to(tl.int32) + 1
    begin = tl.load(Indptr + t)
    end = tl.load(Indptr + t + 1)
    valid = j < end - begin
    logical = j
    if Selected is not None:
        if n // 4 > BUDGET // 4:
            block = tl.load(Selected + t * (BUDGET // 4) + j // 4, j < BUDGET, other=0)
            logical = tl.where(j < BUDGET, block * 4 + j % 4, n // 4 * 4 + j - BUDGET)
    req = tl.load(Requests + t).to(tl.int64)
    loc = tl.load(Table + req * stride_table + logical, valid, other=0)
    tl.store(Indices + begin + j, loc, valid)


class Qwen4QSABackend(AttentionBackend):
    def __init__(self, runner):
        config = runner.model_config.hf_config.text_config
        self.table = runner.req_to_token_pool.req_to_token
        self.budget = config.indexer_budget
        self.width = (
            min(runner.max_total_num_tokens, runner.model_config.context_len) // 4
        )
        # Same physical pages as the dense KV pool, one BF16 row per four tokens.
        self.cache = {
            i: torch.zeros(
                (runner.max_total_num_tokens + runner.page_size) // 4,
                config.indexer_head_dim,
                dtype=torch.bfloat16,
                device=runner.device,
            )
            for i in config.full_attention_layer_ids
        }

    # All decode indices derive from live device
    # tensors inside the graph. HybridLinearAttnBackend handles GDN separately.
    def init_forward_metadata(self, forward_batch):
        pass

    def init_cuda_graph_state(self, max_bs, max_num_tokens):
        pass

    def init_forward_metadata_capture_cuda_graph(self, *args, **kwargs):
        pass

    def init_forward_metadata_replay_cuda_graph(self, *args, **kwargs):
        pass

    def get_cuda_graph_seq_len_fill_value(self):
        return 1

    def _select(self, index_q, cache, meta):
        width = (
            self.width if meta.max_blocks is None else min(self.width, meta.max_blocks)
        )
        k = self.budget // 4
        if width <= k:
            return None
        # Bound the temporary sort workspace for long prefills. Process at
        # most four million scores at a time, independent of context length.
        tile = max(1, (4 * 1024 * 1024) // width)
        winners = []
        for start in range(0, len(index_q), tile):
            q = index_q[start : start + tile]
            scores = torch.empty((len(q), width), dtype=torch.float32, device=q.device)
            _score_groups[(len(q), triton.cdiv(width, 64))](
                q,
                cache,
                self.table,
                meta.requests[start:],
                meta.positions[start:],
                scores,
                self.table.stride(0),
                width,
                q.shape[-1],
                64,
            )
            # Stable sorting prefers earlier groups on ties. Restore causal
            # order before passing the winners to the paged GQA kernel.
            ranked = torch.argsort(scores, descending=True, stable=True)
            winners.append(ranked[:, :k].sort().values.int())
        return torch.cat(winners) if len(winners) > 1 else winners[0]

    def _indices(self, index_q, cache, meta):
        pos = meta.positions
        rows = pos.numel()
        selected = self._select(index_q, cache, meta)
        groups = (pos + 1) // 4
        lengths = groups.clamp(max=self.budget // 4) * 4 + (pos + 1) % 4
        indptr = torch.nn.functional.pad(lengths.cumsum(0, dtype=torch.int32), (1, 0))
        indices = torch.empty(
            rows * (self.budget + 3), dtype=torch.int32, device=pos.device
        )
        _expand_groups[(rows, triton.cdiv(self.budget + 3, 128))](
            selected,
            pos,
            self.table,
            meta.requests,
            indptr,
            indices,
            self.table.stride(0),
            self.budget,
            128,
        )
        return indptr, indices

    def forward_decode(
        self,
        q,
        k,
        v,
        layer,
        forward_batch,
        save_kv_cache=True,
        *,
        index_q,
        index_k,
        meta
    ):
        pool = forward_batch.token_to_kv_pool
        loc = forward_batch.out_cache_loc
        if save_kv_cache:
            pool.set_kv_buffer(layer, loc, k, v)
        cache = self.cache[layer.layer_id]
        _store_groups[(q.shape[0],)](
            index_k, meta.positions, loc, cache, index_k.shape[-1]
        )
        indptr, indices = self._indices(index_q, cache, meta)

        # Treat each packed query as its own GQA row with an explicit causal
        # index list. Decode benefits from splits; prefill has enough rows.
        splits = 8 if forward_batch.forward_mode.is_decode() else 1
        rows, heads, dim = q.shape
        partial = torch.empty(
            (rows, heads, splits, dim), dtype=torch.float32, device=q.device
        )
        lse = torch.empty((rows, heads, splits), dtype=torch.float32, device=q.device)
        counts = torch.full((rows,), splits, dtype=torch.int32, device=q.device)
        out = torch.empty_like(q)
        decode_attention_fwd(
            q,
            *pool.get_kv_buffer(layer.layer_id),
            out,
            indptr,
            indices,
            partial,
            lse,
            counts,
            splits,
            layer.scaling,
        )
        return out.flatten(1)

    forward_extend = forward_decode
