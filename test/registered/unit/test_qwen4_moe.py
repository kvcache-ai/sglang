# SPDX-License-Identifier: Apache-2.0
"""Qwen4 request state and sparse index contracts. No checkpoint needed."""

import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch

from sglang.srt.layers.attention.qwen4_qsa_backend import Qwen4Batch, Qwen4QSABackend
from sglang.srt.layers.qwen4_ple import Qwen4NGramEmbedding
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=15, suite="stage-b-test-small-1-gpu")


def packed(slots, positions, lengths, device="cpu"):
    lengths = torch.tensor(lengths, device=device)
    return Qwen4Batch(
        NS(
            forward_mode=NS(is_decode=lambda: False),
            positions=torch.tensor(positions, device=device),
            seq_lens_cpu=None,
            extend_start_loc=lengths.cumsum(0) - lengths,
            extend_seq_lens=lengths,
            req_pool_indices=torch.tensor(slots, device=device),
        ),
        num_slots=3,
    )


def make_embedding(fp8=False):
    config = NS(
        eos_token_id=7, heads_per_ngram=1, split_ngram_parts=2, ple_embed_dim=256
    )
    layer = Qwen4NGramEmbedding(config, num_slots=6, fp8=fp8)
    layer.layer_multipliers.copy_(torch.tensor([1, 3, 5]))
    layer.ngram_heads_vocab_sizes.fill_(11)
    layer.ngram_heads_offsets.copy_(torch.tensor([0, 11]))
    return layer


class TestQwen4(unittest.TestCase):
    @patch("torch.get_default_dtype", return_value=torch.bfloat16)
    def test_precision_and_unsupported_modes(self, _dtype):
        from sglang.srt.models.qwen4_moe import _validate_config
        from sglang.srt.server_args import ServerArgs

        text = NS(
            moe_intermediate_size=512,
            indexer_compress_ratio=4,
            indexer_n_heads=4,
            indexer_kv_heads=1,
            indexer_head_dim=128,
            indexer_budget=2048,
            ngram_size=3,
            ple_layer_ids=[2],
            output_gate_type="sigmoid",
        )
        config = NS(text_config=text)
        args = ServerArgs(
            model_path="dummy",
            kt_weight_path="weights",
            kt_method="BF16",
            kt_num_gpu_experts=0,
            kt_threadpool_count=1,
            kt_cpuinfer=16,
            attention_backend="triton",
            page_size=64,
            max_total_tokens=16384,
            max_running_requests=8,
            disable_radix_cache=True,
            mamba_scheduler_strategy="no_buffer",
            disable_cuda_graph_padding=True,
        )
        self.assertFalse(_validate_config(config, args))
        config.quantization_config = dict(
            quant_method="fp8", weight_block_size=[128, 128]
        )
        with self.assertRaisesRegex(ValueError, "--kt-method FP8"):
            _validate_config(config, args)
        args.kt_method = "FP8"
        self.assertTrue(_validate_config(config, args))
        for change in (
            dict(kt_threadpool_count=8),
            dict(kt_num_gpu_experts=1),
            dict(kt_gpu_prefill_token_threshold=128),
            dict(disable_cuda_graph_padding=False),
            dict(disable_radix_cache=False),
        ):
            with self.subTest(**change), patch.multiple(
                args, **change
            ), self.assertRaises(ValueError):
                _validate_config(config, args)

    def test_config_and_triton_dispatch_are_scoped(self):
        from sglang.srt.configs.qwen4_moe import Qwen4MoeConfig, Qwen4MoeTextConfig
        from sglang.srt.layers.attention.attention_registry import create_triton_backend

        arch = "Qwen4MoeForConditionalGeneration"
        config = Qwen4MoeConfig(
            architectures=[arch],
            text_config={
                "num_hidden_layers": 4,
                "layer_types": ["linear_attention"] * 3 + ["full_attention"],
                "rope_parameters": {"rope_theta": 10000000, "rope_type": "default"},
            },
        )
        self.assertIsInstance(config.text_config, Qwen4MoeTextConfig)
        self.assertEqual(config.text_config.full_attention_layer_ids, [3])
        self.assertEqual(config.text_config.linear_layer_ids, [0, 1, 2])
        self.assertEqual(config.text_config.rope_theta, 10000000)
        runner = NS(
            model_config=NS(is_encoder_decoder=False, hf_config=config),
            server_args=NS(enable_double_sparsity=False),
        )
        base = "sglang.srt.layers.attention"
        with patch(f"{base}.triton_backend.TritonAttnBackend") as normal, patch(
            f"{base}.qwen4_qsa_backend.Qwen4QSABackend"
        ) as sparse:
            self.assertIs(create_triton_backend(runner), sparse.return_value)
            for model_type, architecture in [
                ("qwen4_moe", "OtherForCausalLM"),
                ("qwen3_5_moe", arch),
                ("qwen3_5_moe", "Qwen3_5MoeForConditionalGeneration"),
            ]:
                runner.model_config.hf_config = NS(
                    model_type=model_type, architectures=[architecture]
                )
                self.assertIs(create_triton_backend(runner), normal.return_value)
            sparse.assert_called_once_with(runner)

    def test_packed_history_and_reuse(self):
        state = torch.full((6, 3), -1)
        meta = packed([2, 0], [0, 1, 2, 0], [3, 1])
        history = meta.with_history(torch.tensor([4, 5, 6, 7]), state)
        self.assertEqual(history(1).tolist(), [0, 4, 5, 0])
        self.assertEqual(state[0].tolist(), [0, 0, 7])
        meta = packed([0, 2], [1, 2, 3], [2, 1])
        history = meta.with_history(torch.tensor([8, 9, 10]), state)
        self.assertEqual(history(2).tolist(), [0, 7, 5])
        self.assertEqual(state[2].tolist(), [5, 6, 10])
        packed([2], [0], [1]).with_history(torch.tensor([11]), state)
        self.assertEqual(state[2].tolist(), [0, 0, 11])
        self.assertEqual(state[0].tolist(), [7, 8, 9])

    def test_eos_and_chunk_boundary(self):
        layer = make_embedding()
        rows = layer.row_ids(torch.tensor([2, 3, 7, 5, 6]), packed([1], range(5), [5]))

        def ids(a, b, c):
            return [(a ^ (3 * b)) % 11, 11 + (a ^ (3 * b) ^ (5 * c)) % 11]

        self.assertEqual(
            rows.tolist(),
            [ids(2, 7, 7), ids(3, 2, 7), ids(7, 3, 2), ids(5, 7, 7), ids(6, 5, 7)],
        )
        self.assertEqual(
            layer.row_ids(torch.tensor([1]), packed([1], [5], [1])).tolist(),
            [ids(1, 6, 5)],
        )

    def test_capture_slots_are_private(self):
        meta = Qwen4Batch(
            NS(
                forward_mode=NS(is_decode=lambda: True),
                positions=torch.zeros(3, dtype=torch.long),
                req_pool_indices=torch.zeros(3, dtype=torch.long),
                out_cache_loc=torch.zeros(3, dtype=torch.long),
            ),
            num_slots=3,
        )
        self.assertEqual(meta.slots.tolist(), [3, 4, 5])

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA UVA")
    def test_ple_table(self):
        for fp8 in (False, True):
            layer = make_embedding(fp8)
            dtype = torch.float8_e4m3fn if fp8 else torch.bfloat16
            table = (torch.arange(24 * 128).reshape(24, 128).float() % 37).to(dtype)
            layer.load_table("shard_1.weight", table[12:])
            with self.assertRaises(ValueError):
                layer.check_table()
            layer.load_table("shard_0.weight", table[:12])
            if fp8:
                with self.assertRaises(ValueError):
                    layer.check_table()
                layer.load_table(
                    "weight_scale", torch.tensor(0.25, dtype=torch.bfloat16)
                )
            layer.check_table()
            if fp8:
                codes = torch.arange(256, dtype=torch.uint8)
                expected = (codes.view(dtype).float() * layer.scale).bfloat16()
                torch.testing.assert_close(
                    layer.codebook, expected, equal_nan=True, atol=0, rtol=0
                )
            meta = packed([1], [0, 1], [2])
            ids = torch.tensor([2, 3])
            rows = layer.row_ids(ids, meta)
            expected = (table.float()[rows] * layer.scale).bfloat16().flatten(1)
            meta = packed([1], [0, 1], [2], device="cuda")
            torch.testing.assert_close(
                layer.cuda()(ids.cuda(), meta).cpu(), expected, atol=0, rtol=0
            )

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_qsa_boundary_and_graph_replay(self):
        # Reverse the physical pages so logical indices cannot double as KV slots.
        pages = torch.arange(33, 0, -1, device="cuda")
        table = (
            (pages[:, None] * 64 + torch.arange(64, device="cuda")).int().reshape(1, -1)
        )
        config = NS(
            indexer_budget=2048, indexer_head_dim=128, full_attention_layer_ids=[3]
        )
        backend = Qwen4QSABackend(
            NS(
                model_config=NS(hf_config=NS(text_config=config), context_len=2112),
                req_to_token_pool=NS(req_to_token=table),
                max_total_num_tokens=2112,
                page_size=64,
                device="cuda",
            )
        )
        cache = backend.cache[3]
        q = torch.ones((5, 4, 128), dtype=torch.bfloat16, device="cuda")
        meta = NS(
            max_blocks=None,
            positions=torch.tensor([0, 2047, 2050, 2051, 2054], device="cuda"),
            requests=torch.zeros(5, dtype=torch.long, device="cuda"),
        )
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            short = NS(
                positions=meta.positions[:3], requests=meta.requests[:3], max_blocks=512
            )
            ptr, rows = backend._indices(q[:3], cache, short)
            self.assertEqual(ptr.tolist(), [0, 1, 2049, 4100])
            torch.testing.assert_close(rows[2049:4100], table[0, :2051])
            backend._indices(q, cache, meta)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                ptr, indices = backend._indices(q, cache, meta)
            for shift in (0, 1):
                # Inner ties go to earlier blocks. When group 512 scores higher
                # it evicts group 511. The incomplete tail is always retained.
                if shift:
                    table.copy_(table.roll(64, dims=1))
                cache[table[0, 2048] // 4] = shift
                graph.replay()
                self.assertEqual(ptr.tolist(), [0, 1, 2049, 4100, 6148, 8199])
                picked = (
                    list(range(2048))
                    if not shift
                    else list(range(2044)) + list(range(2048, 2052))
                )
                logical = (
                    [0]
                    + list(range(2048))
                    + list(range(2051))
                    + picked
                    + picked
                    + [2052, 2053, 2054]
                )
                torch.testing.assert_close(indices[:8199], table[0, logical])


if __name__ == "__main__":
    unittest.main()
