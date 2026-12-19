"""CPU contracts (plus CUDA parity when available) for KT dynamic GPU expert selection.

With --kt-enable-dynamic-expert-update, a prefill batch that runs a layer fully on the GPU
then chooses which of the layer's experts stay on the GPU (select_top_experts_from_batch,
called by KTEPWrapperMethod._update_gpu_experts_from_batch). Equal routing counts must keep
the experts that are already on the GPU: in particular, when the batch routes to fewer
unique experts than the layer has GPU slots, the remaining slots must not evict resident
experts in favour of the lowest unused expert IDs.

kt_ep_wrapper.py is loaded with its heavy imports stubbed, as in the other unit tests here,
so this runs without kt_kernel, CUDA or a model:

    python3 test/unit/test_kt_dynamic_expert_update.py
"""

import importlib.util
import sys
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch


def _module(name, **attributes):
    module = types.ModuleType(name)
    module.__dict__.update(attributes)
    return module


def _package(name):
    module = _module(name)
    module.__path__ = []
    return module


def _identity_compile(fn=None, **_kwargs):
    if fn is None:
        return lambda wrapped: wrapped
    return fn


def _load_test_target():
    tp_group = SimpleNamespace(cpu_group=object(), device_group=object(), first_rank=0)
    stubs = {
        "sglang": _package("sglang"),
        "sglang.srt": _package("sglang.srt"),
        "sglang.srt.configs": _package("sglang.srt.configs"),
        "sglang.srt.configs.glm5_next": _module(
            "sglang.srt.configs.glm5_next",
            GLM5_NEXT_SUPPORTED_TP_SIZES=frozenset((1, 2, 4, 8)),
        ),
        "sglang.srt.layers": _package("sglang.srt.layers"),
        "sglang.srt.layers.moe": _package("sglang.srt.layers.moe"),
        "sglang.srt.layers.quantization": _package("sglang.srt.layers.quantization"),
        "sglang.srt.distributed": _module(
            "sglang.srt.distributed",
            get_tensor_model_parallel_rank=lambda: 0,
            get_tensor_model_parallel_world_size=lambda: 1,
            get_tp_group=lambda: tp_group,
        ),
        "sglang.srt.layers.quantization.base_config": _module(
            "sglang.srt.layers.quantization.base_config",
            FusedMoEMethodBase=object,
        ),
        "sglang.srt.layers.quantization.marlin_utils": _module(
            "sglang.srt.layers.quantization.marlin_utils",
            marlin_permute_scales=lambda value, *_args, **_kwargs: value,
        ),
        "sglang.srt.layers.moe.quant_method_registry": _module(
            "sglang.srt.layers.moe.quant_method_registry",
            register_moe_quant_wrapper=lambda *_args, **_kwargs: None,
        ),
        "sglang.srt.utils": _module(
            "sglang.srt.utils",
            get_compiler_backend=lambda: "eager",
            is_cuda=lambda: False,
        ),
        "kt_kernel": _module(
            "kt_kernel",
            KTMoEWrapper=object,
            generate_gpu_experts_masks=lambda *_args, **_kwargs: None,
        ),
    }
    target_path = (
        Path(__file__).resolve().parents[2]
        / "python/sglang/srt/layers/moe/kt_ep_wrapper.py"
    )
    module_name = "_kt_ep_wrapper_dynamic_expert_update_test_target"
    spec = importlib.util.spec_from_file_location(module_name, target_path)
    target = importlib.util.module_from_spec(spec)
    with (
        mock.patch.dict(sys.modules, stubs),
        mock.patch.object(torch, "compile", _identity_compile),
    ):
        sys.modules[module_name] = target
        try:
            spec.loader.exec_module(target)
        finally:
            sys.modules.pop(module_name, None)
    return target


kt_ep_wrapper = _load_test_target()
select = kt_ep_wrapper.select_top_experts_from_batch


def _mask(num_experts, experts):
    mask = torch.zeros(num_experts, dtype=torch.bool)
    mask[list(experts)] = True
    return mask


def _reference(topk_ids, num_experts, num_gpu_experts, resident=None):
    """Most routed first; ties: resident first, then lower expert ID."""
    flat = [e for e in topk_ids.flatten().tolist() if 0 <= e < num_experts]
    counts = [flat.count(e) for e in range(num_experts)]
    is_resident = resident.tolist() if resident is not None else [False] * num_experts
    order = sorted(
        range(num_experts), key=lambda e: (-counts[e], not is_resident[e], e)
    )
    return sorted(order[:num_gpu_experts])


class TestSelectTopExpertsFromBatch(unittest.TestCase):
    def test_most_routed_experts_sorted_by_id(self):
        ids = torch.tensor([[5, 2], [5, 7], [2, 5], [7, 0]])
        self.assertEqual(select(ids, 8, 3).tolist(), [2, 5, 7])

    def test_ignores_out_of_range_ids(self):
        ids = torch.tensor([[-1, 3], [8, 3], [1, 99]])
        self.assertEqual(select(ids, 8, 2).tolist(), [1, 3])

    def test_clamps_to_num_experts(self):
        self.assertEqual(select(torch.tensor([[1]]), 3, 10).tolist(), [0, 1, 2])

    def test_without_resident_mask_ties_prefer_lower_ids(self):
        # unchanged behaviour for callers that do not pass a mask
        ids = torch.tensor([[6, 1]])
        self.assertEqual(select(ids, 8, 4).tolist(), [0, 1, 2, 6])

    def test_unused_slots_keep_resident_experts(self):
        # The batch routes to 2 unique experts and the layer has 4 GPU slots. Before the
        # fix the 2 free slots went to experts 0 and 2 (lowest unused IDs), evicting
        # residents 4 and 5 that the batch did not touch.
        ids = torch.tensor([[6, 1], [1, 6], [6, 1]])
        resident = _mask(8, [4, 5, 6, 7])
        self.assertEqual(
            select(ids, 8, 4, resident_mask=resident).tolist(), [1, 4, 5, 6]
        )

    def test_counts_still_beat_residency(self):
        ids = torch.tensor([[0, 1], [0, 1], [2, 3]])
        resident = _mask(8, [2, 3, 4, 5])
        # 0 and 1 (2 each) win over residents 2 and 3 (1 each)
        self.assertEqual(select(ids, 8, 2, resident_mask=resident).tolist(), [0, 1])
        # with 3 slots the tie at count 1 goes to 2 (resident, lower ID than 3)
        self.assertEqual(select(ids, 8, 3, resident_mask=resident).tolist(), [0, 1, 2])

    def test_nothing_changes_when_the_batch_uses_only_residents(self):
        resident = _mask(16, [3, 8, 9, 12])
        ids = torch.tensor([[8, 12], [8, 3]])
        self.assertEqual(
            select(ids, 16, 4, resident_mask=resident).tolist(), [3, 8, 9, 12]
        )

    def test_matches_reference_on_random_batches(self):
        g = torch.Generator().manual_seed(0)
        for _ in range(200):
            num_experts = int(torch.randint(4, 40, (1,), generator=g))
            top_k = int(torch.randint(1, min(8, num_experts) + 1, (1,), generator=g))
            num_tokens = int(torch.randint(1, 50, (1,), generator=g))
            n = int(torch.randint(1, num_experts + 1, (1,), generator=g))
            ids = torch.randint(-1, num_experts, (num_tokens, top_k), generator=g)
            resident = torch.rand(num_experts, generator=g) < 0.5
            self.assertEqual(
                select(ids, num_experts, n, resident_mask=resident).tolist(),
                _reference(ids, num_experts, n, resident),
            )
            self.assertEqual(
                select(ids, num_experts, n).tolist(),
                _reference(ids, num_experts, n),
            )

    def test_result_dtype_and_shape(self):
        out = select(torch.tensor([[1, 2]]), 8, 4, resident_mask=_mask(8, [0]))
        self.assertEqual(out.dtype, torch.int64)
        self.assertEqual(tuple(out.shape), (4,))


@unittest.skipUnless(torch.cuda.is_available(), "CUDA not available")
class TestSelectTopExpertsFromBatchCuda(unittest.TestCase):
    def test_matches_cpu(self):
        g = torch.Generator().manual_seed(1)
        for num_experts, top_k in ((64, 6), (160, 16), (256, 8)):
            ids = torch.randint(-1, num_experts, (300, top_k), generator=g)
            resident = torch.rand(num_experts, generator=g) < 0.4
            n = num_experts // 3
            expected = select(ids, num_experts, n, resident_mask=resident).tolist()
            got = select(ids.cuda(), num_experts, n, resident_mask=resident.cuda())
            self.assertEqual(got.device.type, "cuda")
            self.assertEqual(got.cpu().tolist(), expected)


class TestDynamicUpdateKeepsResidents(unittest.TestCase):
    """Drives KTEPWrapperMethod._update_gpu_experts_from_batch with a BF16 layer on CPU."""

    NUM_EXPERTS = 8
    NUM_GPU_EXPERTS = 4

    def _setup(self, residents):
        e, n = self.NUM_EXPERTS, self.NUM_GPU_EXPERTS
        # expert i's weights are filled with i, so slot contents identify the expert
        full = SimpleNamespace(
            w13_weight=torch.arange(e, dtype=torch.float32)
            .view(e, 1, 1)
            .repeat(1, 4, 2),
            w2_weight=torch.arange(e, dtype=torch.float32)
            .view(e, 1, 1)
            .repeat(1, 2, 2),
        )
        layer = SimpleNamespace(
            w13_weight=torch.full((n, 4, 2), -1.0),
            w2_weight=torch.full((n, 2, 2), -1.0),
        )
        ctx = SimpleNamespace(
            gpu_layer=full,
            _is_fp8_quant=False,
            _is_fp8_channel_quant=False,
            _is_bf16_quant=True,
        )
        mask, l2g, g2l = kt_ep_wrapper.update_gpu_expert_mappings(
            torch.tensor(residents), e, torch.device("cpu")
        )
        wrapper = object.__new__(kt_ep_wrapper.KTEPWrapperMethod)
        wrapper.tp_rank = 0
        wrapper.global_num_experts = e
        wrapper.num_gpu_experts = n
        wrapper.kt_config = SimpleNamespace(layer_idx=0)
        wrapper.gpu_experts_mask = mask
        wrapper.gpu_experts_mask_cuda = mask.clone()
        wrapper.logical_to_gpu_index = l2g.clone()
        wrapper.logical_to_gpu_index_cuda = l2g.clone()
        wrapper.gpu_index_to_logical = g2l
        wrapper.wrapper = SimpleNamespace(gpu_experts_mask=mask.clone())
        return wrapper, layer, ctx

    @staticmethod
    def _dispatch(topk_ids):
        return SimpleNamespace(topk_output=SimpleNamespace(topk_ids=topk_ids))

    def test_short_batch_does_not_evict_residents(self):
        wrapper, layer, ctx = self._setup([4, 5, 6, 7])
        mask_buffer = wrapper.gpu_experts_mask_cuda
        index_buffer = wrapper.logical_to_gpu_index_cuda
        kt_mask_buffer = wrapper.wrapper.gpu_experts_mask

        wrapper._update_gpu_experts_from_batch(
            layer, ctx, self._dispatch(torch.tensor([[6, 1], [1, 6], [6, 1]]))
        )

        expected = [1, 4, 5, 6]  # before the fix: [0, 1, 2, 6]
        self.assertEqual(torch.where(wrapper.gpu_experts_mask)[0].tolist(), expected)
        self.assertEqual(wrapper.gpu_index_to_logical.tolist(), expected)
        # slot i holds expert expected[i]
        self.assertEqual(layer.w13_weight[:, 0, 0].tolist(), expected)
        self.assertEqual(layer.w2_weight[:, 0, 0].tolist(), expected)
        # buffers captured by CUDA graphs and kt_kernel are updated in place
        self.assertIs(wrapper.gpu_experts_mask_cuda, mask_buffer)
        self.assertIs(wrapper.logical_to_gpu_index_cuda, index_buffer)
        self.assertIs(wrapper.wrapper.gpu_experts_mask, kt_mask_buffer)
        self.assertEqual(torch.where(mask_buffer)[0].tolist(), expected)
        self.assertEqual(torch.where(kt_mask_buffer)[0].tolist(), expected)
        self.assertEqual(index_buffer[expected].tolist(), [0, 1, 2, 3])

    def test_repeated_short_batches_keep_the_set_stable(self):
        wrapper, layer, ctx = self._setup([4, 5, 6, 7])
        for _ in range(3):
            wrapper._update_gpu_experts_from_batch(
                layer, ctx, self._dispatch(torch.tensor([[6, 7]] * 5))
            )
            self.assertEqual(
                torch.where(wrapper.gpu_experts_mask)[0].tolist(), [4, 5, 6, 7]
            )


if __name__ == "__main__":
    unittest.main()
