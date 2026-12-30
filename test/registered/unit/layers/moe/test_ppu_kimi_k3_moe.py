"""CPU checks for PPU Kimi-K3 MoE compatibility paths."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

register_cpu_ci(est_time=5, suite="base-a-test-cpu")
maybe_stub_sgl_kernel()

from sglang.srt.layers.moe.moe_runner import acext as acext_module


class TestPpuKimiK3Moe(CustomTestCase):
    def test_acext_situ_falls_back_before_importing_acext(self):
        sentinel = object()
        runner_config = SimpleNamespace(activation="situ")
        with (
            patch.object(acext_module, "is_sail", return_value=True),
            patch.object(
                acext_module,
                "fused_experts_none_to_triton",
                return_value=sentinel,
            ) as fallback,
        ):
            result = acext_module.fused_experts_none_to_acext(
                "dispatch", "quant", runner_config
            )

        self.assertIs(result, sentinel)
        fallback.assert_called_once_with("dispatch", "quant", runner_config)


class _FakeGatherGroup:
    def __init__(self, world_size: int):
        self.world_size = world_size
        self.calls = []

    def all_gather_into_tensor(self, out, inp):
        self.calls.append(
            (tuple(inp.shape), inp.dtype, inp.numel() * inp.element_size())
        )
        rows = inp.shape[0]
        for r in range(self.world_size):
            out[r * rows : (r + 1) * rows].copy_(inp)


class TestKimiK3SharedExpertFp8AllGather(CustomTestCase):
    def test_gather_threshold_and_non_fp8_fallback(self):
        import torch

        from sglang.srt.models.kimi_k3 import KimiK3MoE

        moe = object.__new__(KimiK3MoE)
        moe._shared_experts_tp_group = _FakeGatherGroup(world_size=4)
        moe._shared_mlp = SimpleNamespace(
            gate_up_proj=SimpleNamespace(quant_method=object())
        )
        # CPU tensor or non-FP8 quant method must fall back to standard BF16 all-gather.
        x = torch.randn((256, 128), dtype=torch.bfloat16)
        with (
            patch(
                "sglang.srt.models.kimi_k3.is_allocation_symmetric", return_value=False
            ),
            patch(
                "sglang.srt.models.kimi_k3.get_forward",
                return_value=SimpleNamespace(sp_active=False),
            ),
        ):
            out = moe._gather_shared_expert_inputs(x)
        self.assertIsInstance(out, torch.Tensor)
        self.assertEqual(out.shape, (1024, 128))
        self.assertEqual(len(moe._shared_experts_tp_group.calls), 1)

    @unittest.skipUnless(
        __import__("torch").cuda.is_available(), "Requires CUDA/PPU device"
    )
    def test_fp8_quant_before_allgather_matches_bf16_gather_bit_exact(self):
        import torch

        from sglang.kernels.ops.quantization.fp8_kernel import (
            sglang_per_token_group_quant_fp8,
            sglang_per_token_quant_fp8,
        )
        from sglang.srt.layers import deep_gemm_wrapper
        from sglang.srt.layers.quantization.fp8 import Fp8LinearMethod
        from sglang.srt.models.kimi_k3 import KimiK3MoE

        device = torch.device("cuda")
        world_size = 4
        x_local = torch.randn((256, 512), dtype=torch.bfloat16, device=device)
        x_full = x_local.repeat(world_size, 1)

        # 1. Per-token dynamic FP8: halves payload bytes and matches full-batch quant bit-for-bit.
        qm_pt = object.__new__(Fp8LinearMethod)
        qm_pt.use_mxfp8 = False
        qm_pt.block_quant = False
        qm_pt.use_per_token_if_dynamic = True
        moe_pt = object.__new__(KimiK3MoE)
        moe_pt._shared_experts_tp_group = _FakeGatherGroup(world_size=world_size)
        moe_pt._shared_mlp = SimpleNamespace(
            gate_up_proj=SimpleNamespace(
                quant_method=qm_pt,
                input_scale=None,
                weight_scale=torch.ones((128,), dtype=torch.float32, device=device),
            )
        )
        with (
            patch(
                "sglang.srt.models.kimi_k3.is_allocation_symmetric", return_value=False
            ),
            patch(
                "sglang.srt.models.kimi_k3.get_forward",
                return_value=SimpleNamespace(sp_active=False),
            ),
        ):
            out_pt = moe_pt._gather_shared_expert_inputs(x_local)
            # Small M_global < 512 stays on single-collective BF16 path.
            x_small = x_local[:16]
            out_small = moe_pt._gather_shared_expert_inputs(x_small)
            # Per-tensor weight_scale (numel == 1) also stays on BF16 path.
            moe_pt._shared_mlp.gate_up_proj.weight_scale = torch.ones(
                (1,), dtype=torch.float32, device=device
            )
            out_pertensor = moe_pt._gather_shared_expert_inputs(x_local)

        self.assertIsInstance(out_small, torch.Tensor)
        self.assertIsInstance(out_pertensor, torch.Tensor)
        self.assertIsInstance(out_pt, tuple)
        self.assertEqual(len(out_pt), 3)
        q_pt, s_pt, dt_pt = out_pt
        ref_q_pt, ref_s_pt = sglang_per_token_quant_fp8(x_full)
        self.assertEqual(dt_pt, torch.bfloat16)
        self.assertTrue(torch.equal(q_pt.view(torch.uint8), ref_q_pt.view(torch.uint8)))
        self.assertTrue(torch.equal(s_pt, ref_s_pt))
        # Verify bytes sent across the two FP8 calls < BF16 bytes (by ~50%).
        fp8_bytes = sum(c[2] for c in moe_pt._shared_experts_tp_group.calls[:2])
        bf16_bytes = x_local.numel() * x_local.element_size()
        self.assertLess(fp8_bytes, bf16_bytes * 0.55)

        # 2. Block-128 dynamic FP8 (non-UE8M0): matches full-batch group quant bit-for-bit.
        qm_blk = object.__new__(Fp8LinearMethod)
        qm_blk.use_mxfp8 = False
        qm_blk.block_quant = True
        qm_blk.use_npu_block_fp8 = False
        qm_blk.weight_block_size = [128, 128]
        qm_blk.quant_config = SimpleNamespace(scale_fmt=None)
        moe_blk = object.__new__(KimiK3MoE)
        moe_blk._shared_experts_tp_group = _FakeGatherGroup(world_size=world_size)
        moe_blk._shared_mlp = SimpleNamespace(
            gate_up_proj=SimpleNamespace(quant_method=qm_blk, small_m_w8a16=False)
        )
        with (
            patch(
                "sglang.srt.models.kimi_k3.is_allocation_symmetric", return_value=False
            ),
            patch(
                "sglang.srt.models.kimi_k3.get_forward",
                return_value=SimpleNamespace(sp_active=False),
            ),
            patch.object(deep_gemm_wrapper, "DEEPGEMM_SCALE_UE8M0", False),
        ):
            out_blk = moe_blk._gather_shared_expert_inputs(x_local)
        self.assertIsInstance(out_blk, tuple)
        self.assertEqual(len(out_blk), 2)
        q_blk, s_blk = out_blk
        ref_q_blk, ref_s_blk = sglang_per_token_group_quant_fp8(x_full, 128)
        self.assertTrue(
            torch.equal(q_blk.view(torch.uint8), ref_q_blk.view(torch.uint8))
        )
        self.assertTrue(torch.equal(s_blk, ref_s_blk))


if __name__ == "__main__":
    unittest.main()
