"""Performance-harness mechanics. Torch-dependent tests skip when torch is absent."""

from __future__ import annotations

import copy
import importlib.util
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VSR = ROOT / "ops" / "vsr_train"
if str(VSR) not in sys.path:
    sys.path.insert(0, str(VSR))

try:
    import torch
    from torch import nn

    import lowlabel
    import perf_grid

    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False


if HAVE_TORCH:

    class FeedForward(nn.Module):
        def __init__(self, dim: int):
            super().__init__()
            self.w_1 = nn.Linear(dim, dim * 2)
            self.dropout = nn.Dropout(0.2)
            self.w_2 = nn.Linear(dim * 2, dim)

        def forward(self, x):
            return self.w_2(self.dropout(torch.relu(self.w_1(x))))

    class Layer(nn.Module):
        def __init__(self, dim: int):
            super().__init__()
            self.feed_forward_macaron = FeedForward(dim)
            self.self_attn = nn.Linear(dim, dim)
            self.conv_module = nn.Linear(dim, dim)
            self.feed_forward = FeedForward(dim)

        def forward(self, x):
            x = x + self.feed_forward_macaron(x)
            x = x + self.self_attn(x)
            x = x + self.conv_module(x)
            return x + self.feed_forward(x)

    class Encoder(nn.Module):
        def __init__(self, dim: int = 8):
            super().__init__()
            self.encoders = nn.ModuleList([Layer(dim), Layer(dim)])

        def forward(self, x):
            for layer in self.encoders:
                x = layer(x)
            return x

    class ToyTrunk(nn.Module):
        def __init__(self):
            super().__init__()
            self.layer1 = nn.ModuleList()
            self.layer2 = nn.ModuleList()
            self.layer3 = nn.ModuleList()
            self.layer4 = nn.ModuleList()

    class ToyFrontend(nn.Module):
        def __init__(self, batch_norm: bool = False):
            super().__init__()
            if batch_norm:
                self.frontend3D = nn.Sequential(nn.Linear(8, 8), nn.BatchNorm1d(8))
            else:
                self.frontend3D = nn.Linear(8, 8)
            self.trunk = ToyTrunk()


@unittest.skipUnless(HAVE_TORCH, "torch is not installed")
class CheckpointMechanicsTests(unittest.TestCase):
    def test_checkpointed_output_and_gradients_match_plain(self):
        torch.manual_seed(0)
        plain = Encoder()
        checked = copy.deepcopy(plain)
        lowlabel.ActivationCheckpoint(checked, enabled=True)
        x_plain = torch.randn(2, 3, 8, requires_grad=True)
        x_checked = x_plain.detach().clone().requires_grad_()
        torch.manual_seed(100)
        out_plain = plain(x_plain)
        out_plain.square().sum().backward()
        torch.manual_seed(100)
        out_checked = checked(x_checked)
        out_checked.square().sum().backward()
        torch.testing.assert_close(out_checked, out_plain, rtol=0, atol=0)
        torch.testing.assert_close(x_checked.grad, x_plain.grad, rtol=0, atol=0)
        for (name, plain_param), (checked_name, checked_param) in zip(
            plain.named_parameters(), checked.named_parameters()
        ):
            self.assertEqual(name, checked_name)
            torch.testing.assert_close(checked_param.grad, plain_param.grad, rtol=0, atol=0)

    def test_wrapping_does_not_change_state_dict_keys_and_disable_restores(self):
        encoder = Encoder()
        before = list(encoder.state_dict())
        control = lowlabel.ActivationCheckpoint(encoder, enabled=True)
        self.assertEqual(list(encoder.state_dict()), before)
        control.disable()
        self.assertEqual(list(encoder.state_dict()), before)
        x = torch.randn(1, 2, 8, requires_grad=True)
        encoder(x).sum().backward()
        self.assertIsNotNone(encoder.encoders[0].feed_forward.w_1.weight.grad)

    def test_frontend_first_region_checkpoints_without_requires_grad_input(self):
        encoder = Encoder()
        frontend = ToyFrontend()
        control = lowlabel.ActivationCheckpoint(encoder, enabled=True, frontend=frontend)
        self.assertEqual(control.regions, 9)
        x = torch.randn(2, 8)
        frontend.frontend3D(x).sum().backward()
        self.assertIsNotNone(frontend.frontend3D.weight.grad)
        self.assertEqual(control.wrapped_calls, 1)

    def test_batch_norm_regions_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "frame-wise normalisation"):
            lowlabel.ActivationCheckpoint(Encoder(), enabled=True, frontend=ToyFrontend(batch_norm=True))

    def test_positive_dropout_inside_a_direct_region_is_rejected(self):
        encoder = Encoder()
        encoder.encoders[0].self_attn = nn.Sequential(nn.Linear(8, 8), nn.Dropout(0.1))
        with self.assertRaisesRegex(ValueError, "dropout inside"):
            lowlabel.ActivationCheckpoint(encoder, enabled=True)

    def test_variant_order_rotates_every_variant(self):
        self.assertEqual(perf_grid.variant_order(0), ["baseline", "fused", "checkpoint"])
        self.assertEqual(perf_grid.variant_order(1), ["fused", "checkpoint", "baseline"])
        self.assertEqual(perf_grid.variant_order(2), ["checkpoint", "baseline", "fused"])


@unittest.skipUnless(HAVE_TORCH and torch.backends.mps.is_available(), "MPS is not available")
class FusedAdamWParityTests(unittest.TestCase):
    def test_fused_adamw_tracks_unfused_on_mps(self):
        torch.manual_seed(0)
        shapes = ((32, 32), (17,), (4, 5, 6))
        unfused_params = [torch.nn.Parameter(torch.randn(*shape, device="mps")) for shape in shapes]
        fused_params = [torch.nn.Parameter(param.detach().clone()) for param in unfused_params]
        unfused = torch.optim.AdamW(unfused_params, lr=2e-4, weight_decay=0.03, betas=(0.9, 0.98), fused=False)
        fused = torch.optim.AdamW(fused_params, lr=2e-4, weight_decay=0.03, betas=(0.9, 0.98), fused=True)
        for step in range(10):
            torch.manual_seed(100 + step)
            for left, right in zip(unfused_params, fused_params):
                grad = torch.randn_like(left)
                left.grad = grad.clone()
                right.grad = grad.clone()
            unfused.step()
            fused.step()
        torch.mps.synchronize()
        divergence = max(
            float((left.detach() - right.detach()).abs().max().cpu())
            for left, right in zip(unfused_params, fused_params)
        )
        self.assertLess(divergence, 1e-5)


if __name__ == "__main__":
    unittest.main()
