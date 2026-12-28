"""CPU unit tests for Hy4.1-Flash weightless residual steering / orthogonal projection."""
from __future__ import annotations

import torch
import torch.nn as nn

from hy41_sm80.hy41_vllm_plugin import (
    install_hy41_residual_steering,
    set_hy41_steer_token_mask,
)


class _DummyDecoderLayer(nn.Module):
    def __init__(self, layer_idx: int, hidden_size: int = 32, tuple_out: bool = True):
        super().__init__()
        self.layer_idx = layer_idx
        self.tuple_out = tuple_out
        self.dummy_w = nn.Parameter(torch.ones(hidden_size, dtype=torch.bfloat16))

    def forward(self, x: torch.Tensor):
        return (x, None) if self.tuple_out else x


class _DummyMissingLayer(nn.Module):
    """Simulates vLLM's PPMissingLayer (no parameters on this PP rank)."""

    def __init__(self, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx

    def forward(self, x: torch.Tensor):
        return (x, None)


class _DummyModel(nn.Module):
    def __init__(self, n_layers: int = 6, hidden_size: int = 32):
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList(
            [_DummyDecoderLayer(i, hidden_size) if i >= 2 else _DummyMissingLayer(i) for i in range(n_layers)]
        )


def test_abliterate_orthogonal_projection_ihc_3d(tmp_path):
    torch.manual_seed(0)
    D = 32
    v = torch.randn(D)
    v_path = tmp_path / "steer.pt"
    torch.save({0: v, 2: v, 3: v, 5: v}, v_path)

    model = _DummyModel(n_layers=6, hidden_size=D)
    hooked = install_hy41_residual_steering(
        model, vectors_path=str(v_path), strength=1.0, mode="abliterate", layers_spec="2-4", per_request=False
    )
    # Layer 0 is PPMissingLayer, Layer 5 filtered out -> only [2, 3] hooked
    assert hooked == [2, 3]

    # Hy4.1 iHC residual shape: [T=5, S=4, D=32]
    h_in = torch.randn(5, 4, D, dtype=torch.bfloat16)
    h_out, _ = model.model.layers[2](h_in)
    v_unit = (v / v.norm()).to(torch.bfloat16)
    # After strength=1.0 orthogonal projection, dot product along v_unit is ~0 across all streams
    dots = torch.matmul(h_out.float(), v_unit.float())
    assert dots.abs().max().item() < 0.05

    # Unhooked layer 4 is untouched
    h4, _ = model.model.layers[4](h_in)
    assert torch.equal(h4, h_in)


def test_disabled_when_strength_zero(tmp_path):
    v_path = tmp_path / "steer.pt"
    torch.save({2: torch.ones(32)}, v_path)
    model = _DummyModel(n_layers=4, hidden_size=32)
    assert install_hy41_residual_steering(model, vectors_path=str(v_path), strength=0.0) == []


def test_additive_mode(tmp_path):
    D = 16
    v = torch.zeros(D)
    v[0] = 5.0  # should be unit-normalized to [1, 0, ...]
    v_path = tmp_path / "add.pt"
    torch.save({2: v}, v_path)
    model = _DummyModel(n_layers=4, hidden_size=D)
    assert install_hy41_residual_steering(model, vectors_path=str(v_path), strength=2.5, mode="add", per_request=False) == [2]

    h_in = torch.zeros(3, 4, D, dtype=torch.bfloat16)
    h_out, _ = model.model.layers[2](h_in)
    assert abs(h_out[..., 0].float().mean().item() - 2.5) < 0.02
    assert h_out[..., 1:].abs().max().item() == 0.0


def test_per_request_mixed_batch_isolation(tmp_path):
    torch.manual_seed(1)
    D = 32
    v = torch.randn(D)
    v_path = tmp_path / "steer_pr.pt"
    torch.save({2: v}, v_path)

    model = _DummyModel(n_layers=4, hidden_size=D)
    assert install_hy41_residual_steering(
        model, vectors_path=str(v_path), strength=1.0, mode="abliterate", per_request=True, max_tokens=16
    ) == [2]

    # Mixed batch: req 0 normal (tokens 0..2), req 1 steered (tokens 2..5), pad token 5..6
    set_hy41_steer_token_mask(["chatcmpl-normal", "steer-123456"], [0, 2, 5], n_actual=5, n_padded=6)
    h_in = torch.randn(6, 4, D, dtype=torch.bfloat16)
    h_out, _ = model.model.layers[2](h_in)
    v_unit = (v / v.norm()).to(torch.bfloat16)

    # Req 0 (tokens 0..2) and pad (token 5) must be 100% untouched
    assert torch.equal(h_out[:2], h_in[:2])
    assert torch.equal(h_out[5:], h_in[5:])
    # Req 1 (tokens 2..5) must be orthogonally projected (~0 along v_unit)
    dots = torch.matmul(h_out[2:5].float(), v_unit.float())
    assert dots.abs().max().item() < 0.05
