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


def _write_test_gguf(path, tensors: dict[int, torch.Tensor]) -> None:
    """Write a minimal valid GGUF v3 control-vector file with FP32 direction.<L> tensors."""
    import struct

    def _w_str(buf: bytearray, s: str) -> None:
        b = s.encode("utf-8")
        buf += struct.pack("<Q", len(b)) + b

    hdr = bytearray(b"GGUF")
    hdr += struct.pack("<I", 3)
    hdr += struct.pack("<Q", len(tensors))
    hdr += struct.pack("<Q", 1)  # 1 KV: general.architecture
    _w_str(hdr, "general.architecture")
    hdr += struct.pack("<I", 8)
    _w_str(hdr, "controlvector")

    payload = bytearray()
    for lid, t in sorted(tensors.items()):
        t32 = t.detach().to(torch.float32).contiguous()
        _w_str(hdr, f"direction.{lid}")
        if t32.ndim == 1:
            hdr += struct.pack("<I", 1)
            hdr += struct.pack("<Q", t32.shape[0])
        else:
            # GGUF ne[0]=D (innermost), ne[1]=R (outermost)
            hdr += struct.pack("<I", 2)
            hdr += struct.pack("<Q", t32.shape[1])
            hdr += struct.pack("<Q", t32.shape[0])
        hdr += struct.pack("<I", 0)  # FP32
        hdr += struct.pack("<Q", len(payload))
        payload += t32.numpy().tobytes()

    pad = (-len(hdr)) % 32
    hdr += b"\x00" * pad
    path.write_bytes(bytes(hdr) + bytes(payload))


def test_rank3_gguf_per_request_projection(tmp_path):
    torch.manual_seed(42)
    D, R = 32, 3
    # Deliberately non-orthogonal rank-3 matrix to test QR orthonormalization + GGUF loading
    raw_basis = torch.randn(R, D)
    gguf_path = tmp_path / "refusal_r3.gguf"
    _write_test_gguf(gguf_path, {2: raw_basis, 3: raw_basis})

    model = _DummyModel(n_layers=5, hidden_size=D)
    hooked = install_hy41_residual_steering(
        model, vectors_path=str(gguf_path), strength=1.0, mode="abliterate", per_request=True, max_tokens=16
    )
    assert hooked == [2, 3]

    # Mixed batch: req 0 normal (0..2), req 1 steered (2..6), pad (6..8)
    set_hy41_steer_token_mask(["chatcmpl-ok", "steer-r3-test"], [0, 2, 6], n_actual=6, n_padded=8)
    h_in = torch.randn(8, 4, D, dtype=torch.bfloat16)
    h_out, _ = model.model.layers[2](h_in)

    # Unsteered tokens and padding untouched
    assert torch.equal(h_out[:2], h_in[:2])
    assert torch.equal(h_out[6:], h_in[6:])

    # Steered tokens must have ~0 projection onto EVERY vector in the rank-3 span
    q, _ = torch.linalg.qr(raw_basis.T, mode="reduced")
    dots = torch.matmul(h_out[2:6].float(), q)
    assert dots.abs().max().item() < 0.05
