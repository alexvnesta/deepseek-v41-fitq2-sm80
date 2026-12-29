"""CPU unit tests for Hy4.1-Flash weightless residual steering / orthogonal projection.

The Triton steering-kernel tests at the end need CUDA and are skipped without it.
"""
from __future__ import annotations

import hashlib
import sys
import types

import pytest
import torch
import torch.nn as nn

from hy41_sm80 import hy41_vllm_plugin as plugin
from hy41_sm80.hy41_vllm_plugin import (
    install_hy41_residual_steering,
    set_hy41_steer_token_mask,
    steer_project_inplace,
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


# ---------------------------------------------------------------------------
# KV-cache isolation of steered requests (vLLM stubbed out)
# ---------------------------------------------------------------------------

_PROMPT = list(range(12))


def _stub_module(monkeypatch, name: str, **attrs) -> None:
    module = types.ModuleType(name)
    vars(module).update(attrs)
    monkeypatch.setitem(sys.modules, name, module)


def _hash_blocks(cache_salt: str | None) -> list[str]:
    """vLLM's scheme in miniature: 4-token blocks, chained hashes, the salt in the first block only."""
    hashes: list[str] = []
    for start in range(0, len(_PROMPT), 4):
        parent, salt = (hashes[-1], None) if hashes else (None, cache_salt)
        block = (parent, _PROMPT[start : start + 4], salt)
        hashes.append(hashlib.sha256(repr(block).encode()).hexdigest())
    return hashes


def _stub_engine_core(monkeypatch) -> type:
    class EngineCore:
        def preprocess_add_request(self, request):
            # Like vLLM: hashes precomputed by the frontend win, otherwise the prompt is hashed here
            hashes = getattr(request, "block_hashes", None)
            if hashes is None:
                hashes = _hash_blocks(request.cache_salt)
            return types.SimpleNamespace(cache_salt=request.cache_salt, block_hashes=hashes), 0

    _stub_module(monkeypatch, "vllm.v1.engine.core", EngineCore=EngineCore)
    return EngineCore


@pytest.mark.parametrize("frontend_hashes", [False, True])
def test_steered_requests_never_share_kv_blocks_with_normal_ones(monkeypatch, frontend_hashes):
    engine = _stub_engine_core(monkeypatch)()
    plugin._isolate_steered_kv("tag0")
    plugin._isolate_steered_kv("tag0")  # idempotent: the salt must not be applied twice

    def preprocess(request_id: str, cache_salt: str | None = None):
        request = types.SimpleNamespace(
            request_id=request_id,
            cache_salt=cache_salt,
            block_hashes=_hash_blocks(cache_salt) if frontend_hashes else None,
        )
        out, _ = engine.preprocess_add_request(request)
        return out.cache_salt, out.block_hashes

    # Normal requests are untouched, so they keep sharing cached prefixes
    normal = preprocess("chatcmpl-1")
    tenant = preprocess("chatcmpl-2", "tenant-a")
    assert normal == (None, _hash_blocks(None))
    assert tenant == ("tenant-a", _hash_blocks("tenant-a"))

    # Steered requests are salted and rehashed; the same steering setup still shares its own prefixes
    steered = preprocess("chatcmpl-steer-1")
    assert steered == ("hy41-steer:tag0", _hash_blocks("hy41-steer:tag0"))
    assert preprocess("steer-2") == steered
    # A caller's own salt keeps separating tenants
    steered_tenant = preprocess("steer-3", "tenant-a")
    assert steered_tenant[0] == "tenant-a|hy41-steer:tag0"

    blocks = [h for _, hashes in (normal, tenant, steered, steered_tenant) for h in hashes]
    assert len(set(blocks)) == len(blocks)


def test_isolation_supports_requests_without_block_hashes_field(monkeypatch):
    class _OldRequest:
        __slots__ = ("request_id", "cache_salt")  # setting block_hashes would raise

    engine = _stub_engine_core(monkeypatch)()
    plugin._isolate_steered_kv("tag0")
    request = _OldRequest()
    request.request_id, request.cache_salt = "steer-1", None
    out, _ = engine.preprocess_add_request(request)
    assert out.block_hashes == _hash_blocks("hy41-steer:tag0")


def test_steer_kv_tag_tracks_every_setting_that_changes_the_kv(tmp_path, monkeypatch):
    for name, content in (("a", b"vectors-a"), ("a_copy", b"vectors-a"), ("b", b"vectors-b")):
        (tmp_path / name).write_bytes(content)

    def tag(name: str = "a", mode: str = "abliterate", strength: str = "1.0", layers: str = "") -> str | None:
        monkeypatch.setenv("HY41_STEER_VECTORS", str(tmp_path / name))
        monkeypatch.setenv("HY41_STEER_MODE", mode)
        monkeypatch.setenv("HY41_STEER_STRENGTH", strength)
        monkeypatch.setenv("HY41_STEER_LAYERS", layers)
        return plugin._steer_kv_tag()

    base = tag()
    assert base == tag() == tag("a_copy")  # deterministic, and keyed by file content rather than path
    assert len({base, tag("b"), tag(mode="add"), tag(strength="0.5"), tag(layers="12-30")}) == 5
    assert tag(layers="12-14") == tag(layers="12,13,14")
    assert tag(strength="0.0") is None
    monkeypatch.delenv("HY41_STEER_VECTORS")
    assert plugin._steer_kv_tag() is None


@pytest.mark.parametrize("strength, isolated", [("1.0", True), ("0.0", False)])
def test_register_isolates_kv_only_when_steering_is_on(tmp_path, monkeypatch, strength, isolated):
    engine_core = _stub_engine_core(monkeypatch)
    stock = engine_core.preprocess_add_request
    _stub_module(
        monkeypatch,
        "vllm.model_executor.layers.quantization",
        register_quantization_config=lambda _name: lambda cls: cls,
    )
    _stub_module(
        monkeypatch,
        "vllm.model_executor.models",
        ModelRegistry=types.SimpleNamespace(register_model=lambda *_args: None),
    )
    _stub_module(
        monkeypatch,
        "vllm.v1.worker.gpu.spec_decode",
        speculator_config=types.SimpleNamespace(_CONFIG_BY_TARGET_MODEL_TYPE={"dfly": {}}),
    )
    vectors = tmp_path / "steer.pt"
    vectors.write_bytes(b"vectors")
    monkeypatch.setenv("HY41_STEER_VECTORS", str(vectors))
    monkeypatch.setenv("HY41_STEER_STRENGTH", strength)
    monkeypatch.setattr(plugin, "_PLUGIN_REGISTERED", False)

    plugin.register()
    assert (engine_core.preprocess_add_request is not stock) == isolated


# ---------------------------------------------------------------------------
# Triton steering kernel (CUDA)
# ---------------------------------------------------------------------------

_needs_cuda_triton = pytest.mark.skipif(
    not torch.cuda.is_available() or plugin._steer_project_kernel is None,
    reason="CUDA and Triton required",
)


def _random_basis_t(rank: int, dim: int) -> torch.Tensor:
    basis = plugin._orthonormalize_basis(torch.randn(rank, dim))
    return basis.T.contiguous().to("cuda", torch.bfloat16)


def _reference_projection(x: torch.Tensor, basis_t: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
    """PyTorch ``bf16(x - alpha * (x @ B) @ B.T)`` with the projection in FP32."""
    xf, bt = x.float(), basis_t.float()
    a = alpha.float().view(-1, *[1] * (x.ndim - 1))
    return (xf - a * ((xf @ bt.T) @ bt)).bfloat16()


def _assert_close(got: torch.Tensor, ref: torch.Tensor, ulps: int = 1, atol: float = 1e-5) -> None:
    got, ref = got.float(), ref.float()
    assert ((got - ref).abs() <= ulps * 2**-7 * ref.abs() + atol).all()  # 2**-7: BF16 ulp


@_needs_cuda_triton
@pytest.mark.parametrize("streams", [None, 4])
@pytest.mark.parametrize("rank", [1, 3, 8])
def test_cuda_steer_kernel_matches_pytorch_reference(rank, streams):
    torch.manual_seed(rank)
    T, D = 37, 3072  # Hy4.1-Flash hidden size, not a power of two
    basis_t = _random_basis_t(rank, D)
    mask = torch.tensor([0.0, 1.0, 0.5, -0.75, 0.0], device="cuda", dtype=torch.bfloat16).repeat(8)
    x = torch.randn((T, D) if streams is None else (T, streams, D), device="cuda").bfloat16()
    before = x.clone()

    assert steer_project_inplace(x, basis_t, mask)
    alpha = mask[:T]
    assert torch.equal(x[alpha == 0], before[alpha == 0])  # unsteered tokens stay bit-identical
    _assert_close(x, _reference_projection(before, basis_t, alpha))

    with pytest.raises(RuntimeError, match="mask buffer too small"):
        steer_project_inplace(x, basis_t, mask[: T - 1])


@_needs_cuda_triton
def test_cuda_steer_kernel_replays_with_a_new_mask():
    """One captured CUDA graph must serve normal and steered batches as the mask is rewritten."""
    torch.manual_seed(0)
    basis_t = _random_basis_t(3, 3072)
    fresh = torch.randn(6, 4, 3072, device="cuda").bfloat16()
    x, mask = fresh.clone(), torch.zeros(6, device="cuda", dtype=torch.bfloat16)
    steer_project_inplace(x, basis_t, mask)  # compile outside the capture
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        steer_project_inplace(x, basis_t, mask)

    graph.replay()
    assert torch.equal(x, fresh)
    mask[2:4] = 1.0
    graph.replay()
    assert torch.equal(x[[0, 1, 4, 5]], fresh[[0, 1, 4, 5]])
    _assert_close(x, _reference_projection(fresh, basis_t, mask))


class _RepeatedOutputLayer(_DummyDecoderLayer):
    def forward(self, x: torch.Tensor):
        return (x, x)


@_needs_cuda_triton
@pytest.mark.parametrize("rank, in_place", [(8, True), (9, False)])
def test_cuda_hook_uses_kernel_up_to_rank_8_and_projects_once(tmp_path, rank, in_place):
    torch.manual_seed(rank)
    D = 32
    vectors = torch.randn(rank, D)
    v_path = tmp_path / "steer.pt"
    torch.save({2: vectors, 3: vectors}, v_path)
    model = _DummyModel(n_layers=4, hidden_size=D)
    model.model.layers[3] = _RepeatedOutputLayer(3, D)
    model.cuda()
    # strength != 1: projecting twice would remove (1 - 0.5**2) instead of 0.5 of the component
    assert install_hy41_residual_steering(
        model, vectors_path=str(v_path), strength=0.5, mode="abliterate", per_request=True, max_tokens=16
    ) == [2, 3]
    set_hy41_steer_token_mask(["chatcmpl-ok", "steer-1"], [0, 2, 5], n_actual=5, n_padded=6)

    fresh = torch.randn(6, 4, D, device="cuda").bfloat16()
    layer = model.model.layers[2]
    ref = _reference_projection(fresh, layer._hy41_steer_basis_t, layer._hy41_steer_mask[:6])
    for lid in (2, 3):
        h_in = fresh.clone()
        h_out, residual = model.model.layers[lid](h_in)
        assert (h_out is h_in) == in_place
        assert torch.equal(h_out[[0, 1, 5]], fresh[[0, 1, 5]])
        _assert_close(h_out, ref, ulps=2, atol=0.02)  # the rank-9 fallback projects in BF16
    assert residual is h_out
