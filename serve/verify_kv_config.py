#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""CPU-only preflight for the KV-tier configs that launch_modcall.sh emits.

Runs the *real* vLLM 0.35.0 code paths that execute at startup, without a GPU:

  1. CLI parse of --kv-transfer-config through vLLM's own argument parser.
  2. KVTransferConfig validation, connector class lookup, HMA / piecewise checks.
  3. kv_tp_replicas for DSv4.1-shaped KV specs (decides the replicated layout).
  4. OffloadingSpec construction (CPUOffloadingSpec / TieringOffloadingSpec),
     metric-definition and config-info hooks that the API server process calls.
  5. For the tiering spec: get_manager() -> SharedOffloadRegion in /dev/shm,
     CPU primary tier, FileSystemTierManager (O_DIRECT probe, thread pool), then
     a store -> load -> compare round trip through the tier's own I/O functions.

Not covered (needs CUDA): the worker side (cudaHostRegister pinning of the shared
region, GPU<->CPU copy kernels) and the engine-level KVCacheConfig of the real
model. Those are the same code for the RAM-only and the tiering spec.

Usage (inside the image, no GPU):
  python3 verify_kv_config.py --json '<kv-transfer-config JSON>' [--json ...]
      [--serve-argv-json "$(./launch_modcall.sh args-json)"]
      [--bytes-per-block N] [--tokens-per-block N] [--tp 2] [--model-dir /m]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

FAILED = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}{(' -- ' + detail) if detail else ''}")
    if not ok:
        FAILED.append(name)


def force_cuda_platform() -> str:
    """Make config-time code take the CUDA branches although no GPU is visible.

    Without a GPU (and without the NVIDIA runtime's libcuda.so.1) vLLM resolves
    no platform at all: building the CLI parser fails with "Failed to infer
    device type" and vllm.platforms.cuda cannot even be imported. A stand-in
    Platform tagged as CUDA gives device_type="cuda" and is_cuda_alike()=True,
    which is all the config and offloading-spec code reads. Nothing here
    initializes CUDA; any code that needed a real device would raise.
    """
    import vllm.platforms as platforms
    from vllm.platforms.interface import Platform, PlatformEnum

    class ConfigOnlyCuda(Platform):
        _enum = PlatformEnum.CUDA
        device_name = "cuda"
        device_type = "cuda"
        dispatch_key = "CUDA"

    platforms.current_platform = ConfigOnlyCuda()
    return "ConfigOnlyCuda stand-in"


def parse_cli(kv_json: str):
    """--kv-transfer-config through vLLM's own parser (falls back to the same
    converter arg_utils._compute_kwargs installs if the full parser needs a GPU)."""
    try:
        from vllm.entrypoints.common.cli_args import make_arg_parser
        from vllm.utils.argparse_utils import FlexibleArgumentParser

        parser = make_arg_parser(FlexibleArgumentParser())
        args = parser.parse_args(["--model", "/nonexistent", "--kv-transfer-config", kv_json])
        return args.kv_transfer_config, "vllm serve argument parser"
    except Exception as exc:  # noqa: BLE001 - fall back, but say so
        from vllm.engine.arg_utils import get_kwargs
        from vllm.config import VllmConfig

        convert = get_kwargs(VllmConfig)["kv_transfer_config"]["type"]
        return convert(kv_json), f"arg_utils converter only (full parser: {type(exc).__name__}: {exc})"


def replicas_for_dsv41(tp: int) -> int:
    """kv_tp_replicas for specs shaped like DeepSeek-V4.1's (max_tp_shards=1)."""
    import torch

    from vllm.v1.core.kv_cache_planning import _layer_tp_replicas
    from vllm.v1.kv_cache_interface import AttentionSpec

    # models/deepseek_v41/{attention,compressor}.py build every spec with
    # num_kv_heads=1, max_tp_shards=1; _layer_tp_replicas only reads those.
    spec = AttentionSpec(
        block_size=64,
        num_kv_heads=1,
        max_tp_shards=1,
        head_size=512,
        dtype=torch.uint8,
    )
    return _layer_tp_replicas(spec, tp, 1)


def offloading_config(extra, tp, bytes_per_block, tokens_per_block, replicated, rank=0):
    from vllm.v1.kv_offload.config import (
        OffloadingCacheConfig,
        OffloadingConfig,
        OffloadingGroupConfig,
        OffloadingModelConfig,
        OffloadingParallelConfig,
    )

    return OffloadingConfig(
        groups=(
            OffloadingGroupConfig(
                tokens_per_block=tokens_per_block,
                layer_names=("verify.layer0",),
                group_id=0,
            ),
        ),
        worker_kv_bytes_per_block=bytes_per_block,
        enable_kv_cache_events=False,
        extra_config=extra,
        engine_id="verify-kv-config",
        model=OffloadingModelConfig(name="verify/dsv41", dtype="fp8", max_model_len=262144),
        cache=OffloadingCacheConfig(
            tokens_per_hash=tokens_per_block,
            blocks_per_chunk=int(extra.get("blocks_per_chunk", 1)),
        ),
        parallel=OffloadingParallelConfig(
            rank=rank,
            world_size=tp,
            local_world_size=tp,
            tp_size=tp,
            pp_size=1,
            pcp_size=1,
            dcp_size=1,
            data_parallel_index=0,
            data_parallel_size=1,
            data_parallel_rank_local=None,
            is_parallelism_agnostic=False,
        ),
        replicated_layout=replicated,
        canonical_layout=bool(extra.get("canonical_layout", False)),
        kv_cache_layout="LBHNC",
    )


def roundtrip_fs_tier(manager) -> None:
    """Store two primary-tier chunks to the fs tier and read them back."""
    from vllm.v1.kv_offload.base import make_offload_key
    from vllm.v1.kv_offload.tiering.fs.io import (
        _HAS_FSIO_C,
        batch_load_block,
        batch_store_block,
    )

    tier = manager.secondary_tiers[0]  # noqa: SLF001 - test-only introspection
    view = tier._primary_kv_view  # noqa: SLF001
    block = tier._block_size  # noqa: SLF001
    flat = np.frombuffer(view.cast("B"), dtype=np.uint8)
    rng = np.random.default_rng(0)
    for c in (0, 1):
        flat[c * block : (c + 1) * block] = rng.integers(0, 256, block, dtype=np.uint8)
    want = flat[: 2 * block].copy()
    # Fresh keys per call: the tier skips a block whose file already exists, so
    # reusing keys across two configs in one run would store nothing.
    keys = [make_offload_key(os.urandom(32), 0) for _ in (1, 2)]
    paths = [tier.file_mapper.get_file_name(k) for k in keys]
    n = batch_store_block(paths, view, [0, block], block, tier._use_o_direct)  # noqa: SLF001
    check("fs tier store", n == 2, f"{n} blocks, {block} B each, O_DIRECT={tier._use_o_direct}, fs_io_C={_HAS_FSIO_C}")  # noqa: SLF001
    check("fs tier files exist", all(os.path.getsize(p) == block for p in paths), paths[0])
    # First writer wins: an existing block file is never rewritten. This is why
    # launch_modcall.sh gives every benchmark arm its own L3 directory.
    again = batch_store_block(paths, view, [0, block], block, tier._use_o_direct)  # noqa: SLF001
    check("fs tier never rewrites an existing block", again == 0, f"second store wrote {again} blocks")
    flat[: 2 * block] = 0
    batch_load_block(paths, view, [0, block], block, tier._use_o_direct)  # noqa: SLF001
    check("fs tier load round trip", bool((flat[: 2 * block] == want).all()))
    del flat, want


def verify(kv_json: str, tp: int, bytes_per_block: int, tokens_per_block: int) -> None:
    from vllm.config import KVTransferConfig
    from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
    from vllm.v1.kv_offload.factory import OffloadingSpecFactory

    print(f"\n=== {kv_json}")
    cfg, how = parse_cli(kv_json)
    check("CLI parse -> KVTransferConfig", isinstance(cfg, KVTransferConfig), how)
    direct = KVTransferConfig(**json.loads(kv_json))
    check("KVTransferConfig(**json)", direct.is_kv_transfer_instance, f"role={direct.kv_role}")
    check("kv_load_failure_policy", cfg.kv_load_failure_policy in ("recompute", "fail"), cfg.kv_load_failure_policy)
    cls = KVConnectorFactory.get_connector_class(cfg)
    check("connector class", cls.__name__ == "OffloadingConnector", cls.__name__)
    check("supports HMA (hybrid KV cache manager stays on)", KVConnectorFactory.supports_hma_config(cfg))
    extra = cfg.kv_connector_extra_config
    check("keeps FULL cudagraphs (no PIECEWISE override)", not cls.requires_piecewise_for_cudagraph(extra))
    check("KV cache access is in-process", not cfg.registers_kv_cache_memory())

    replicas = replicas_for_dsv41(tp)
    replicated = replicas == tp and tp > 1
    check(f"kv_tp_replicas == tp_size ({tp})", replicas == tp, f"replicas={replicas}")

    spec_cls = OffloadingSpecFactory.get_spec_cls(extra)
    metrics = spec_cls.build_metric_definitions(dict(extra))
    info_keys = spec_cls.config_info_keys(dict(extra))
    check("metric definitions (API-server side)", len(metrics) > 0, f"{len(metrics)} metrics, info keys={info_keys}")

    spec = OffloadingSpecFactory.create_spec(
        offloading_config(extra, tp, bytes_per_block, tokens_per_block, replicated)
    )
    budget = int(extra["cpu_bytes_to_use"])
    used = spec.num_chunks * spec.kv_bytes_per_chunk
    check(
        "spec constructed",
        spec.num_chunks > 0,
        f"{type(spec).__name__}: {spec.num_chunks} chunks x {spec.kv_bytes_per_chunk} B = "
        f"{used / 2**30:.3f} GiB of {budget / 2**30:.3f} GiB, replicated_layout={spec.replicated_layout}, "
        f"offload_prompt_only={spec.offload_prompt_only}, access_mode={spec.access_mode.value}",
    )
    print(f"       cpu_info={spec.cpu_info}")

    tiers = extra.get("secondary_tiers") or []
    if not tiers:
        return
    manager = spec.get_manager()
    try:
        check("TieringOffloadingManager built", type(manager).__name__ == "TieringOffloadingManager")
        tier = manager.secondary_tiers[0]  # noqa: SLF001
        check("secondary tier", tier.tier_type == "fs", f"{type(tier).__name__} base={tier.file_mapper.base_path}")
        cfg_path = tier.file_mapper.get_config_file_path()
        check("tier config.json written", os.path.exists(cfg_path), cfg_path)
        with open(cfg_path) as f:
            print(f"       {json.dumps(json.load(f), sort_keys=True)}")
        roundtrip_fs_tier(manager)
    finally:
        t0 = time.monotonic()
        manager.shutdown()
        check("manager shutdown", True, f"{time.monotonic() - t0:.2f}s")


def model_checks(model_dir: str) -> None:
    """Optional: read config.json of the real checkpoint (no weights).

    ModelConfig itself cannot be built without the CUDA flash-attention
    extension, so this checks the one input that decides MLA: in vLLM 0.35.0
    ModelArchConfigConvertor.is_deepseek_mla() returns True for a fixed list of
    model types that includes "deepseek_v41" (model_arch_config_convertor.py),
    and ModelConfig.use_mla is that flag unless VLLM_MLA_DISABLE is set or the
    text config is non-causal.
    """
    with open(os.path.join(model_dir, "config.json")) as f:
        hf = json.load(f)
    print(f"\n=== model config at {model_dir}")
    print(f"       model_type={hf.get('model_type')} architectures={hf.get('architectures')}")
    check("model_type selects MLA (replicated KV layout at TP>1)", hf.get("model_type") == "deepseek_v41",
          f"model_type={hf.get('model_type')!r}")
    check("checkpoint is causal", hf.get("is_causal", True) is not False)
    check("VLLM_MLA_DISABLE unset", os.environ.get("VLLM_MLA_DISABLE", "0") in ("", "0"))


def verify_serve_argv(argv: list[str]) -> None:
    """Whole `vllm serve` argv (as emitted by `launch_modcall.sh args-json`)
    through vLLM's own parser, serve-args validation and engine-args mapping."""
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.entrypoints.common.cli_args import make_arg_parser
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    print(f"\n=== full serve argv ({len(argv)} tokens)")
    if argv and argv[0] == "serve":
        argv = argv[1:]
    parser = make_arg_parser(FlexibleArgumentParser())
    # argparse reports bad flags by raising SystemExit; let it fail the script.
    args = parser.parse_args(argv)
    check("argv accepted by the vllm serve parser", True, f"model_tag={getattr(args, 'model_tag', None)!r}")
    try:
        from vllm.entrypoints.common import cli_args as _cli

        validate = getattr(_cli, "validate_parsed_serve_args", None)
        if validate is not None:
            validate(args)
            check("validate_parsed_serve_args", True)
        else:
            print("       (validate_parsed_serve_args not present in this module)")
    except Exception as exc:  # noqa: BLE001 - report, do not hide
        check("validate_parsed_serve_args", False, f"{type(exc).__name__}: {exc}")
    engine_args = AsyncEngineArgs.from_cli_args(args)
    check("AsyncEngineArgs.from_cli_args", True)
    flags = set(argv)
    check("custom all-reduce left enabled", engine_args.disable_custom_all_reduce is False)
    check("no --kv-offloading-size next to the JSON", engine_args.kv_offloading_size is None,
          f"kv_offloading_backend={engine_args.kv_offloading_backend!r}")
    check("tensor_parallel_size == 2", engine_args.tensor_parallel_size == 2)
    check("kv_cache_dtype == fp8", engine_args.kv_cache_dtype == "fp8")
    check("language_model_only matches the flag",
          bool(engine_args.language_model_only) == ("--language-model-only" in flags),
          f"language_model_only={engine_args.language_model_only}")
    kv = engine_args.kv_transfer_config
    check("kv_transfer_config matches the flag", (kv is not None) == ("--kv-transfer-config" in flags),
          "none" if kv is None else f"{kv.kv_connector} / {kv.kv_connector_extra_config.get('spec_name')}")
    spec = engine_args.speculative_config
    check("speculative_config matches the flag", (spec is not None) == ("--speculative-config" in flags), f"{spec}")
    if "--cpu-offload-gb" in flags:
        check("cpu offload params parsed", set(engine_args.cpu_offload_params) == {"vision", "aligner"},
              f"cpu_offload_gb={engine_args.cpu_offload_gb} params={sorted(engine_args.cpu_offload_params)}")
    print(f"       max_num_batched_tokens={engine_args.max_num_batched_tokens} max_num_seqs={engine_args.max_num_seqs} "
          f"max_model_len={engine_args.max_model_len} gpu_memory_utilization={engine_args.gpu_memory_utilization} "
          f"mm_encoder_tp_mode={engine_args.mm_encoder_tp_mode!r}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="append", default=[])
    ap.add_argument("--serve-argv-json", action="append", default=[],
                    help="JSON array from `launch_modcall.sh args-json`; its --kv-transfer-config is verified too")
    ap.add_argument("--tp", type=int, default=2)
    # 64-token blocks at ~928 B/token (Modcall card: 8 GiB ~= 9.25M tokens).
    ap.add_argument("--bytes-per-block", type=int, default=59392)
    ap.add_argument("--tokens-per-block", type=int, default=64)
    ap.add_argument("--model-dir")
    a = ap.parse_args()

    import vllm

    print(f"vllm {vllm.__version__}; CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r}; "
          f"platform={force_cuda_platform()} (config-time only)")
    kv_jsons = list(a.json)
    for raw in a.serve_argv_json:
        argv = json.loads(raw)
        verify_serve_argv(argv)
        if "--kv-transfer-config" in argv:
            kv_jsons.append(argv[argv.index("--kv-transfer-config") + 1])
    if not kv_jsons and not a.serve_argv_json:
        ap.error("give --json and/or --serve-argv-json")
    for kv_json in dict.fromkeys(kv_jsons):
        verify(kv_json, a.tp, a.bytes_per_block, a.tokens_per_block)
    if a.model_dir:
        model_checks(a.model_dir)
    print(f"\n{'ALL CHECKS PASSED' if not FAILED else 'FAILED: ' + ', '.join(FAILED)}")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
