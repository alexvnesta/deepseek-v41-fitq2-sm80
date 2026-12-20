#!/bin/bash
# Every CPU check of the -sw4 image, inside a throwaway container of that image (no GPU).
# /src is the repo's serve/ directory (read-only); see tools/sw4_cpu_tests.sh for the launch.
set -uo pipefail
V=$(python3 -c 'import importlib.util, pathlib; print(pathlib.Path(importlib.util.find_spec("vllm").origin).parent)')
cp -r /src /tmp/serve && cd /tmp/serve
# test_vision_offload.py wants the vl_model.py the vision patch was written against.
mkdir -p /tmp/pristine/vllm/models/deepseek_v41/nvidia
cp "$V/models/deepseek_v41/nvidia/vl_model.py.orig-vision-offload" /tmp/pristine/vllm/models/deepseek_v41/nvidia/vl_model.py
XDIST=""; python3 -c 'import xdist' 2>/dev/null && XDIST="-n 8"
fail=0
t() {  # label, command...
  local label=$1; shift
  local t0=$SECONDS
  "$@" > /tmp/out.log 2>&1; local rc=$?
  echo "==== [$([ $rc = 0 ] && echo ok || echo FAIL)] $label ($((SECONDS - t0)) s): $(grep -v -E '^W1220|vllm._C|^$' /tmp/out.log | tail -1 | cut -c1-160)"
  if [ $rc != 0 ]; then fail=1; grep -v -E '^W1220|vllm._C' /tmp/out.log | tail -40; fi
}
PY="python3 -m pytest -q -p no:cacheprovider"
echo "image patches: $(cat /opt/fitq-serve/SW4_PATCHES 2>/dev/null || echo 'NOT a -sw4 image')"
for p in engram_fastio shared_topk wo_a_fp8 sm80_gemv_hybrid ampere_one_shot_tp2 vision_offload mm_preprocess_pool; do
  if [ -f /opt/fitq-serve/SW4_PATCHES ]; then t "patch_$p --check (installed image)" python3 "patch_$p.py" --check; fi
done
t "E1 test_engram_fastio.py" $PY test_engram_fastio.py
t "S3 test_shared_topk.py" $PY $XDIST test_shared_topk.py
t "S1 test_wo_a_fp8.py" $PY test_wo_a_fp8.py
t "S2 test_sm80_gemv_hybrid.py" $PY test_sm80_gemv_hybrid.py
t "S4 test_ampere_one_shot_tp2.py" $PY test_ampere_one_shot_tp2.py
t "S4 GPU harness rehearsal on CPU" python3 test_ampere_one_shot_tp2_gpu.py --rehearse
t "V1 test_vision_offload.py" env VLLM_ROOT=/tmp/pristine/vllm $PY $XDIST test_vision_offload.py
t "V1 GPU script dry run on CPU" python3 test_vision_offload_gpu.py --dry-run-cpu
t "V2 test_mm_preprocess_pool.py" $PY $XDIST test_mm_preprocess_pool.py
t "-sw3 test_indexer_workspace.py" $PY test_indexer_workspace.py
t "-sw3 test_dsv41_toolcalls.py" $PY test_dsv41_toolcalls.py
MODS="vllm.models.deepseek_v41.nvidia.quantization vllm.models.deepseek_v41.nvidia.specialized_decode.ampere.attention vllm.models.deepseek_v41.nvidia.specialized_decode.ampere.all_reduce vllm.models.deepseek_v41.common.mm_preprocess vllm.models.deepseek_v41.common.disk_engram vllm.models.deepseek_v41.nvidia.dsv41_vision_offload"
SMOKE='import importlib, sys
for name in sys.argv[1:]:
    importlib.import_module(name)
print("imported", len(sys.argv) - 1, "patched modules")'
t "import smoke, every switch unset" env -u VLLM_DSV41_SHARE_GLOBAL_TOPK -u VLLM_DSV41_WO_A_FP8_GEMM -u VLLM_DSV41_SM80_GEMV_LAYERS -u VLLM_DSV41_AMPERE_ONE_SHOT_TP2 python3 -c "$SMOKE" $MODS
t "import smoke, every switch set" env VLLM_DSV41_SHARE_GLOBAL_TOPK=1 VLLM_DSV41_SHARE_GLOBAL_TOPK_VERIFY=1 VLLM_DSV41_WO_A_FP8_GEMM=1 VLLM_DSV41_SM80_GEMV_LAYERS=fused_wqa_wkv,down_proj VLLM_DSV41_AMPERE_ONE_SHOT_TP2=1 VLLM_DSV41_VISION_OFFLOAD_PREFETCH=1 VLLM_DSV41_MM_PREPROCESS_POOL=1 VLLM_DSV41_ENGRAM_FASTIO=1 VLLM_DSV41_ENGRAM_FASTIO_DECODE=1 \
  python3 -c "$SMOKE" $MODS vllm.models.deepseek_v41.nvidia.dsv41_wo_a_fp8 vllm.models.deepseek_v41.nvidia.dsv41_gemv_hybrid vllm.models.deepseek_v41.nvidia.specialized_decode.ampere.dsv41_shared_topk
[ $fail = 0 ] && echo "SW4-CPU-TESTS: PASS" || echo "SW4-CPU-TESTS: FAIL"
exit $fail
