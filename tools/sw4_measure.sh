#!/usr/bin/env bash
# One lean measurement pass against the live engine (runs on the serving host). The same
# pass measures the -sw3 baseline and every -sw4 window, so the before/after table compares
# like with like.
#
#   sw4_measure.sh <label> [decode,prefill,vision,accuracy,stress]   (default: decode,prefill,vision)
#
# decode    tools/sweep_bench.py solo (T=0.7 and greedy) + c=4, repeated up to 5 times until both
#           solo sections report foreign_token_share < 0.05 (the Hindsight worker also uses
#           this engine). The clean run is copied to <label>-bench.json; if none is clean the
#           run with the least foreign traffic is copied and the summary says so.
#           Then tools/conc_decode_bench.py: c=4 greedy, 4 repetitions of 800 tokens per stream
#           (section name `c4` runs this part alone).
# prefill   tools/prefill_probe.py code:30,code:150 on fresh files (cold Engram rows), then
#           twice more on the same files (hot).
# vision    tools/vision_bench.py latency at 1/4/8 images, three passes (the first image
#           request after a boot pays a one-time cost).
# accuracy  tools/vision_bench.py accuracy through the router.
# stress    tools/sweep_stress.py.
set -uo pipefail
L="${1:?label}"; SECTIONS="${2:-decode,prefill,vision}"
cd /home/alex/dsv41-a100-qual-20261125/work/sweep-20261219
R=results; C="--corpus vllm035-vo1-py.tgz --token-cache $R/balance-tokcache.json"
has() { case ",$SECTIONS," in *",$1,"*) return 0 ;; *) return 1 ;; esac; }
share() { python3 -c '
import json, sys
d = json.load(open(sys.argv[1]))
print(max(d.get("spec_decode_" + k, {}).get("foreign_token_share", 1.0) for k in ("solo", "greedy")))' "$1" 2>/dev/null || echo 1.0; }

echo "$(date -u +%H:%M:%S) [$L] measure start: $SECTIONS; image $(docker inspect -f '{{.Config.Image}}' deepseek-hosted 2>/dev/null)"
if has decode; then
  best=""; best_share=9
  for i in 1 2 3 4 5; do
    python3 tools/sweep_bench.py --label "$L-run$i" --out "$R/$L-bench-run$i.json" --skip prefill,vision 2>&1 | grep -E "spec |c=4"
    s=$(share "$R/$L-bench-run$i.json")
    if python3 -c "import sys; sys.exit(0 if float('$s') < float('$best_share') else 1)"; then best="$R/$L-bench-run$i.json"; best_share=$s; fi
    if python3 -c "import sys; sys.exit(0 if float('$s') < 0.05 else 1)"; then break; fi
    echo "[$L] run $i had foreign_token_share $s; repeating after 30 s"; sleep 30
  done
  cp "$best" "$R/$L-bench.json"
  echo "[$L] decode: kept $best (max foreign_token_share $best_share)"
fi
if has decode || has c4; then
  python3 tools/conc_decode_bench.py --label "$L" --out "$R/$L-c4.json" 2>&1 | tail -5
fi
if has prefill; then
  for pass in fresh hot hot2; do
    python3 tools/prefill_probe.py --label "$L-$pass" $C --out "$R/$L-prefill-$pass.json" --stream-tag="$L" --arms code:30,code:150 2>&1 | tail -4
  done
fi
if has vision; then
  for pass in 1 2 3; do
    python3 tools/vision_bench.py --label "$L-vision-lat$pass" --sections latency --out "$R/$L-vision-lat$pass.json" 2>&1 | tail -5
  done
fi
if has accuracy; then
  python3 tools/vision_bench.py --label "$L-vision-acc" --sections accuracy --out "$R/$L-vision-acc.json" 2>&1 | tail -6
fi
if has stress; then
  python3 tools/sweep_stress.py --label "$L-stress" --out "$R/$L-stress.json" 2>&1 | tail -8
fi
python3 tools/boot_report.py --out "$R/$L-boot-after.json" > /dev/null 2>&1 || true
echo "[$L] log errors: $(docker logs deepseek-hosted 2>&1 | grep -c -E 'out of memory|OutOfMemory|Traceback|CUDA error')"
echo "[$L] engine $(curl -s -m 5 -o /dev/null -w '%{http_code}' localhost:18141/health) router $(curl -s -m 5 -o /dev/null -w '%{http_code}' localhost:8012/health)"
echo "$(date -u +%H:%M:%S) [$L] MEASURE-DONE"
