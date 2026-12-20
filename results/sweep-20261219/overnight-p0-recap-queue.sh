#!/usr/bin/env bash
# Second capture on the same diagnostic boot: the first one had foreign requests in it.
cd /home/alex/dsv41-a100-qual-20261125/work/sweep-20261219
R=results; P=/home/alex/dsv41-a100-qual-20261125/cache-fitq/vllm-prof
for i in 1 2 3 4 5 6 7 8 9 10 11 12; do
  n=$(curl -s -m 5 localhost:18141/metrics | awk '/^vllm:num_requests_(running|waiting)\{/ {s+=$NF} END {print s+0}')
  [ "${n%.*}" = 0 ] && break; sleep 5
done
echo "in flight before c1b: $n"
python3 tools/decode_profile.py --label overnight-p0 --prefix c1b --conc 1 --iters 120 --out $R/overnight-p0-profile-c1b.json
python3 tools/decode_profile.py --label overnight-p0 --prefix c4b --conc 4 --iters 60 --out $R/overnight-p0-profile-c4b.json
cp $P/c1b_* $P/c4b_* /tmp/overnight-p0-prof/ && echo RECAP-COPIED
echo RECAP-DONE
