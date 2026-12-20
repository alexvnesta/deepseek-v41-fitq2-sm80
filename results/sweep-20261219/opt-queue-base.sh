#!/usr/bin/env bash
# Optimization sprint: baseline on the live point E boot (no restart).
cd /home/alex/dsv41-a100-qual-20261125/work/sweep-20261219
R=results; C="--corpus vllm035-vo1-py.tgz --token-cache $R/balance-tokcache.json"
python3 tools/boot_report.py --out $R/opt-base-boot.json > /dev/null 2>&1
python3 tools/sweep_bench.py --label opt-base --out $R/opt-base-bench.json
echo BASE-BENCH-DONE
python3 tools/engram_pagecache.py --report --out $R/opt-base-pagecache.json
python3 tools/prefill_probe.py --label opt-base-fresh $C --out $R/opt-base-prefill-fresh.json --stream-tag=o1 --arms code:30,code:150,code:300
python3 tools/prefill_probe.py --label opt-base-hot $C --out $R/opt-base-prefill-hot.json --stream-tag=o1 --arms code:30,code:150,code:300,repeat:30
echo BASE-HOT-DONE
python3 tools/engram_pagecache.py --evict --out $R/opt-base-pagecache-evict.json
python3 tools/prefill_probe.py --label opt-base-evicted $C --out $R/opt-base-prefill-evicted.json --stream-tag=o1 --arms code:30,code:150,code:300
python3 tools/sweep_bench.py --label opt-base-2 --out $R/opt-base-bench-2.json --skip prefill,concurrent,vision
echo QUEUE-BASE-DONE
