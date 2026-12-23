#!/bin/bash
set -euo pipefail
cd /data/wong/vmini-bench/versions/mathlive3/v4offline/floor80
source ../../../slimfinal/env.sh
export ARM=$1
case "$ARM" in
 base) g=2; cores=48-63,144-159; original=../base.sha256;;
 fast) g=3; cores=64-95,160-191; original=../profile4/fast.sha256; export V4_CPU_FIRST=64 V4_SMT_OFFSET=96;;
 *) exit 2;;
esac
exec 9>"/tmp/wong-v4-gpu$g.lock"
flock 9
test ! -e "runs/$ARM"
export PYTHONPATH="$(realpath "$ARM/src")" CUDA_VISIBLE_DEVICES="$g" MKL_NUM_THREADS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,large_segment_size_mb:12
trap 'echo "$(date -Is) failed" > "$ARM.status"' ERR
test "$(nvidia-smi -i "$g" --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 300
test "$(grep -c ': OK$' model.log)" = 3
echo "$(date -Is) running" > "$ARM.status"
date -Is;uptime
echo "GPU $g CPU $cores NUMA 1 $PYTHONPATH"
cat model.log
nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv
for p in runner.py schedule.py capture.py bpool.py dynamic.py quote.so audit/{math64-eos,answers}.json;do cmp "$p" "../$p";done
diff -qr -x __pycache__ ../old old
grep -vE '  (dynrun.py|profile4/)' "$original" | sha256sum --quiet -c -
sha256sum runner.py capture.py schedule.py dynrun.py bpool.py dynamic.py quote.so "$ARM/extras.py" "$ARM"/src/vmini/{*.py,*.so} "$ARM"/src/csrc/{*.cu,*.cuh,marlin.patch} audit/{math64-eos,answers}.json >"$ARM.sha256"
cat "$ARM.sha256"
numactl --physcpubind="$cores" --membind=1 python -Bu runner.py V3 80 "runs/$ARM"
date -Is
echo "$(date -Is) done" > "$ARM.status"
