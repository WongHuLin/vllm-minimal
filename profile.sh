set -euo pipefail
cd /data/wong/vmini-bench/versions/mathlive3/v4offline/floor80
source ../../../slimfinal/env.sh
export ARM=base PYTHONPATH="$(realpath base/src)" CUDA_VISIBLE_DEVICES=1 MKL_NUM_THREADS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,large_segment_size_mb:12
exec 9>/tmp/wong-v4-gpu1.lock
flock 9
test "$(nvidia-smi -i 1 --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 300
test ! -e runs/trace1base
cp ../profile4/activity.so profile4/
date -Is;uptime; nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv
sha256sum --quiet -c base.sha256
sha256sum profile4/*
echo running >trace1base.status
trap 'echo failed > trace1base.status' ERR
numactl --physcpubind=24-47,120-143 --membind=0 python -Bu profile4/trace.py V3 80 runs/trace1base
g++ -std=c++17 -O3 profile4/reduce.cpp -o profile4/reduce
(cd runs/trace1base
 python -c 'import json;t=json.load(open("ticks.json"));assert t["rc"]==0;print(*[r[0] for r in t["ticks"]],t["finish"],sep="\n")' >boundary.txt
 ../../profile4/reduce
 sha256sum gpu.bin sync.bin layers.bin *.json rows.bin logits.csv steps.csv > trace.sha256)
python -B profile4/summarize_layers.py trace1base
cmp runs/base/rows.bin runs/trace1base/rows.bin
cmp runs/base/logits.csv runs/trace1base/logits.csv
echo done >trace1base.status
date -Is
