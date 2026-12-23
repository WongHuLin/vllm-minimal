#!/bin/bash
set -euo pipefail
cd /data/wong/vmini-bench/versions/mathlive3/full96
source ../../slimfinal/env.sh
g=$1
case "$g" in
0) cores=0-23,96-119;node=0;order=1;;
1) cores=24-47,120-143;node=0;order=2;;
2) cores=48-71,144-167;node=1;order=0;;
3) cores=72-95,168-191;node=1;order=3;;
esac
export CUDA_VISIBLE_DEVICES="$g" MKL_NUM_THREADS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,large_segment_size_mb:12
trap 'echo "$(date -Is) failed $name" > "gpu$g.status"' ERR
for v in $order; do
  name=g$g-V$v
  slots=96; if [ "$v" = 0 ];then slots=128; fi
  export PYTHONPATH="$PWD/src$v"
  echo "$(date -Is) running $name" > "gpu$g.status"
  {
    date -Is;uptime
    nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv
    echo "GPU $g CPU $cores NUMA $node $PYTHONPATH"
    sha256sum -c freeze.sha256
    cat freeze.sha256
    test "$(nvidia-smi -i "$g" --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 300
    numactl --physcpubind="$cores" --membind="$node" python -Bu runner.py "V$v" "$slots" "runs/$name"
    date -Is
  } >"$name.log" 2>&1
  sleep 3
done
echo "$(date -Is) done $order" > "gpu$g.status"
