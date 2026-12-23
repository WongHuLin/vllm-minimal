set -eu
cd /data/wong/vmini-bench/versions/mathlive3/v4offline/floor80
source ../../../slimfinal/env.sh
g++ -std=c++17 -O3 profile4/reduce.cpp -o profile4/reduce
(cd runs/trace1base; sha256sum -c trace.sha256; ../../profile4/reduce)
python -B profile4/summarize_layers.py trace1base
cmp runs/base/rows.bin runs/trace1base/rows.bin
cmp runs/base/logits.csv runs/trace1base/logits.csv
echo verified >trace1base.status
