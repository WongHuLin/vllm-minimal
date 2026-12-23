set -eu
cd /data/wong/vmini-bench/versions/mathlive3/full96
test ! -e gpu0.status
test "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits|awk '$1<300{n++}END{print n}')" = 4
for g in 0 1 2 3; do
  nohup bash run.sh "$g" </dev/null > "gpu$g.console" 2>&1 & echo $! > "gpu$g.pid"
done
nohup bash monitor.sh </dev/null >monitor.csv 2>&1 & echo $! > monitor.pid
