set -eu
cd /data/wong/vmini-bench/versions/mathlive3/full96
source ../../slimfinal/env.sh
mkdir -p runs
test "$(grep -c ': OK$' model.log)" = 3
cat model.log
grep -Ev '  (dynrun.py|schedule.py)$' ../gqa96/freeze.sha256 | sha256sum --quiet -c -
diff -qr -x __pycache__ ../gqa96/old old
sha256sum runner.py capture.py schedule.py dynrun.py bpool.py dynamic.py quote.so src?/vmini/{*.py,ops.so} src?/csrc/attention.cu audit/{math64-eos,answers}.json >freeze.sha256
date -Is;uptime
nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv
