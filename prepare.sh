set -eu
cd /data/wong/vmini-bench/versions/mathlive3/gqa96
source ../../slimfinal/env.sh
mkdir -p runs
cp -L ../floor96/{dynrun.py,bpool.py,dynamic.py,schedule.py,quote.so} .
mkdir -p audit
cp ../audit/{answers.json,math64-eos.json} audit/
cp -r ../old .
sha256sum -c ../model.sha256
sha256sum runner.py capture.py schedule.py dynrun.py bpool.py dynamic.py quote.so src?/vmini/{*.py,ops.so} src?/csrc/attention.cu audit/{math64-eos,answers}.json >freeze.sha256
date -Is;uptime
nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv
