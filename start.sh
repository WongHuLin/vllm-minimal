set -eu
cd /data/wong/vmini-bench/versions/mathlive3/v4offline/floor80
if [ ! -f monitor.pid ] || ! kill -0 "$(cat monitor.pid)" 2>/dev/null;then
  nohup bash monitor.sh </dev/null >>monitor.csv 2>&1 & echo $! >monitor.pid
fi
for arm in "$@"; do
  test ! -e "$arm.status"
  nohup bash run.sh "$arm" </dev/null >"$arm.log" 2>&1 & echo $! >"$arm.pid"
done
