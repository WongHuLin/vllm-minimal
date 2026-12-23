cd /data/wong/vmini-bench/versions/mathlive3/v4offline/floor80
while :;do
  echo "$(date +%s),$(cat /proc/loadavg)" >> load.csv
  nvidia-smi --query-gpu=timestamp,index,uuid,memory.used,utilization.gpu,clocks.sm,temperature.gpu,power.draw,memory.free,memory.total,memory.reserved --format=csv,noheader,nounits
  if grep -qE "done|failed" base.status 2>/dev/null && grep -qE "done|failed" fast.status 2>/dev/null; then break; fi
  sleep 5
done
