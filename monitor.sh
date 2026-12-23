cd /data/wong/vmini-bench/versions/mathlive3/full96
while :;do
  echo "$(date +%s),$(cat /proc/loadavg)" >> load.csv
  nvidia-smi --query-gpu=timestamp,index,uuid,memory.used,utilization.gpu,clocks.sm,temperature.gpu,power.draw,memory.free,memory.total,memory.reserved --format=csv,noheader,nounits
  if [ "$(grep -lE 'failed|done' gpu?.status 2>/dev/null | wc -l)" -eq 4 ];then break;fi
  sleep 5
done
