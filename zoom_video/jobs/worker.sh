#!/bin/bash
# usage: nohup jobs/worker.sh <gpu> [slot] >/dev/null 2>&1 &     Runs jobs/queue.txt on one GPU, first line first.
# A line is "name | command"; log: logs/<name>.log. $GPU_UTIL = share of the GPU that is free right now (other users share it).
# The claimed line stays in jobs/running_gpu<gpu>.txt until it ends, so after a walltime kill the restarted worker runs it again
# (the scripts resume from their checkpoints). A failed job is retried twice. Finished jobs: jobs/done.txt with the exit code.
G=$1; SLOT=$2; cd /work3/monka/Hackt; . /work3/monka/TTAugV2/.venv/bin/activate
export CUDA_VISIBLE_DEVICES=$G PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
RUN=jobs/running_gpu$G$SLOT.txt; touch jobs/queue.txt
while true; do
  if [ ! -s $RUN ]; then
    until mkdir jobs/queue.lockdir 2>/dev/null; do sleep 1; done
    grep -m1 '|' jobs/queue.txt > $RUN; [ -s $RUN ] && sed -i '0,/|/{/|/d}' jobs/queue.txt
    rmdir jobs/queue.lockdir
  fi
  if [ ! -s $RUN ]; then sleep 10; continue; fi
  NAME=$(cut -d'|' -f1 $RUN | tr -d ' '); CMD=$(cut -d'|' -f2- $RUN)
  for TRY in 1 2 3; do
    for E in $(ps -u $USER -o pid,ppid,args | awk '/VLLM::EngineCore/ && $2==1 {print $1}'); do      # engines left behind by a killed run
      [ "$(readlink /proc/$E/cwd)" = "/work3/monka/Hackt" ] && kill -9 $E
    done
    while true; do
      FREE=$(nvidia-smi -i $G --query-gpu=memory.free --format=csv,noheader,nounits)
      [ "$FREE" -gt 30000 ] && break; sleep 20
      for E in $(ps -u $USER -o pid,ppid,args | awk '/VLLM::EngineCore/ && $2==1 {print $1}'); do
        [ "$(readlink /proc/$E/cwd)" = "/work3/monka/Hackt" ] && kill -9 $E
      done
    done
    export GPU_UTIL=$(awk -v f=$FREE 'BEGIN{u=f/81559-0.05; if(u>0.45)u=0.45; printf "%.2f", u}')
    echo "=== $(date +%H:%M:%S) gpu$G util $GPU_UTIL try $TRY: $CMD" >> logs/$NAME.log
    bash -c "$CMD" >> logs/$NAME.log 2>&1; RC=$?
    [ $RC -eq 0 ] && break; sleep 15
  done
  echo "$(date +%m-%d_%H:%M) gpu$G rc=$RC tries=$TRY $NAME" >> jobs/done.txt
  : > $RUN
done
