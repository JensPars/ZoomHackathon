#!/bin/sh
#BSUB -n 4
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=20GB]"
#BSUB -J hackt_worker
#BSUB -o /work3/monka/Hackt/logs/lsf_%J.out
# One batch GPU working through jobs/queue.txt (same lines and checkpoints as jobs/worker.sh). Ends when the queue is empty.
# LSF picks the GPU: CUDA_VISIBLE_DEVICES is never set here. Submit: bsub -q gpuh100 -W 24:00 < jobs/worker_lsf.sh   (p1: -W 72:00)
cd /work3/monka/Hackt; . /work3/monka/TTAugV2/.venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True GPU_UTIL=0.85
RUN=jobs/running_lsf$LSB_JOBID.txt; trap 'cat $RUN >> jobs/queue.txt; rm -f $RUN; exit 1' TERM INT USR2
nvidia-smi --query-gpu=name,memory.total --format=csv
while true; do
  until mkdir jobs/queue.lockdir 2>/dev/null; do sleep 1; done      # works across hosts
  grep -m1 '|' jobs/queue.txt > $RUN; [ -s $RUN ] && sed -i '0,/|/{/|/d}' jobs/queue.txt
  rmdir jobs/queue.lockdir
  [ -s $RUN ] || { rm -f $RUN; echo "queue empty"; exit 0; }
  NAME=$(cut -d'|' -f1 $RUN | tr -d ' '); CMD=$(cut -d'|' -f2- $RUN)
  for TRY in 1 2 3; do
    echo "=== $(date +%H:%M:%S) lsf$LSB_JOBID try $TRY: $CMD" >> logs/$NAME.log
    bash -c "$CMD" >> logs/$NAME.log 2>&1 & wait $!; RC=$?
    [ $RC -eq 0 ] && break; sleep 15
  done
  echo "$(date +%m-%d_%H:%M) lsf rc=$RC tries=$TRY $NAME" >> jobs/done.txt
done
