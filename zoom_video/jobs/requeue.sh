#!/bin/bash
# requeue.sh <job name> : stop a running job and its worker slot, then restart the slot (the job is dropped; add a new line to the queue yourself)
cd /work3/monka/Hackt
F=$(grep -l "^$1 |" jobs/running_gpu*.txt) || { echo "not running: $1"; exit 1; }
ID=$(basename $F .txt | sed 's/running_gpu//'); G=${ID:0:1}; SL=${ID:1}
W=$(ps -u $USER -o pid,args | awk -v s="jobs/worker.sh $G${SL:+ $SL}" '$2=="/bin/bash" && substr($0, index($0,"jobs/worker.sh"))==s {print $1}')
[ $(echo $W | wc -w) = 1 ] || { echo "worker not unique: $W"; exit 1; }
C=$(ps -o pid= --ppid $W); kill $W; K() { for c in $(ps -o pid= --ppid $1); do K $c; done; kill $1 2>/dev/null; }; for c in $C; do K $c; done
for c in $(ps -u $USER -o pid,ppid,args | awk '$2==1 && /vstar_zoom.py|refine_loc.py|jobs\/(pipe|ask|askn)/ && !/awk/ {print $1}'); do K $c; done
sleep 8; pgrep -u $USER -f "jobs/ask" -P 1 -a; : > $F; nohup jobs/worker.sh $G $SL >/dev/null 2>&1 & echo "restarted slot $ID"
