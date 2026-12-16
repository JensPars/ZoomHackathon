#!/bin/bash
# pause_gpu.sh <gpu>: stop both worker slots of a GPU and their jobs; the claimed lines stay, so restarting the workers resumes them
cd /work3/monka/Hackt; G=$1; K() { for c in $(ps -o pid= --ppid $1); do K $c; done; kill $1 2>/dev/null; }
for W in $(ps -u $USER -o pid,args | awk -v g=$G '$2=="/bin/bash" && $3=="jobs/worker.sh" && $4==g {print $1}'); do C=$(ps -o pid= --ppid $W); kill $W; for c in $C; do K $c; done; done
sleep 12
for E in $(ps -u $USER -o pid,ppid,args | awk '/VLLM::EngineCore/ && $2==1 {print $1}'); do [ "$(readlink /proc/$E/cwd)" = "/work3/monka/Hackt" ] && kill -9 $E; done; sleep 2
nvidia-smi -i $G --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
