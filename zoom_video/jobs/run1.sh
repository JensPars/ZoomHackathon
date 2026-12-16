#!/bin/bash
# run1.sh <gpu> <log> <command...>: one foreground job with the project's environment
G=$1; L=$2; shift 2; cd /work3/monka/Hackt; . /work3/monka/TTAugV2/.venv/bin/activate
CUDA_VISIBLE_DEVICES=$G PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "$@" > logs/$L.log 2>&1
