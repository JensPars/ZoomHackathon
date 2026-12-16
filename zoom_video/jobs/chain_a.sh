#!/bin/bash
cd /work3/monka/Hackt
for M in 2B 8B 4B; do jobs/run1.sh 1 views_$M python many_views.py --model Qwen/Qwen3-VL-$M-Instruct; done
