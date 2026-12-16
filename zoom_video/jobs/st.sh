#!/bin/bash
cd /work3/monka/Hackt
jobs/run1.sh 1 st_smoke python spacetime.py --n 4 --suffix _t --out smoke && jobs/run1.sh 1 st_vc3 python spacetime.py
jobs/run1.sh 1 st_vl_smoke python spacetime.py --model LanguageBind/Video-LLaVA-7B-hf --n 4 --suffix _t --out smoke && jobs/run1.sh 1 st_vl python spacetime.py --model LanguageBind/Video-LLaVA-7B-hf
