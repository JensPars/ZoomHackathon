#!/bin/bash
# VideoChat3 needs transformers 4.57 (its own code gives nonsense with 5.x): the overlay folder goes first on the path, for this job only
cd /work3/monka/Hackt; while pgrep -u $USER -f "jobs/st.sh" >/dev/null; do sleep 3; done
export PYTHONPATH=/work3/monka/Hackt/.overlay_tf
jobs/run1.sh 1 st_smoke python spacetime.py --n 4 --suffix _t --out smoke && jobs/run1.sh 1 st_vc3 python spacetime.py
