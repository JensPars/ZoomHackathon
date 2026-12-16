#!/bin/bash
# second pass of the smooth-video test: the two extra controls, then two-frame-rate variants, after the first pass has finished
cd /work3/monka/Hackt; while pgrep -u $USER -f "spacetime.py" >/dev/null; do sleep 5; done
export PYTHONPATH=/work3/monka/Hackt/.overlay_tf
jobs/run1.sh 1 st_vc3_b python spacetime.py --arms photo,stills,stillsh,shuffled,groups,flow --suffix _b
jobs/run1.sh 1 st_vc3_32 python spacetime.py --T 32 --arms photo,stills,held,shuffled,groups,flow --suffix _T32
