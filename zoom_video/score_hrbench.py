"""HR-Bench scores for a vstar_zoom.py run, per (arm, box source): accuracy over all rows and per task
(single = FSP, fine-grained single-instance; cross = FCP, cross-instance), the mean of the two (HR-Bench's "Avg"),
and the circular score (a question counts only when all 4 option rotations are answered correctly).

usage: python score_hrbench.py --data data/hrbench4k_vstar --results results/<model>_hrbench4k.jsonl
"""
import argparse
import json

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--results", required=True)
a = ap.parse_args()

meta = {}
for line in open(f"{a.data}/test_questions.jsonl"):
    d = json.loads(line)
    meta[d["question_id"]] = (d["image"], d["question"])

by = {}
for line in open(a.results):
    r = json.loads(line)
    by.setdefault((r["arm"], r["src"]), {})[r["qid"]] = r

lines = [f"# HR-Bench {a.data.rstrip('/').split('/')[-1]}  {a.results}",
         f"{'arm':10s} {'box':6s} {'FSP':>5s} {'FCP':>5s} {'avg':>5s} {'all':>5s} {'circ':>5s} {'n':>4s} {'tok':>6s}"]
for (arm, src), d in by.items():
    rows = list(d.values())
    acc = {c: 100 * np.mean([r["correct"] for r in rows if r["cat"] == c]) for c in ("single", "cross")}
    groups = {}
    for r in rows:
        groups.setdefault(meta[r["qid"]], []).append(r["correct"])
    circ = 100 * np.mean([all(g) for g in groups.values()])
    lines.append(f"{arm:10s} {src:6s} {acc['single']:5.1f} {acc['cross']:5.1f} {(acc['single'] + acc['cross']) / 2:5.1f} "
                 f"{100 * np.mean([r['correct'] for r in rows]):5.1f} {circ:5.1f} {len(rows):4d} {np.mean([r['ptok'] for r in rows]):6.0f}")
out = a.results.replace(".jsonl", "_hrbench.txt")
open(out, "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
