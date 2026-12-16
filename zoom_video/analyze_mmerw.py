"""The three tests fixed in PREREG_mmerw.md. Questions about the same photo (equal image bytes) are resampled together. usage: python analyze_mmerw.py 8B"""
import collections
import hashlib
import json
import sys

import numpy as np

import stats as S

M = sys.argv[1]
Q = f"results/Qwen3-VL-{M}-Instruct_mmerw"
its = {x["qid"]: x for x in map(json.loads, open("benchdata/mmerw/items.jsonl"))}
A, U = S.load(Q + "_askbig.jsonl"), S.load(Q + "_upsample.jsonl", Q + "_upsample2.jsonl")
Z = {r["qid"]: r for r in map(json.loads, open(Q + "_baselines.jsonl")) if r["method"] == "zoomrefine4"}
tour, crop = A[("ask", "img4+vid")], A[("ask", "img4+crop")]
assert len(tour) == len(crop) == len(Z) == len(its)
ready = all(len(U.get(("none", k), {})) == len(its) for k in ("img4", "imgfull", "imgup16"))     # each test is reported once its data is complete
by = collections.defaultdict(list)
for q, it in its.items():
    by[hashlib.md5(open(it["path"], "rb").read()).hexdigest()].append(q)
gs = list(by.values())
rng = np.random.default_rng(0)


def test(x, y):
    """Mean difference per question; whole photos are resampled."""
    s, n = np.array([sum(x[q]["correct"] - y[q]["correct"] for q in g) for g in gs], float), np.array([len(g) for g in gs], float)
    i = rng.integers(0, len(gs), (10000, len(gs)))
    return 100 * s.sum() / n.sum(), *np.percentile(100 * s[i].sum(1) / n[i].sum(1), [2.5, 97.5])


acc = lambda D: 100 * np.mean([r["correct"] for r in D.values()])  # noqa: E731
plain = {k: acc(U[("none", k)]) for k in ("img4", "imgfull", "imgup16")} if ready else {}
b = max(plain, key=plain.get) if ready else None
print(f"MME-RealWorld-Lite {M}: {len(its)} questions, {len(gs)} photos | plain " + "  ".join(f"{k} {v:.1f}" for k, v in plain.items()) + f" -> best {b}")
print(f"answer, point, zoom {acc(tour):.1f} | close-ups {acc(crop):.1f} | Zoom-Refine {acc(Z):.1f}")
for n, y in (("Test 1 (primary): minus the best plain photo", U[("none", b)] if ready else None), ("Test 2: minus Zoom-Refine", Z), ("Test 3: tour minus close-ups", crop)):
    if y is None:
        print(f"  {n:46s} still running")
        continue
    d, lo, hi = test(tour, y)
    print(f"  {n:46s} {d:+.1f} [{lo:+.1f}, {hi:+.1f}]  {'PASSED' if lo > 0 else 'not passed'}")
