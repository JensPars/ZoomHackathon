"""The comparisons fixed in PREREG_zoombench.md. usage: python analyze_zoombench.py 8B"""
import sys

import numpy as np

import stats as S

M = sys.argv[1]
R = S.load(f"results/Qwen3-VL-{M}-Instruct_zoombench_loc.jsonl")
qs = sorted(R[("none", "img4")], key=int)
c = lambda k: np.array([R[k][q]["correct"] for q in qs], float)  # noqa: E731
best = lambda ks: np.array([S.select(R, ks, q)["correct"] for q in qs], float)  # noqa: E731
plain = {k: c(("none", k)) for k in ("img", "img4", "imgfull", "imgup16")}
b = max(("img4", "imgfull", "imgup16"), key=lambda k: plain[k].mean())
print(f"ZoomBench {M}, {len(qs)} questions. plain: " + "  ".join(f"{k} {100 * v.mean():.1f}" for k, v in plain.items()) + f"  -> baseline {b}")
N, C, V, T = ("none", "img4"), ("one4m", "img+crop"), ("one4m", "img+vid"), ("tiles", "img+vid")
tests = {"PRIMARY search-and-check (enlarged photo / tiles video)": best([("none", "imgup16"), T]), "earlier primary: tiles video": c(T), "secondary: zoom-select": best([N, C, V]),
         "(arm) one-shot crop": c(C), "(arm) one-shot video": c(V), "(arm) tiles crop": c(("tiles", "img+crop"))}
for n, x in tests.items():
    d, lo, hi = S.boot(x - plain[b])
    print(f"  {n:58s} {100 * x.mean():.1f}  {d:+.1f} [{lo:+.1f}, {hi:+.1f}]  {'CONFIRMED' if lo > 0 and not n.startswith('(') else ''}")
