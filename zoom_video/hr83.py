"""HR-Bench 4K: which answers, merged over the 4 option orders, help on questions about several objects? Saved answers only."""
import collections
import itertools
import json
import re

import numpy as np

import bench
import final_numbers as F
import stats as S

Q = "results/Qwen3-VL-8B-Instruct_hrbench4k"
its = {i["qid"]: i for i in bench.load("hrbench4k", 0)}
OPT = {q: {k: v.strip().lower() for k, v in re.findall(r"^\(([A-K])\) (.+)$", its[q]["text"], re.M)} for q in its}
D, gs, _ = F.load("hrbench4k")
A, E, U = S.load(Q + "_askbig.jsonl"), S.load(Q + "_erand.jsonl"), S.load(Q + "_erase.jsonl")
X = {"PF": D["ours"], "names": A[("one4m", "img4+vid")], "film": E[("ask", "vid")], "photo": U[("none", "img4")], "crops": A[("ask", "img4+crop")], "ncrops": A[("one4m", "img4+crop")], "small": A[("ask", "img+vid")], "nsmall": A[("one4m", "img+vid")]}
for line in open(Q + "_multi.jsonl"):
    r = json.loads(line)
    if "arm" in r:
        X.setdefault("m:" + r["arm"], {})[r["qid"]] = r
cross = np.array([its[g[0]]["cat"] == "cross" for g in gs])
LP = {}
for k, d in X.items():
    LP[k] = []
    for g in gs:
        keys = sorted(set(OPT[g[0]].values()))
        s = {t: [] for t in keys}
        for q in g:
            v = {c: max(p, 1e-5) for c, p in d[q]["dist"].items()}
            z = sum(v.values())
            for c, p in v.items():
                s.setdefault(OPT[q][c], []).append(np.log(p / z))
        LP[k].append({t: np.mean(v) for t, v in s.items() if v})
GT = [OPT[g[0]][its[g[0]]["label"]] for g in gs]


def acc(ks):
    out = []
    for i in range(len(gs)):
        s = collections.defaultdict(float)
        for k in ks:
            for t, v in LP[k][i].items():
                s[t] += v
        out.append(float(max(s, key=s.get) == GT[i]))
    return np.array(out)


if __name__ == "__main__":
    one = {k: np.array([np.mean([X[k][q]["correct"] for q in g]) for g in gs]) for k in X}
    for k in X:
        a = acc([k])
        print(f"{k:18s} one order {100 * one[k].mean():5.1f} (single {100 * one[k][~cross].mean():.1f}, cross {100 * one[k][cross].mean():.1f}) | 4 orders {100 * a.mean():5.1f} (single {100 * a[~cross].mean():.1f}, cross {100 * a[cross].mean():.1f})")
    films = [k for k in X if k.startswith("m:ask@") or k.startswith("m:names@")]
    think = [k for k in X if k.startswith("m:think")]
    for n, ks in {"8 films": films, "8 films + PF": films + ["PF"], "PF + names": ["PF", "names"], "think films": [k for k in think if "photo" not in k], "think all": think, "PF + think films": ["PF"] + [k for k in think if "photo" not in k], "everything": list(X)}.items():
        a = acc(ks)
        print(f"4 orders, {n:18s} {100 * a.mean():.1f} (single {100 * a[~cross].mean():.1f}, cross {100 * a[cross].mean():.1f})")
