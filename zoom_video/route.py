"""One place -> film it. Several places -> think first. All versions of the second branch, from pf.py runs with --think (suffix _think), any benchmark."""
import json
import os
import sys

import numpy as np

import stats as S

REF = {"hrbench4k": "hrbench4k", "vstar": "vstar", "zoombench": "zoombench"}


def load(b, m="Qwen3-VL-8B-Instruct"):
    p = f"results/{m}_pf_{b}_think"
    part = not os.path.exists(p + ".jsonl")
    D, box = {}, {}
    for line in open(p + (".partial.jsonl" if part else ".jsonl")):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            break
        if "arm" in r:
            D.setdefault(r["arm"], {})[r["qid"]] = r
            if "A" in r:
                box[r["qid"]] = r["A"] or r["N"]
    qs = [q for q in D["photo"] if all(q in D[k] for k in D)]
    gs = [g for g in S.groups(b, qs) if not b.startswith("hr") or len(g) == 4]
    return D, box, gs, part


def merge(D, ks, q):
    L = list(D[ks[0]][q]["dist"])
    P = np.array([[max(D[k][q]["dist"][c], 1e-5) for c in L] for k in ks])
    return float(L[int(np.log(P / P.sum(1, keepdims=True)).mean(0).argmax())] == D[ks[0]][q]["label"])


V = {"film only (A)": ["A"], "think photo": ["think:photo#0"], "think photo x2": ["think:photo#0", "think:photo#1"], "think photo+film": ["think:A#0"], "think photo+film x2": ["think:A#0", "think:A#1"],
     "think photo + think film": ["think:photo#0", "think:A#0"], "both x2": ["think:photo#0", "think:photo#1", "think:A#0", "think:A#1"], "A + think photo+film": ["A", "think:A#0"], "A + both": ["A", "think:photo#0", "think:A#0"]}

if __name__ == "__main__":
    for b in sys.argv[1:] or REF:
        if not any(os.path.exists(f"results/Qwen3-VL-8B-Instruct_pf_{b}_think{x}") for x in (".jsonl", ".partial.jsonl")):
            continue
        D, box, gs, part = load(b)
        m = lambda f: np.array([np.mean([f(q) for q in g]) for g in gs])  # noqa: E731
        base = m(lambda q: D["A"][q]["correct"])
        two = np.mean([len(box[q]) >= 2 for g in gs for q in g])
        print(f"\n{b}{' (PARTIAL)' if part else ''}: {len(gs)} questions, several places on {100 * two:.0f}% | photo {100 * m(lambda q: D['photo'][q]['correct']).mean():.1f} | film {100 * base.mean():.1f}")
        for n, ks in V.items():
            if not all(k in D for k in ks):
                continue                                  # runs with one reasoning per question
            a, r = m(lambda q: merge(D, ks, q)), m(lambda q: merge(D, ks if len(box[q]) >= 2 else ["A"], q))
            print(f"   {n:26s} always {100 * a.mean():5.1f} | only for several places {100 * r.mean():5.1f}  minus film %+.1f [%+.1f, %+.1f]" % S.boot(r - base))
