"""Merge several videos of the same photo (ThinkMerge style): one forward pass per video, then combine the answer token's scores.
  surest   the answer of the most confident video        prob   mean of the probabilities
  logit    mean of the log-probabilities                  = logit averaging, as in ThinkMerge
All from saved answers. The sets of videos are listed once; which one to use is decided on V* and HR-Bench 4K only, ZoomBench is the test."""
import itertools
import json
import os

import numpy as np

import stats as S

Q = "results/Qwen3-VL-8B-Instruct"
V = {"film": ("_erand", ("ask", "vid")), "photo+film": ("_askbig", ("ask", "img4+vid")), "small photo+film": ("_askbig", ("ask", "img+vid")), "photo+close-ups": ("_askbig", ("ask", "img4+crop")), "close-ups": ("_erand", ("ask", "crop")),
     "names: photo+film": ("_askbig", ("one4m", "img4+vid")), "names: small photo+film": ("_askbig", ("one4m", "img+vid")), "names: photo+close-ups": ("_askbig", ("one4m", "img4+crop"))}


def data(b, n):
    D = {k: S.load(f"{Q}{b}{f}.jsonl")[a] for k, (f, a) in V.items()}
    z = {r["qid"]: r for r in map(json.loads, open(f"{Q}{b}_baselines.jsonl")) if r["method"] == "zoomrefine4"}
    gs = S.groups(n, D["film"])
    return D, z, gs


def merge(D, ks, q, how):
    if how == "surest":
        return max((D[k][q] for k in ks), key=lambda r: r["conf"])["correct"]
    L = list(D[ks[0]][q]["dist"])
    P = np.array([[max(D[k][q]["dist"].get(x, 0), 1e-5) for x in L] for k in ks])
    P /= P.sum(1, keepdims=True)
    s = P.mean(0) if how == "prob" else np.log(P).mean(0)
    return float(L[int(s.argmax())] == D[ks[0]][q]["label"])


if __name__ == "__main__":
    T = {n: data(b, n) for b, n in (("", "vstar"), ("_hrbench4k", "hrbench4k"), ("_zoombench", "zoombench"))}
    m = lambda n, f: np.array([np.mean([f(q) for q in g]) for g in T[n][2]])  # noqa: E731
    for n, (D, z, gs) in T.items():
        print(f"{n}: " + "  ".join(f"{k} {100 * m(n, lambda q: D[k][q]['correct']).mean():.1f}" for k in V) + f"  | Zoom-Refine {100 * m(n, lambda q: z[q]['correct']).mean():.1f}")
    sets = {"film, photo+film": ["film", "photo+film"], "film, photo+film, photo+close-ups": ["film", "photo+film", "photo+close-ups"], "own spots, 5 renderings": list(V)[:5], "own spots + name search, 2 films": ["photo+film", "names: photo+film"],
            "film + both photo+film": ["film", "photo+film", "names: photo+film"], "all 8 renderings": list(V)}
    print()
    R = {}
    for s, ks in sets.items():
        for how in ("surest", "prob", "logit"):
            R[(s, how)] = {n: m(n, lambda q: merge(T[n][0], ks, q, how)) for n in T}
            print(f"  {s:36s}{how:7s}" + "  ".join(f"{n} {100 * x.mean():.1f}" for n, x in R[(s, how)].items()))
    best = max(R, key=lambda k: R[k]["vstar"].mean() + R[k]["hrbench4k"].mean())
    print("\nchosen on V* and HR-Bench 4K:", best)
    for n in T:
        x = R[best][n]
        print(f"  {n}: {100 * x.mean():.1f} | over photo+film %+.1f [%+.1f, %+.1f] | over Zoom-Refine %+.1f [%+.1f, %+.1f]" % (*S.boot(x - m(n, lambda q: T[n][0]["photo+film"][q]["correct"])), *S.boot(x - m(n, lambda q: T[n][1][q]["correct"]))))
