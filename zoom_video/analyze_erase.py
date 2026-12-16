"""Counterfactual evidence: score(option) = log p(option | zoom tour) - alpha * log p(option | photo with the pointed regions blurred away).
alpha is chosen on V* and HR-Bench 4K and tested on ZoomBench. Also: how often does erasing the region change the answer, and what does that tell?"""
import json
import os

import numpy as np

import stats as S

Q = "results/Qwen3-VL-8B-Instruct"
SETS = [(b, n) for b, n in (("", "vstar"), ("_hrbench4k", "hrbench4k"), ("_zoombench", "zoombench")) if os.path.exists(f"{Q}{b}_erase.jsonl")]
D = {}
for b, n in SETS:
    R = S.load(f"{Q}{b}_erase.jsonl")
    D[n] = dict(T=R[("ask", "img4+vid")], E=R[("ask", "img4+erase")], P=R[("none", "img4")], gs=S.groups(n, R[("ask", "img4+vid")]))
lg = lambda r, k: np.log(max(r["dist"].get(k, 0), 1e-6))  # noqa: E731


def right(n, q, al):
    T, E_ = D[n]["T"][q], D[n]["E"][q]
    s = {k: lg(T, k) - al * lg(E_, k) for k in T["dist"]}
    return float(max(s, key=s.get) == T["label"])


m = lambda n, f: np.array([np.mean([f(q) for q in g]) for g in D[n]["gs"]])  # noqa: E731
AL = [0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0]
for n in D:
    T, E_, P = D[n]["T"], D[n]["E"], D[n]["P"]
    print(f"\n{n}: photo {100 * m(n, lambda q: P[q]['correct']).mean():.1f} | photo with the evidence erased {100 * m(n, lambda q: E_[q]['correct']).mean():.1f} | tour {100 * m(n, lambda q: T[q]['correct']).mean():.1f}")
    ch = [q for q in T if E_[q]["pred"] != P[q]["pred"]]
    st = [q for q in T if E_[q]["pred"] == P[q]["pred"]]
    print(f"   erasing changes the photo's answer on {100 * len(ch) / len(T):.0f}%; tour right when it changes {100 * np.mean([T[q]['correct'] for q in ch]):.1f}, when it does not {100 * np.mean([T[q]['correct'] for q in st]):.1f}")
    print("   alpha: " + "  ".join(f"{al}: {100 * m(n, lambda q: right(n, q, al)).mean():.1f}" for al in AL))
tune = [n for n in ("vstar", "hrbench4k") if n in D]
if tune and "zoombench" in D:
    best = max(AL, key=lambda al: np.mean([m(n, lambda q: right(n, q, al)).mean() for n in tune]))
    x = m("zoombench", lambda q: right("zoombench", q, best)) - m("zoombench", lambda q: D["zoombench"]["T"][q]["correct"])
    print(f"\nalpha from {tune}: {best}; on ZoomBench %+.1f [%+.1f, %+.1f] over the tour alone" % S.boot(x))
