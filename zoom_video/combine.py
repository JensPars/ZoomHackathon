"""Which combinations of the answers we already have are better than Point and Film alone? 8B, saved answers.
A rule is chosen on two benchmarks and scored on the third, so no rule is credited on the data that picked it."""
import itertools
import json

import numpy as np

import stats as S

Q = "results/Qwen3-VL-8B-Instruct"
T = {}
for b, n in (("", "vstar"), ("_zoombench", "zoombench"), ("_hrbench4k", "hrbench4k")):
    A, E = S.load(f"{Q}{b}_askbig.jsonl"), S.load(f"{Q}{b}_erand.jsonl")
    M = {}
    for line in open(f"{Q}{b}_multi.jsonl") if n != "zoombench" else []:
        r = json.loads(line)
        if "arm" in r:
            M.setdefault(r["arm"], {})[r["qid"]] = r
    P = S.load(f"{Q}{b}_erase.jsonl")[("none", "img4")]
    fd = {q: r["found"] for q, r in json.load(open("boxes/Qwen3-VL-8B-Instruct/" + (n + "/" if b else "") + "ask_4m.json"))["res"].items()}
    a, o = A[("ask", "img4+vid")], A[("one4m", "img4+vid")]
    D = dict(PF={q: a[q] if fd[q] else o[q] for q in a}, names=o, film=E[("ask", "vid")], crops=A[("ask", "img4+crop")], photo=P, small=A[("ask", "img+vid")], namesmall=A[("one4m", "img+vid")], namecrop=A[("one4m", "img4+crop")])
    T[n] = (D, S.groups(n, a))


def lp(r):
    v = np.array([max(x, 1e-5) for x in r["dist"].values()])
    return np.log(v / v.sum())


def merged(n, ks, w=None):
    D, gs = T[n]
    w = w or [1] * len(ks)
    ok = {q: float(list(D["PF"][q]["dist"])[int(sum(c * lp(D[k][q]) for c, k in zip(w, ks)).argmax())] == D["PF"][q]["label"]) for q in D["PF"]}
    return np.array([np.mean([ok[q] for q in g]) for g in gs])


if __name__ == "__main__":
    ks = list(T["vstar"][0])
    R = {c: {n: merged(n, c) for n in T} for r in (1, 2, 3, 4) for c in itertools.combinations(ks, r)}
    av = lambda c, ns: np.mean([R[c][n].mean() for n in ns])  # noqa: E731
    for c in [("PF",)] + sorted(R, key=lambda c: -av(c, T))[:8]:
        print(" + ".join(c), {n: round(100 * R[c][n].mean(), 1) for n in T})
    print("held out:")
    for n in T:
        c = max(R, key=lambda c: av(c, [m for m in T if m != n]))
        print(f"  {n}: rule {' + '.join(c)} -> {100 * R[c][n].mean():.1f} against {100 * R[('PF',)][n].mean():.1f}: %+.1f [%+.1f, %+.1f]" % S.boot(R[c][n] - R[("PF",)][n]))
