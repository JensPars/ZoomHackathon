"""All numbers of the one-method page. Method = point (whole question); if no region comes back, ask for the object names and locate them; film; answer from photo + film."""
import collections
import hashlib
import json
import os

import numpy as np

import stats as S

Q = "results/Qwen3-VL-8B-Instruct"
BOX = "boxes/Qwen3-VL-8B-Instruct/"
NAME = {"vstar": "V*", "zoombench": "ZoomBench", "hrbench4k": "HR-Bench 4K", "hrbench8k": "HR-Bench 8K", "mmerw": "MME-RealWorld", "mmerw_fair": "MME-RealWorld, stricter"}
# mmerw_fair: the answer "(E) not in the image" is forbidden for every method (it is right on 51 of 1,919 questions, but picked hundreds of times)


def load(n):
    """{method: {question: row}} and the groups of questions that belong together."""
    if n == "mmerw_fair":
        D, gs, found = load("mmerw")
        D["Zoom-Refine"] = {**D["Zoom-Refine"], **{r["qid"]: r for r in map(json.loads, open(f"{Q}_mmerwz_baselines.jsonl"))}}
        ban = lambda r: dict(r, correct=int(max((k for k in r["dist"] if k != "E"), key=lambda k: r["dist"][k]) == r["label"])) if "dist" in r else r  # noqa: E731
        return {k: {q: ban(r) for q, r in d.items()} for k, d in D.items()}, gs, found
    b = "" if n == "vstar" else "_" + n
    found = {q: r["found"] for q, r in json.load(open(BOX + (n + "/" if b else "") + "ask_4m.json"))["res"].items()}
    A = S.load(f"{Q}{b}_askbig.jsonl")
    Z = {m: {r["qid"]: r for r in map(json.loads, open(f"{Q}{b}_baselines.jsonl")) if r["method"] == m} for m in ("zoomrefine4", "zoomeye", "zoomeye_d1")} if os.path.exists(f"{Q}{b}_baselines.jsonl") else {}
    film, crop = A[("ask", "img4+vid")], A.get(("ask", "img4+crop"), {})
    nf, nc = (S.load(f"{Q}_mmerwgu_fallback.jsonl")[("one4m", "img4+vid")], {}) if n == "mmerw" else (A[("one4m", "img4+vid")], A.get(("one4m", "img4+crop"), {}))
    D = {"ours": {q: film[q] if found[q] else nf[q] for q in film}, "no simpler question": film}
    if crop:
        D["close-ups"] = crop                             # compared with "no simpler question": the same first step for both
    if Z.get("zoomrefine4"):
        D["Zoom-Refine"] = Z["zoomrefine4"]
    ze = [Z[m] for m in ("zoomeye", "zoomeye_d1") if Z.get(m)]
    if ze:                                                # the better of its two variants
        D["ZoomEye"] = max(ze, key=lambda d: sum(r["correct"] for r in d.values()))
    U = S.load(*[f for f in (f"{Q}{b}_upsample.jsonl", f"{Q}{b}_loc.jsonl", f"{Q}{b}_upsample2.jsonl", f"{Q}{b}_erase.jsonl") if os.path.exists(f)])
    for k, arms in (("photo, normal size", ("img4",)), ("photo, as sharp as possible", ("imgup16", "imgfull", "imgup4", "img4"))):
        ok = [U[("none", a)] for a in arms if len(U.get(("none", a), {})) == len(film)]
        if ok and (k.endswith("size") or len(ok) > 1):    # the best plain version on this benchmark
            D[k] = max(ok, key=lambda d: sum(r["correct"] for r in d.values()))
    D["version 1"] = D["ours"]
    t = S.load(*[f for f in (f"{Q}{b}_loc.jsonl", f"{Q}{b}_loctiles.jsonl") if os.path.exists(f)]).get(("tiles", "img+vid"), {})
    if len(t) == len(film):                               # our slower variant: look at every part of the photo, then the same kind of film
        D["tile search + film"] = t
    pf = f"{Q}_pf_{n}_think.jsonl"
    if os.path.exists(pf):                                # version 2: think when there are several places (rule of PREREG_think.md)
        import route
        W, box, _, _ = route.load(n)
        ks = ["A", "think:photo#0", "think:A#0"]
        D["film, no thinking"] = W["A"]
        D["ours"] = {}
        for q, r in W["A"].items():
            if len(box[q]) >= 2:
                L = list(r["dist"])
                v = np.array([[max(W[k][q]["dist"][c], 1e-5) for c in L] for k in ks])
                v = np.exp(np.log(v / v.sum(1, keepdims=True)).mean(0))
                d = dict(zip(L, (v / v.sum()).round(5).tolist()))
                r = dict(r, dist=d, pred=max(d, key=d.get), correct=int(max(d, key=d.get) == r["label"]))
            D["ours"][q] = r
        D["several"] = {q: dict(r, correct=int(len(box[q]) >= 2)) for q, r in W["A"].items()}
    if n == "mmerw":
        by = collections.defaultdict(list)
        for x in map(json.loads, open("benchdata/mmerw/items.jsonl")):
            by[hashlib.md5(open(x["path"], "rb").read()).hexdigest()].append(x["qid"])
        gs = list(by.values())
    else:
        gs = S.groups(n, film)
    return D, gs, found


def per_group(D, gs, hr):
    """Sum and number of questions per group; HR-Bench repeats count as one question."""
    s, n = np.array([sum(D[q]["correct"] for q in g) for g in gs], float), np.array([len(g) for g in gs], float)
    return (s / n, np.ones(len(gs))) if hr else (s, n)


def diff(x, y, gs, hr, rng=np.random.default_rng(0), reps=10000):
    a, n = per_group(x, gs, hr)
    b, _ = per_group(y, gs, hr)
    i = rng.integers(0, len(gs), (reps, len(gs)))
    return a - b, n, (100 * (a - b).sum() / n.sum(), *np.percentile(100 * (a - b)[i].sum(1) / n[i].sum(1), [2.5, 97.5]))


def table():
    T, P = {}, collections.defaultdict(list)
    for n in NAME:
        try:
            D, gs, found = load(n)
        except (FileNotFoundError, KeyError) as e:
            print("skip", n, repr(e)[:80])
            continue
        hr = n.startswith("hr")
        T[n] = dict(n=len(gs) if hr else sum(map(len, gs)), gave_up=100 * np.mean([not f for f in found.values()]), acc={k: 100 * per_group(v, gs, hr)[0].sum() / per_group(v, gs, hr)[1].sum() for k, v in D.items()}, d={})
        for k in D:
            if k != "ours":
                x, m, ci = diff(D[{"close-ups": "no simpler question", "no simpler question": "version 1"}.get(k, "ours")], D[k], gs, hr)
                T[n]["d"][k] = ci
                if n != "mmerw" and (k in ("close-ups", "no simpler question") or "several" in D):      # stricter version; the full method only where it was run
                    P[k].append((n, x, m))
    rng, pool = np.random.default_rng(0), {}
    for k, v in P.items():
        N = sum(m.sum() for _, _, m in v)
        bs = np.zeros(5000)
        for _, x, m in v:
            i = rng.integers(0, len(x), (5000, len(x)))
            bs += x[i].sum(1) / m[i].sum(1) * m.sum()
        pool[k] = dict(on=[n for n, _, _ in v], n=int(N), d=(100 * sum(x.sum() for _, x, _ in v) / N, *np.percentile(100 * bs / N, [2.5, 97.5])))
    return T, pool


if __name__ == "__main__":
    T, pool = table()
    for n, t in T.items():
        print(f"{NAME[n]} ({t['n']}), gives up {t['gave_up']:.0f}%: " + " | ".join(f"{k} {v:.1f}" for k, v in t["acc"].items()))
        print("     ours minus: " + " | ".join(f"{k} {v[0]:+.1f} [{v[1]:+.1f}, {v[2]:+.1f}]" for k, v in t["d"].items()))
    for k, v in pool.items():
        print(f"pooled, ours minus {k}: {v['d'][0]:+.1f} [{v['d'][1]:+.1f}, {v['d'][2]:+.1f}] over {v['n']} questions {v['on']}")
