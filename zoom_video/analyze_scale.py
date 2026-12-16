"""Where should visual test-time compute go? (after Snell et al., arXiv 2408.03314). Written before any result of scale.py existed.
1. One axis at a time: accuracy and tokens along photo size, film frames, film frame size, pointing photo size, refinement rounds.
2. Best use of a budget: for each token budget, the best setting. To avoid picking a lucky setting, it is chosen on one random half of the
   questions and scored on the other half, averaged over 200 splits (HR-Bench repeats are kept together).
4. Easy against hard questions (Snell: the best allocation depends on difficulty): split at the median confidence on the 1 MP photo.
3. Compute against model size: the small model with its best allocation at a budget, against the bigger model reading the plain photo."""
import json
import os
import sys

import numpy as np

import stats as S

AX = {"plain photo, megapixels": [f"photo@{p}" for p in ("0.25", "1", "2", "4", "8", "16")],
      "film: frames (0.25 MP each)": [f"film 4,0,{f},0.25" for f in (2, 4, 8, 16)],
      "film: megapixels per frame (8 frames)": [f"film 4,0,8,{x}" for x in ("0.0625", "0.25", "1")],
      "pointing: photo megapixels": [f"film {p},0,8,0.25" for p in ("0.5", "1", "2", "4")],
      "pointing: refinement rounds (4 MP)": [f"film 4,{r},8,0.25" for r in (0, 1, 2)],
      "pointing: refinement rounds (0.5 MP)": [f"film 0.5,{r},8,0.25" for r in (0, 1, 2)]}
BUDGET = (500, 1000, 2000, 3000, 4000, 6000, 9000, 13000, 20000)


def load(b, m):
    p = f"results/Qwen3-VL-{m}-Instruct_scale_{b}"
    part = not os.path.exists(p + ".jsonl")
    f = p + (".partial.jsonl" if part else ".jsonl")
    if not os.path.exists(f):
        return None
    D = {}
    for line in open(f):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            break
        if "arm" in r:
            D.setdefault(r["arm"], {})[r["qid"]] = r
    qs = [q for q in D["photo@1"] if all(q in x for x in D.values())]
    gs = [g for g in S.groups(b, qs) if not b.startswith("hr") or len(g) == 4]
    C = {k: np.array([np.mean([x[q]["correct"] for q in g]) for g in gs]) for k, x in D.items()}
    T = {k: float(np.mean([x[q]["tokens"] for q in qs])) for k, x in D.items()}
    sure = np.array([np.mean([D["photo@1"][q]["conf"] for q in g]) for g in gs])
    return dict(C=C, T=T, n=len(gs), part=part, sure=sure)


def best(R, budget, arms, rng, reps=200):
    """Held-out accuracy of the best setting within a budget, and how often each setting is picked."""
    ok = [k for k in arms if R["T"][k] <= budget]
    if not ok:
        return None
    A = np.array([R["C"][k] for k in ok])
    out, pick = [], {}
    for _ in range(reps):
        h = rng.permutation(R["n"])
        a, b = h[: R["n"] // 2], h[R["n"] // 2:]
        i = int(A[:, a].mean(1).argmax())
        out.append(A[i, b].mean())
        pick[ok[i]] = pick.get(ok[i], 0) + 1
    return 100 * np.mean(out), max(pick, key=pick.get), max(pick.values()) / reps


if __name__ == "__main__":
    for b in ("vstar", "zoombench", "hrbench4k"):
        RS = {m: load(b, m) for m in ("2B", "4B", "8B")}
        for m, R in RS.items():
            if not R:
                continue
            print(f"\n=== {b} {m}{' (PARTIAL)' if R['part'] else ''}: {R['n']} questions")
            for ax, ks in AX.items():
                print(f"  {ax:40s}" + "  ".join(f"{k.split('@')[-1] if '@' in k else k[5:]}: {100 * R['C'][k].mean():.1f} ({R['T'][k] / 1000:.1f}k)" for k in ks))
            rng = np.random.default_rng(0)
            for B in BUDGET:
                p, f = best(R, B, [k for k in R["C"] if k.startswith("photo")], rng), best(R, B, [k for k in R["C"] if k.startswith("film")], rng)
                print(f"  budget {B:6d}: photo " + (f"{p[0]:.1f} ({p[1]})" if p else "-") + "  | film " + (f"{f[0]:.1f} ({f[1]}, {100 * f[2]:.0f}%)" if f else "-"))
        for m, R in RS.items():
            if R:
                hard = R["sure"] < np.median(R["sure"])
                for t, h in (("hard", hard), ("easy", ~hard)):
                    print(f"  {b} {m} {t:4s} ({h.sum()}): " + "  ".join(f"{k} {100 * R['C'][k][h].mean():.1f}" for k in ("photo@1", "photo@4", "photo@16", "film 0.5,0,8,0.25", "film 1,0,8,0.25", "film 4,0,8,0.25", "film 4,2,8,0.25", "film 4,0,16,1")))
        for s, l in (("2B", "4B"), ("2B", "8B"), ("4B", "8B")):
            if RS[s] and RS[l] and RS[s]["n"] == RS[l]["n"]:
                lp = max((k for k in RS[l]["C"] if k.startswith("photo")), key=lambda k: RS[l]["C"][k].mean())
                k = "film 4,0,8,0.25"
                print(f"  {b}: {s} with the default film ({100 * RS[s]['C'][k].mean():.1f}) against {l} with its best plain photo ({lp}, {100 * RS[l]['C'][lp].mean():.1f}): %+.1f [%+.1f, %+.1f]" % S.boot(RS[s]["C"][k] - RS[l]["C"][lp]))


def point_test():
    """The two tests fixed in PREREG_point.md."""
    P = []
    for b in ("vstar", "zoombench", "hrbench4k"):
        f = f"results/Qwen3-VL-8B-Instruct_scale_{b}_point.jsonl"
        if not os.path.exists(f):
            continue
        D = {}
        for r in map(json.loads, open(f)):
            if "arm" in r:
                D.setdefault(r["arm"], {})[r["qid"]] = r
        gs = S.groups(b, list(D["photo@16"]))
        C = {k: np.array([np.mean([x[q]["correct"] for q in g]) for g in gs]) for k, x in D.items()}
        P.append(C)
        print(f"\n{b} ({len(gs)}): " + "  ".join(f"{k} {100 * C[k].mean():.1f} ({np.mean([r['tokens'] for r in D[k].values()]) / 1000:.1f}k)" for k in C))
    rng = np.random.default_rng(0)
    for t, x, y in (("A: point at 16 MP - point at 4 MP", "film 16,0,8,0.25", "film 4,0,8,0.25"), ("B: point at 16 MP, tiny frames - plain 16 MP photo", "film 16,0,8,0.0625", "photo@16")):
        if P:
            d = [C[x] - C[y] for C in P]
            N = sum(map(len, d))
            bs = [100 * sum(rng.choice(v, len(v)).sum() for v in d) / N for _ in range(10000)]
            print(f"  Test {t} over {len(P)} benchmarks: %+.1f [%+.1f, %+.1f]" % (100 * sum(v.sum() for v in d) / N, *np.percentile(bs, [2.5, 97.5])))


if __name__ == "__main__":
    point_test()
