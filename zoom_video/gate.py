"""Skip the film when the photo answer is already sure. Threshold chosen on the other benchmarks (largest saving that loses at most 0.3 points there)."""
import contextlib
import io

import numpy as np

import final_numbers as F

B = ["vstar", "zoombench", "hrbench4k", "mmerw_fair"]
X = {}
with contextlib.redirect_stdout(io.StringIO()):
    for n in B:
        D, gs, found = F.load(n)
        X[n] = (D["photo, normal size"], D["ours"], gs, found)
TH = (.5, .6, .7, .8, .9, .95, .97, .98, .99, .995, .998, .999, .9995, 1.01)


def ev(n, t):
    P, O, gs, found = X[n]
    skip = {q: P[q]["conf"] >= t for q in O}
    acc = np.array([np.mean([(P if skip[q] else O)[q]["correct"] for q in g]) for g in gs])
    w = np.ones(len(gs)) if n.startswith("hr") else np.array([len(g) for g in gs], float)
    return acc, w, np.mean(list(skip.values()))


if __name__ == "__main__":
    full = {n: ev(n, 2) for n in B}
    for n in B:
        ok = [t for t in TH if all((ev(m, t)[0] * ev(m, t)[1]).sum() / ev(m, t)[1].sum() >= (full[m][0] * full[m][1]).sum() / full[m][1].sum() - .003 for m in B if m != n)]
        t = min(ok)
        a, w, s = ev(n, t)
        f = full[n][0]
        P, O, gs, _ = X[n]
        pt = np.mean([r["ptok"] for r in P.values()])
        ot = np.mean([r["ptok"] for r in O.values()])
        rng = np.random.default_rng(0)
        i = rng.integers(0, len(a), (5000, len(a)))
        d = (a - f) * w
        print(f"{n}: threshold {t} -> skips {100 * s:.0f}% | {100 * (a * w).sum() / w.sum():.1f} against {100 * (f * w).sum() / w.sum():.1f} ({100 * d.sum() / w.sum():+.1f} [{np.percentile(100 * d[i].sum(1) / w[i].sum(1), 2.5):+.1f}, {np.percentile(100 * d[i].sum(1) / w[i].sum(1), 97.5):+.1f}]) | tokens {pt + 4200 + ot:.0f} -> {pt + (1 - s) * (4200 + ot):.0f}, always film without the first look {4200 + ot:.0f}")
