"""Is the lead on MME-RealWorld only about saying "(E) not in the image" less often? Every method with "(E)" forbidden (best other option from its own scores)."""
import contextlib
import io
import os
import json
import sys

sys.argv = ["analyze_mmerw.py", "8B"]
with contextlib.redirect_stdout(io.StringIO()):
    import analyze_mmerw as M
import stats as S  # noqa: E402

Q = "results/Qwen3-VL-8B-Instruct_mmerw"
N = S.load(Q + "gu_fallback.jsonl")[("one4m", "img4+vid")]
Z2 = {r["qid"]: r for r in map(json.loads, open(Q + "z_baselines.jsonl")) if r["method"] == "zoomrefine4"}
assert sum(M.Z[q]["pred"] == "E" for q in M.Z) == len(Z2)
print(f"Zoom-Refine re-run on its {len(Z2)} E answers: same answer again on {sum(Z2[q]['pred'] == M.Z[q]['pred'] for q in Z2)}")


def ban(D):
    return {q: (dict(r, correct=int(max((k for k in r["dist"] if k != "E"), key=lambda k: r["dist"][k]) == M.its[q]["label"])) if r["pred"] == "E" or "dist" in r else r) for q, r in D.items()}


D = {"first version": M.tour, "with simpler question": {**M.tour, **N}, "close-ups": M.crop, "Zoom-Refine": {**M.Z, **Z2}}
for f, a in (("_upsample.jsonl", "imgup16"), ("_upsample2.jsonl", "img4"), ("_upsample2.jsonl", "imgfull")):
    if os.path.exists(Q + f):
        D["plain " + a] = S.load(Q + f)[("none", a)]
B = {k: ban(v) for k, v in D.items()}
for k in D:
    print(f"  {k:24s} as is {M.acc(D[k]):.1f} | E forbidden {M.acc(B[k]):.1f}")
for x, y in (("first version", "Zoom-Refine"), ("with simpler question", "Zoom-Refine"), ("with simpler question", "first version"), ("first version", "close-ups")) + tuple(("with simpler question", k) for k in D if k.startswith("plain")):
    print(f"  E forbidden, {x} minus {y}: %+.1f [%+.1f, %+.1f]" % M.test(B[x], B[y]))
json.dump(dict(ours=float(M.acc(B["with simpler question"])), zr=float(M.acc(B["Zoom-Refine"])), d=[float(x) for x in M.test(B["with simpler question"], B["Zoom-Refine"])]), open("results/ban.json", "w"))
