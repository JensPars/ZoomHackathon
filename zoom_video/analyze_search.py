"""The test fixed in PREREG_search.md."""
import contextlib
import io
import json
import sys

sys.argv = ["analyze_mmerw.py", "8B"]
with contextlib.redirect_stdout(io.StringIO()):
    import analyze_mmerw as M
import stats as S  # noqa: E402

N = S.load("results/Qwen3-VL-8B-Instruct_mmerwgu_fallback.jsonl")[("one4m", "img4+vid")]
T = S.load("results/Qwen3-VL-8B-Instruct_mmerwe_search.jsonl")[("tiles", "img4+vid")]
old = {**M.tour, **N}
new = {**old, **T}
ban = {q: dict(old[q], correct=int(max((k for k in old[q]["dist"] if k != "E"), key=lambda k: old[q]["dist"][k]) == M.its[q]["label"])) for q in T}
print(f"on {len(T)} questions: before {M.acc({q: old[q] for q in T}):.1f} | forbidding E {M.acc(ban):.1f} | search harder {M.acc(T):.1f} (still says E: {sum(r['pred'] == 'E' for r in T.values())})")
print(f"all 1,919: first version {M.acc(M.tour):.1f} | + simpler question {M.acc(old):.1f} | + search harder {M.acc(new):.1f} | Zoom-Refine {M.acc(M.Z):.1f}")
for n, x, y in (("Primary: search minus no search", new, old), ("Control: search minus forbidding E", new, {**old, **ban}), ("Full method minus Zoom-Refine", new, M.Z)):
    d, lo, hi = M.test(x, y)
    print(f"  {n:38s} {d:+.1f} [{lo:+.1f}, {hi:+.1f}]  {'PASSED' if lo > 0 else 'not passed'}")
