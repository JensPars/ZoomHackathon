"""The test fixed in PREREG_fallback.md: when the model points nowhere, film the objects it finds by name instead of the middle of the photo."""
import sys

sys.argv = ["analyze_mmerw.py", "8B"]
import analyze_mmerw as M  # noqa: E402
import stats as S  # noqa: E402

N = S.load("results/Qwen3-VL-8B-Instruct_mmerwgu_fallback.jsonl")[("one4m", "img4+vid")]
new = {**M.tour, **N}
print(f"\nFallback on {len(N)} questions: {M.acc({q: M.tour[q] for q in N}):.1f} -> {M.acc(N):.1f} | all 1,919: {M.acc(M.tour):.1f} -> {M.acc(new):.1f}")
for n, y in (("Primary: fallback minus original", M.tour), ("Secondary: fallback minus Zoom-Refine", M.Z)):
    d, lo, hi = M.test(new, y)
    print(f"  {n:40s} {d:+.1f} [{lo:+.1f}, {hi:+.1f}]  {'PASSED' if lo > 0 else 'not passed'}")
