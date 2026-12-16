"""Loads every result needed for the qualitative examples and finds the matching cases by fixed rules."""
import json

import bench
import stats as S

P = "/work3/monka/Hackt/results/Qwen3-VL-8B-Instruct"
L = lambda *f: S.load(*[P + x + ".jsonl" for x in f])  # noqa: E731
IT = {b: {str(it["qid"]): it for it in bench.load(b)} for b in ("vstar", "zoombench", "hrbench4k", "hrbench8k", "pixmocount", "countqa")}


def base(b, m):
    return {r["qid"]: r for r in map(json.loads, open(P + b + "_baselines.jsonl")) if r["method"] == m}


ask, zplain, zr = L("_zoombench_askbig")[("ask", "img4+vid")], L("_zoombench_loc")[("none", "imgup16")], base("_zoombench", "zoomrefine4")
pc, pu = L("_pixmocount_count2"), L("_pixmocount_upsample")[("none", "imgup4")]
cq, cu = L("_countqa_count2"), L("_countqa_upsample")[("none", "imgup4")]
pv = L("_present_vstar_gt")
h8 = L("_hrbench8k_loctiles")
vc, vu = L("_conf"), L("_upsample")[("none", "imgup16")]
ct, dr = L("_hrbench4k_cot"), L("_hrbench4k_loc", "_hrbench4k_loc2")
tj, lp, di = L("_traj16"), L("_loupe"), L("_dir")
ov = S.load("/work3/monka/Hackt/results/LLaVA-OneVision-2-8B-Instruct_fov_vstar_gt.jsonl")
ok = lambda D, q: D[q]["correct"] == 1  # noqa: E731
G = lambda b: [g[0] for g in S.groups(b, IT[b])]  # noqa: E731   one copy per HR-Bench question
A8, T8 = h8[("none", "imgfull")], h8[("tiles", "img+vid")]
RULES = {
    "ask_win": ("zoombench", [q for q in ask if ok(ask, q) and not ok(zplain, q) and not ok(zr, q)]),
    "ask_loss": ("zoombench", [q for q in ask if not ok(ask, q) and ok(zplain, q)]),
    "ask_beats_plain": ("zoombench", [q for q in ask if ok(ask, q) and not ok(zplain, q)]),
    "count_win": ("pixmocount", [q for q in pu if ok(pc[("inst", "vid")], q) and not ok(pu, q)]),
    "count_loss": ("pixmocount", [q for q in pu if not ok(pc[("inst", "vid")], q) and ok(pu, q)]),
    "count_big_fail": ("countqa", [q for q in cu if int(cu[q]["label"]) > 20 and not ok(cq[("inst", "vid")], q)]),
    "layout_win": ("vstar", [q for q in pv[("gt", "tour")] if ok(pv[("gt", "tour")], q) and not ok(pv[("gt", "crops")], q)]),
    "layout_loss": ("vstar", [q for q in pv[("gt", "tour")] if not ok(pv[("gt", "tour")], q) and ok(pv[("gt", "crops")], q)]),
    "check_win": ("hrbench8k", [q for q in G("hrbench8k") if not ok(A8, q) and ok(T8, q) and T8[q]["conf"] > A8[q]["conf"]]),
    "check_loss": ("hrbench8k", [q for q in G("hrbench8k") if ok(A8, q) and not ok(T8, q) and T8[q]["conf"] > A8[q]["conf"]]),
    "first_win": ("vstar", [q for q in vu if not ok(vu, q) and ok(vc[("one4m", "img+vid")], q) and vc[("one4m", "img+vid")][q]["conf"] >= .9]),
    "think_win": ("hrbench4k", [q for q in G("hrbench4k") if ok(ct[("one4m", "img4+crop")], q) and not ok(dr[("one4m", "img4+crop")], q)]),
    "think_loss": ("hrbench4k", [q for q in G("hrbench4k") if not ok(ct[("one4m", "img4+crop")], q) and ok(dr[("one4m", "img4+crop")], q)]),
    "speed": ("vstar", [q for q in tj[("gt", "img+tvid@tour:2")] if ok(tj[("gt", "img+tvid@tour:2")], q) and not ok(tj[("gt", "img+tvid@tour:0")], q)]),
    "loupe_fail": ("vstar", [q for q in lp[("gt", "img+loupe")] if not ok(lp[("gt", "img+loupe")], q) and ok(lp[("gt", "img+vid")], q)] if ("gt", "img+vid") in lp else []),
    "director_fail": ("vstar", [q for q in di[("director", "img+dir")] if not ok(di[("director", "img+dir")], q) and ok(di[("none", "img4")], q)]),
    "patch_win": ("vstar", [q for q in ov[("gt", "loupe")] if ok(ov[("gt", "loupe")], q) and not ok(ov[("gt", "sepimg")], q)]),
    "patch_loss": ("vstar", [q for q in ov[("gt", "loupe")] if not ok(ov[("gt", "loupe")], q) and ok(ov[("gt", "sepimg")], q)]),
}
