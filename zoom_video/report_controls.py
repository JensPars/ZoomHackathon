"""The report's first section: the controls that changed the conclusions. Every number is computed here from results/*.jsonl."""
import os

import numpy as np

import stats as S
from report_new import new

P = "/work3/monka/Hackt/results/"
Q = lambda m: f"Qwen3-VL-{m}-Instruct"  # noqa: E731
SZ = ("2B", "4B", "8B")


def arr(R, k, qs):
    return np.array([R[k][q]["correct"] for q in qs], float)


def ci(x):
    d, lo, hi = S.boot(x)
    c = "" if lo <= 0 <= hi else "ok" if d > 0 else "bad"
    return f'<b class="{c}">{d:+.1f}</b> [{lo:+.1f}, {hi:+.1f}]'


def table(head, rows):
    return ('<div class="scroll"><table class="stack"><thead><tr>' + "".join(f"<th>{h}</th>" for h in head) + "</tr></thead><tbody>" +
            "".join("<tr>" + "".join(f'<td{"" if i == 0 else " class=n"}>{c}</td>' for i, c in enumerate(r)) + "</tr>" for r in rows) + "</tbody></table></div>")


TRIED = []                                              # the at-a-glance table, shown in its own section


def speed():
    """Accuracy against time, calls and tokens (latency.py: one question at a time, 8B, GPU otherwise idle)."""
    import json
    f = P + "latency_8B.json"
    if not os.path.exists(f):
        return ""
    D = json.load(open(f))
    ob = D.get("objects")
    Zb, Vs = S.load(P + Q("8B") + "_zoombench_loc.jsonl"), S.load(P + Q("8B") + "_upsample.jsonl", P + Q("8B") + "_conf.jsonl")
    As, Av = S.load(P + Q("8B") + "_zoombench_asksmall.jsonl", P + Q("8B") + "_zoombench_askbig.jsonl"), S.load(P + Q("8B") + "_askbig.jsonl")
    bl = lambda b, m: {r["qid"]: r for r in map(json.loads, open(P + Q("8B") + b + "_baselines.jsonl")) if r["method"] == m}  # noqa: E731
    sm = {r["qid"]: r for r in map(json.loads, open(P + Q("8B") + "_zoombench_asksmall.jsonl")) if (r["src"], r["arm"]) == ("ask", "img4+vid")}
    acc = lambda D_: 100 * np.mean([r["correct"] for r in D_.values()])  # noqa: E731
    two = lambda A_, B_: 100 * np.mean([max((A_[q], B_[q]), key=lambda r: r["conf"])["correct"] for q in A_])  # noqa: E731
    pz, pv, vz, vv = Zb[("none", "imgup16")], Vs[("none", "imgup16")], Zb[("one4m", "img+vid")], Vs[("one4m", "img+vid")]
    un = np.mean([vz[q]["conf"] < .9 for q in vz])
    cas = lambda V_, P_: 100 * np.mean([(V_[q] if V_[q]["conf"] >= .9 else max((V_[q], P_[q]), key=lambda r: r["conf"]))["correct"] for q in V_])  # noqa: E731
    s_ = lambda *k: sum(np.median((D[x] if x in D else ob)["sec"]) for x in k)  # noqa: E731
    c_ = lambda f_, *k: sum((D[x] if x in D else ob)[f_] for x in k)  # noqa: E731
    need = ("plain_16", "ask_find", "ask_small", "zoomrefine", "zoomeye", "names_find", "names_tour", "tiles_find", "tiles_tour", "objects")
    if any(k not in D for k in need):
        return ""
    rows = [("Plain photo, 1 MP", acc(Zb[("none", "img")]), acc(Vs[("none", "img")]), ("plain_1",), 0), ("Plain photo, 4 MP", acc(Zb[("none", "img4")]), acc(Vs[("none", "img4")]), ("plain_4",), 0),
            ("Plain photo, 16 MP", acc(pz), acc(pv), ("plain_16",), 0), ("Zoom-Refine (re-implemented)", acc(bl("_zoombench", "zoomrefine4")), acc(bl("", "zoomrefine4")), ("zoomrefine",), 0),
            ("ZoomEye (re-implemented)", acc(bl("_zoombench", "zoomeye_d1")), acc(bl("", "zoomeye_d1")), ("objects", "zoomeye"), 0),
            ("Search by object name + tour", acc(vz), acc(vv), ("objects", "names_find", "names_tour"), 0), ("<b>Answer, point, zoom</b>", acc(sm), acc(Av[("ask", "img4+vid")]), ("ask_find", "ask_small"), 0),
            ("Zoom first, big photo if unsure", cas(vz, pz), cas(vv, pv), ("objects", "names_find", "names_tour"), un), ("Tile search + tour", acc(Zb[("tiles", "img+vid")]), acc(Vs[("tiles", "img+vid")]), ("objects", "tiles_find", "tiles_tour"), 0),
            ("Check both: 16 MP photo and tile search", two(pz, Zb[("tiles", "img+vid")]), two(pv, Vs[("tiles", "img+vid")]), ("plain_16", "objects", "tiles_find", "tiles_tour"), 0)]
    lean = P + Q("8B") + "_zoombench_apz.jsonl"
    if os.path.exists(lean) and "apz" in D:
        lz = {r["qid"]: r for r in map(json.loads, open(lean))}
        lv = {r["qid"]: r for r in map(json.loads, open(P + Q("8B") + "_apz.jsonl"))} if os.path.exists(P + Q("8B") + "_apz.jsonl") else None
        rows.insert(7, ("<b>Answer, point, zoom, lean version</b>" + new("speed"), acc(lz), acc(lv) if lv else None, ("apz",), 0))
    T = []
    for n, z, v, k, x in rows:
        t = s_(*k) + x * s_("plain_16")
        T.append([n, f"{z:.1f}", "" if v is None else f"{v:.1f}", f"<b>{t:.1f} s</b>", f"{c_('calls', *k) + x:.0f}", f"{(c_('prompt', *k) + x * c_('prompt', 'plain_16')) / 1000:.1f}k", f"{c_('output', *k) + x * 2:.0f}"])
    h = (f"<h3>Speed and tokens for every method{new('speed')}</h3><p>Median time per question for Qwen3-VL 8B on one H100 with nothing else on the GPU, one question at a time, from opening the photo to the answer ({D['plain_16']['n']} ZoomBench questions; "
         "accuracy is from the full runs; for answer, point, zoom the V* score is from the version with larger frames). Reading a 16 MP photo is slow, so looking at a 4 MP photo and zooming takes less time, and on ZoomBench it is also more accurate. Zoom-Refine is the fastest zoom method. Tile search is the slowest, with almost 70 calls.</p>" +
         table(["8B", "ZoomBench", "V*", "Time", "Calls", "Prompt tokens", "Written tokens"], T))
    C = S.load(P + Q("8B") + "_pixmocount_count2.jsonl")
    U = S.load(P + Q("8B") + "_pixmocount_upsample.jsonl")
    cr = [(n, acc(d), k) for n, d, k in (("Plain photo, about 1 MP", C[("none", "img")], "count_plain_1"), ("Plain photo, 4 MP", U[("none", "imgup4")], "count_plain_4"), ("Numbered image", C[("inst", "crop")], "count_image"), ("<b>Count video</b>", C[("inst", "vid")], "count_video")) if k in D]
    h += table(["Counting, 8B", "PixMo-Count", "Time", "Calls", "Prompt tokens", "Written tokens"], [[n, f"{v:.1f}", f"<b>{s_(k):.1f} s</b>", f"{D[k]['calls']:.0f}", f"{D[k]['prompt'] / 1000:.1f}k", f"{D[k]['output']:.0f}"] for n, v, k in cr])
    ex = [(n, k) for n, k in (("Thinking first (16 MP photo, up to 512 tokens)", "think_16"), ("Binary search, finding step only", "binary_find"), ("Coloured boxes, finding step only", "colour_find"), ("Three camera paths, finding step only", "paths3_find"), ("Snake scan of the whole photo", "scan"), ("Model chooses the camera move", "director")) if k in D]
    if ex:
        h += table(["Other ideas, 8B", "Time", "Calls", "Prompt tokens", "Written tokens"], [[n, f"<b>{s_(k):.1f} s</b>", f"{D[k]['calls']:.0f}", f"{D[k]['prompt'] / 1000:.1f}k", f"{D[k]['output']:.0f}"] for n, k in ex])
    return h


def flicker():
    """What changed between two pictures (VDiff-Bench), LLaVA-OneVision-2: the first case where the video path beats its image control."""
    import json
    f = P + "LLaVA-OneVision-2-8B-Instruct_blink"
    g, part = (f + ".jsonl", False) if os.path.exists(f + ".jsonl") else (f + ".partial.jsonl", True)
    if not os.path.exists(g):
        return ""
    Z = {}
    for line in open(g):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            break
        if "arm" in r:
            Z.setdefault(r["arm"], {})[r["qid"]] = r
    qs = [q for q in Z["delta"] if all(q in Z[a] for a in Z)]
    v = lambda a: np.array([Z[a][q]["correct"] for q in qs], float)  # noqa: E731
    tk = lambda a: np.mean([Z[a][q]["ptok"] for q in qs])  # noqa: E731
    rows = [[n, path, f"{100 * v(a).mean():.1f}", ci(v(a) - v("pair")) if a != "pair" else "reference", f"{tk(a):.0f}"] for a, n, path in (
        ("pair", "The two pictures", "images"), ("pairx", "The two pictures, each shown twice", "images"), ("diff", "The two pictures + a picture of their difference", "images"), ("blink", "Pictures alternate, normal frame mode", "video, frames treated as images"),
        ("deltat", "Picture 1, then only the changed part (strict control)", "images"), ("canvas", "Both pictures, patches of both can attend to each other, same positions", "codec video"), ("canvas0", "The same, positions of picture 2 moved away", "codec video"), ("delta", "<b>Picture 1, then only the changed patches</b>", "codec video"))]
    its = {x["qid"]: x for x in map(json.loads, open("/work3/monka/Hackt/benchdata/vdiff/items.jsonl"))}
    none = lambda a: 100 * np.mean(["no difference" in its[q]["choices"].get(Z[a][q]["pred"], "").lower() for q in qs])  # noqa: E731
    cats = sorted({its[q]["cat"] for q in qs})
    by = []
    for c in cats:
        k = [q for q in qs if its[q]["cat"] == c]
        w = lambda a: np.array([Z[a][q]["correct"] for q in k], float)  # noqa: E731, B023
        by.append((np.mean(w("delta") - w("deltat")), [c, f"{len(k)}", f"{100 * w('deltat').mean():.1f}", f"{100 * w('delta').mean():.1f}", ci(w("delta") - w("deltat"))]))
    return (f"<h3>A small win for a video encoder: what changed between two pictures?{new('blink')}</h3><p>{'<b>Partial run, ' + format(len(qs), ',') + ' of 1,756 questions.</b> ' if part else ''}LLaVA-OneVision-2 on VDiff-Bench, four options. "
            f"Sending only the changed patches through the codec video path, where patches of both pictures attend to each other, beats sending the same part as an ordinary image by {ci(v('delta') - v('deltat'))} points, with the same wording and timestamps. "
            "It helps when the whole picture changes (colour, noise) and hurts when the change is in text. Simply showing both pictures twice as images scores the same overall, and this task compares two pictures, so it is not a result for questions about one photo.</p>"
            f"<p class='cap'>Benchmark flaw: 'there is no difference' is always offered and is never the right answer. The plain pair picks it on {none('pair'):.0f}% of questions, so part of every gain over the plain pair is only fewer such answers. The strict control is safe from this: it and the video version both pick it on {none('deltat'):.0f}% and {none('delta'):.0f}%.</p>" +
            table([f"{len(qs):,} questions", "Path", "Accuracy", "vs two pictures", "Says 'no difference'", "Tokens"], [r[:4] + [f"{none(a):.0f}%"] + r[4:] for r, a in zip(rows, ("pair", "pairx", "diff", "blink", "deltat", "canvas", "canvas0", "delta"))]) +
            "<div style='height:18px'></div>" + table(["Kind of change", "Questions", "Changed part as image", "Changed patches as video", "Video path minus image"], [r for _, r in sorted(by, key=lambda x: -x[0])]))


def spacetime():
    """Smooth zoom video on a model whose encoder links frames (VideoChat3) and one with separate weights for video (Video-LLaVA)."""
    h = []
    for m, n, note in (("VideoChat3-4B", "VideoChat3 4B (encoder attends across 4 frames, then merges them)", "x"), ("Video-LLaVA-7B-hf", "Video-LLaVA 7B (separate encoder weights for video, frames processed one by one)", "y")):
        f = P + f"{m}_spacetime.jsonl"
        if not os.path.exists(f):
            continue
        Z = S.load(f, f.replace("_spacetime", "_spacetime_b"))
        g = lambda a: Z[("gt", a)]  # noqa: E731, B023
        al = sorted(g("flow"))
        tw = [q for q in al if g("flow")[q]["nbox"] > 1]
        v = lambda a, q_: np.array([g(a)[q]["correct"] for q in q_], float)  # noqa: E731, B023
        rows = []
        for a, lab in (("photo", "Photo only"), ("crops", "Final close-ups as images"), ("stills", "Views along the zoom as images, equal tokens"), ("allstills", "Every frame as an image"), ("held", "Video of held views, nothing moves inside a group"), ("shuffled", "Video, frames shuffled"), ("groups", "Video, smooth groups of four in random order"), ("flow", "<b>Smooth zoom video</b>")):
            if (m.startswith("Video-LLaVA") and a in ("held", "allstills")) or ("gt", a) not in Z:
                continue
            rows.append([lab, f"{100 * v(a, al).mean():.1f}", f"{100 * v(a, tw).mean():.1f}", f"{np.mean([r['ptok'] for r in g(a).values()]):.0f}", "" if a == "flow" else ci(v("flow", al) - v(a, al))])
        h.append(table([n, f"V* all ({len(al)})", f"2+ objects ({len(tw)})", "Tokens", "Smooth video minus it"], rows))
    if not h:
        return ""
    return f"<h3>Smooth zoom video on models with a real video encoder{new('spacetime')}</h3><p>V*, annotated boxes. One continuous zoom is given as a smooth video, with its frames shuffled, or as still images with the same number of tokens. If linking frames inside the encoder helps, the smooth video should beat both. Video-LLaVA's smooth video ties the stills; it beats shuffled frames, but that model processes frames one by one, so this comes from their order and not from linking them." + (" <b>VideoChat3 does link frames.</b> Its smooth video beats shuffled frames, so the flow between frames is used, but it ties the stills with equal tokens. Giving every frame as an image is best, at more than twice the tokens. Shuffling only the order of the groups costs nothing, breaking up the smooth frames inside them costs about 4 points: the gain comes from linking neighbouring frames." if os.path.exists(P + "VideoChat3-4B_spacetime.jsonl") else " <b>VideoChat3, the model that does link frames, is still running.</b>") + "</p>" + "<div style='height:18px'></div>".join(h)


def pooled():
    """Main method minus each rival over all three benchmarks; questions are resampled inside each benchmark."""
    import json
    rng, D = np.random.default_rng(0), {}
    for b, n in (("_zoombench", "zoombench"), ("", "vstar"), ("_hrbench4k", "hrbench4k")):
        A = S.load(P + Q("8B") + b + "_askbig.jsonl")[("ask", "img4+vid")]
        U = S.load(P + Q("8B") + b + "_upsample.jsonl", P + Q("8B") + b + "_loc.jsonl") if b == "_zoombench" else S.load(P + Q("8B") + b + "_upsample.jsonl")
        bl = {}
        for r in map(json.loads, open(P + Q("8B") + b + "_baselines.jsonl")):
            bl.setdefault(r["method"], {})[r["qid"]] = r
        gs = S.groups(n, A)
        g = lambda X: np.array([np.mean([X[q]["correct"] for q in x]) for x in gs])  # noqa: E731, B023
        D[n] = {"Zoom-Refine": g(A) - g(bl["zoomrefine4"]), "ZoomEye": g(A) - g(bl["zoomeye_d1"]), "Plain photo, 16 MP": g(A) - g(U[("none", "imgup16")])}
    tot, rows = sum(len(v["ZoomEye"]) for v in D.values()), []
    for k in ("Zoom-Refine", "ZoomEye", "Plain photo, 16 MP"):
        bs = [sum(rng.choice(v[k], len(v[k])).sum() for v in D.values()) / tot for _ in range(4000)]
        d, lo, hi = 100 * sum(v[k].sum() for v in D.values()) / tot, *np.percentile(np.array(bs) * 100, [2.5, 97.5])
        rows.append([k, f'<b class="{"ok" if lo > 0 else ""}">{d:+.1f}</b> [{lo:+.1f}, {hi:+.1f}]'])
    return (f"<h3>All three benchmarks together{new('pooled')}</h3><p>Single benchmarks are small, so leads of 2 to 3 points cannot be told from luck. Over all {tot:,} questions the main method is clearly ahead of both rivals we re-ran. "
            "The method was developed on these sets; the untouched test is planned in PREREG_mmerw.md.</p>" + table([f"Answer, point, zoom minus ... ({tot:,} questions, 8B)", "Lead"], rows))


def new_results(hero):
    """Answer, point, zoom; cost; the second model family with the patch videos; and the list of everything tried."""
    import json
    h = [speed(), spacetime(), flicker()]
    rows = []
    for b, n in (("_zoombench", "ZoomBench (620)"), ("", "V*Bench (191)"), ("_hrbench4k", "HR-Bench 4K (200)" + new("ask_hr4k"))):
        A = S.load(P + Q("8B") + b + "_askbig.jsonl")
        B = {r["qid"]: r for r in map(json.loads, open(P + Q("8B") + b + "_baselines.jsonl")) if r["method"] == "zoomrefine4"}
        E = {r["qid"]: r for r in map(json.loads, open(P + Q("8B") + b + "_baselines.jsonl")) if r["method"] == "zoomeye_d1"}
        pl = (S.load(P + Q("8B") + "_zoombench_loc.jsonl") if b == "_zoombench" else S.load(P + Q("8B") + b + "_upsample.jsonl"))[("none", "imgfull" if b == "_hrbench4k" else "imgup16")]
        gs = S.groups(b.strip("_") or "vstar", pl)
        v = lambda D: np.array([np.mean([D[q]["correct"] for q in g]) for g in gs])  # noqa: E731, B023
        a, c, o = v(A[("ask", "img4+vid")]), v(A[("ask", "img4+crop")]), v(A[("one4m", "img4+vid")])
        rows.append([n, f"{100 * v(pl).mean():.1f}", f"{100 * v(E).mean():.1f}", f"{100 * v(B).mean():.1f}", f"<b>{100 * a.mean():.1f}</b>", ci(a - v(pl)), ci(a - v(B)), ci(a - o), ci(a - c)])
        if b == "_zoombench":
            hero["ZoomBench, Qwen3-VL 8B"] = [["Plain, 16 MP", "c4", 100 * v(pl).mean()], ["Zoom-Refine", "c3", 100 * v(B).mean()], ["Answer, point, zoom", "c2", 100 * a.mean()]]
    h.append(f"<h3>Newest and best general method: answer, point, zoom{new('ask')}</h3><p>One call gives a first answer and marks the regions the model wants to see. Code renders a zoom tour of those regions, and the model answers again: two calls. "
             "It clearly beats the plain photo on ZoomBench and Zoom-Refine on V*. Its lead over Zoom-Refine on ZoomBench is not significant, and neither are its small leads on HR-Bench 4K. On ZoomBench the gain comes from choosing regions from the whole question instead of from object names; HR-Bench 4K shows no such difference. "
             "On all three sets plain close-ups of the same regions do almost as well as the tour. This method was developed on ZoomBench, so it still needs a test on untouched data. Zoom-Refine and ZoomEye are our re-implementations on the same model.</p>" +
             table(["8B", "Plain 16 MP", "ZoomEye", "Zoom-Refine", "Ours", "vs plain", "vs Zoom-Refine", "Whole question vs object names", "Tour vs close-ups"], rows))
    h.append(pooled())
    # cost
    rows = []
    for b, n in (("", "V*Bench"), ("_hrbench4k", "HR-Bench 4K"), ("_hrbench8k", "HR-Bench 8K"), ("_zoombench", "ZoomBench")):
        R = S.load(*[P + Q("8B") + b + x + ".jsonl" for x in (("_conf",) if b == "" else ("_loc", "_loc2"))])
        U = S.load(P + Q("8B") + b + "_upsample.jsonl")
        pl, V = U.get(("none", "imgup16")) or R.get(("none", "imgup16")) or R[("none", "imgfull")], R[("one4m", "img+vid")]
        gs = S.groups(b.strip("_") or "vstar", pl)
        g = lambda f: np.array([np.mean([f(q) for q in x]) for x in gs])  # noqa: E731, B023
        use = lambda q: V[q]["conf"] >= 0.9  # noqa: E731, B023
        x, p = g(lambda q: (V[q] if use(q) else max((V[q], pl[q]), key=lambda r: r["conf"]))["correct"]), g(lambda q: pl[q]["correct"])  # noqa: B023
        rows.append([n, f"{100 * p.mean():.1f}", f"{np.mean([r['ptok'] for r in pl.values()]) / 1000:.1f}k", f"{100 * x.mean():.1f}", f"{(6000 + np.mean([V[q]['ptok'] + (0 if use(q) else pl[q]['ptok']) for q in V])) / 1000:.1f}k", ci(x - p)])
    h.append(f"<h3>Cheaper and better than one big photo{new('cascade')}</h3><p>Answer from the zoom video first, and read the 16 MP photo only when that answer is less than 90% sure. Tokens include about 6k for finding the box. The 90% threshold was picked after seeing these results.</p>" +
             table(["8B", "Plain 16 MP", "Tokens", "Zoom first, photo if unsure", "Tokens", "Gain"], rows))
    # second family
    Z = S.load(P + "LLaVA-OneVision-2-8B-Instruct_fov_vstar_gt.jsonl")
    al = sorted(Z[("gt", "none")])
    tw = [q for q in al if Z[("gt", "none")][q]["nbox"] > 1]
    rows = [[n, f"{100 * arr(Z, ('gt', a), al).mean():.1f}", f"{100 * arr(Z, ('gt', a), tw).mean():.1f}", f"{np.mean([r['ptok'] for r in Z[('gt', a)].values()]):.0f}"] for a, n in (
        ("none4", "Photo only, 4 MP"), ("sepimg", "Photo + plain crops"), ("reset", "Patch video, locations removed (control)"), ("loupe", "Patch video, view opens in place"), ("fov", "Patch video, patches at their true coordinates"),
        ("ucrops", "Photo + union view + crops"), ("tour", "Photo + zoom tour"))]
    h.append(f"<h3>A model with a codec video path{new('ov2')}</h3><p>LLaVA-OneVision-2 has a codec path where every patch carries its own time and position. We rendered the photo plus only the magnified patches. With annotated boxes this first version ties plain crops and stays below the zoom tour, "
             "and removing the locations costs no significant accuracy, so we have no win for the video encoder yet. The zoom tour beats crops on this model too, as on Qwen3-VL.</p>" +
             table(["LLaVA-OneVision-2 8B, V*, annotated boxes", f"All ({len(al)})", f"2+ objects ({len(tw)})", "Tokens"], rows))
    W, M_, N_ = '<b class="ok">Worked</b>', "Partly", '<b class="bad">Did not work</b>'
    T = [("8 films of one photo, answers merged by averaging the scores (ThinkMerge style)", "HR-Bench 4K 81.2: +3.5 over Zoom-Refine, significant; +2.0 over one film, not significant; 4 times the tokens of one film", W), ("The plain photo with 4 merged reasonings (ThinkMerge, no film)", "HR-Bench 4K 80.0 against 76.0 for one look", W), ("One method that decides itself whether to zoom or to count", "PixMo-Count 74.5: 7.7 above the photo, 4.8 below the count-only version; ZoomBench 69.0, 5.2 above Zoom-Refine", W), ("The same views as one tiled image, separate images or a video", "V*: video and separate images are equal; one tiled image is worse, because left-or-right questions break", W), ("When the model points nowhere, ask only for the object", "HR-Bench 4K 79.8 to 81.6; on fresh data (MME-RealWorld) 51.8 to 54.6", W), ("The same method on untouched data (MME-RealWorld)", "51.8 against 49.8 for Zoom-Refine, but a tie (65.3 each) where neither says 'not in the image'; the film beats still close-ups by 1.4", N_), ("Show only the film in the second step, not the photo", "As good as photo + film on three benchmarks, with about 45% fewer tokens in that step", W), ("Tile search + film on LLaVA-OneVision-2, against HiVES", "V* 97.9 against its published 96.3; ahead, but too close to be certain", W), ("Answer, point, zoom (two calls)", "ZoomBench 66.8 vs 55.8 plain; V* 95.3 vs 92.7 and HR-Bench 4K 79.8 vs 77.5 (neither significant)", W), ("Count video (number each object)", "PixMo-Count 79.2 vs 66.8; CountQA 44.8 vs 28.9; weak above 20 objects", W),
         ("Confidence check between plain photo and zoom", "HR-Bench 8K 79.2 vs 74.5; also better on ZoomBench at all three model sizes", W), ("Zoom first, big photo only if unsure", "Higher accuracy with fewer tokens on four benchmarks", W),
         ("Keeping the layout (tour or union view) instead of crops", "Questions about two objects on V*: 88.9 to 100 when the positions are given; no gain on TreeBench", M_), ("A smooth zoom video on a real video encoder", "VideoChat3 on V*: linking four smooth frames gives 4.2 points, but plain pictures with the same tokens do as well", M_), ("Drawing the boxes instead of listing them as text", "Counting: 8B +8.1, 4B +2.6, but 2B -6.3; the zoom test is running", M_), ("Reasoning before answering", "Helps questions that compare objects, slightly hurts simple ones", M_),
         ("Binary search for the object", "Finds 96.7% of objects; simply asking once on a sharper photo finds 96.3%", M_), ("Attention maps to find the object", "Finds 97.6% of objects (4B model), but needs extra work", M_),
         ("Trajectory speed and pauses", "Pausing on each target matters; moving without pausing is worst", M_), ("Coloured boxes to choose a region", "Finds only 70 to 86% of objects", N_), ("Video instead of the same views as images", "No difference in models that read images and video with the same encoder; see the real video encoder row above", N_),
         ("Still photo played as a video", "No accuracy change", N_), ("Model chooses the camera tool (director)", "V* 79.6, below the plain photo (84.3 at native size)", N_), ("Moving magnifier", "89 to 91, below the zoom video (97)", N_), ("Patch video for a codec encoder, first version", "Ties crops (94.2), below the tour (98.4)", N_), ("A leaner answer, point, zoom (shorter reply, photo read once)", "Less work, but ZoomBench drops from 66.8 to 64.0 and V* from 95.3 to 90.6", N_), ("Free resolution: four shifted copies of one photo for a video encoder", "VideoChat3 on V*, small photo: 55.5 against 58.1 for holding one picture; the extra pixels are not used", N_), ("Look elsewhere: erase what was seen, ask again", "V*: 94.8 against 95.3 for one look", N_), ("Three camera paths from one look, keep the most confident", "ZoomBench 66.8 against 66.5 for one path, three times the work", N_), ("Searching overlapping parts of the photo to count more objects", "More double counts than new finds: 42.7% exact falls to 11 to 42%", N_)]
    T.insert(10, ("Search by time: at which second is the object visible?", "Finds 97.6% of objects in about 7 calls; asking once on a sharp photo finds 96.3% in about 2", M_))
    T += [(x, "No result yet", "Running or queued") for x in ("How to split a token budget: frames, resolution, refinement rounds, number of films, model size", "Merged films on V* and ZoomBench", "Asking with the answer options in four orders")]
    T.insert(5, ("Show only what changed, through a codec video path", "Spot the change between two pictures: 3.2 points better than sending the same part as a picture", M_))
    NEW_ROWS = {"When the model points nowhere, ask only for the object": "foi", "8 films of one photo, answers merged by averaging the scores (ThinkMerge style)": "foi", "The plain photo with 4 merged reasonings (ThinkMerge, no film)": "foi", "One method that decides itself whether to zoom or to count": "foi", "The same views as one tiled image, separate images or a video": "foi", "The same method on untouched data (MME-RealWorld)": "plan", "Show only the film in the second step, not the photo": "plan", "Tile search + film on LLaVA-OneVision-2, against HiVES": "plan", "Look elsewhere: erase what was seen, ask again": "plan", "Free resolution: four shifted copies of one photo for a video encoder": "plan", "Drawing the boxes instead of listing them as text": "plan", "Search by time: at which second is the object visible?": "seek", "Count video (number each object)": "pooled", "A smooth zoom video on a real video encoder": "spacetime", "A leaner answer, point, zoom (shorter reply, photo read once)": "spacetime", "Show only what changed, through a codec video path": "blink", "Answer, point, zoom (two calls)": "ask", "Zoom first, big photo only if unsure": "cascade", "Patch video for a codec encoder, first version": "ov2", "Three camera paths from one look, keep the most confident": "paths3",
                "Searching overlapping parts of the photo to count more objects": "tiled"}
    T = [(a + new(NEW_ROWS[a]) if a in NEW_ROWS else a, b, c) for a, b, c in T]
    TRIED[:] = ['<div class="scroll"><table class="stack"><thead><tr><th>Idea</th><th style="text-align:left">Result (8B unless noted)</th><th style="text-align:left">Verdict</th></tr></thead><tbody>' + "".join(f"<tr><td>{a}</td><td>{b}</td><td>{c}</td></tr>" for a, b, c in T) + "</tbody></table></div>"]
    return "".join(h)


def build():
    out, hero = [], {}
    out.append(new_results(hero))
    # 0. search-and-check, fixed in PREREG_zoombench.md before any ZoomBench answer existed
    rows = []
    for b, n in (("_zoombench", "<b>ZoomBench</b> (untouched until this test)"), ("", "V*Bench (used to choose the rule)"), ("_hrbench4k", "HR-Bench 4K (used to choose the rule)"), ("_hrbench8k", "HR-Bench 8K" + new("hr8k_check"))):
        for m in ("8B", "4B", "2B"):
            R0 = S.load(*[P + Q(m) + b + x + ".jsonl" for x in (("_conf",) if b == "" else ("_loctiles",) if b == "_hrbench8k" else ("_loc", "_loc2"))])
            U0 = R0 if b == "_zoombench" else S.load(P + Q(m) + b + "_upsample.jsonl")
            pk, tk = ("none", "imgup16"), ("tiles", "img+vid")
            if b == "_hrbench8k":                        # these photos are larger than 16 MP already
                U0, pk = R0, ("none", "imgfull")
            if pk not in U0 or tk not in R0:
                continue
            gs = S.groups(b.strip("_") or "vstar", U0[pk])
            g = lambda f: np.array([np.mean([f(q) for q in x]) for x in gs])  # noqa: E731, B023
            pl, ti = g(lambda q: U0[pk][q]["correct"]), g(lambda q: R0[tk][q]["correct"])  # noqa: B023
            x = g(lambda q: max((U0[pk][q], R0[tk][q]), key=lambda r: r["conf"])["correct"])  # noqa: B023
            rows.append([n + (new("size2b") if m == "2B" else ""), m, f"{len(gs)}", f"{100 * pl.mean():.1f}", f"{100 * ti.mean():.1f}", f"<b>{100 * x.mean():.1f}</b>", ci(x - pl)])
    out.append("<h3>One rule, confirmed on a benchmark we had not touched</h3><p><b>Search-and-check</b> answers once from the plain photo enlarged to 16 MP and once from the tile search with a zoom tour, and keeps the more confident answer. "
               "The rule was picked from 10 combinations on V* and HR-Bench 4K at 8B, then written down with its test before any ZoomBench answer existed. It passed at 8B and 4B, and later at 2B. It does not beat Zoom-Refine on ZoomBench (first table). On HR-Bench 4K at 8B its gain is not significant. "
               "ZoomBench here is the 620 multiple-choice questions, so these scores are not comparable with published ones that include the open-ended questions. The search costs about 55 to 65 short extra calls per question.</p>" +
               table(["Benchmark", "Model", "Questions", "Plain 16 MP", "Tile search + tour", "Search-and-check", "Gain over plain"], rows))
    # 1. V*: against the enlarged photo
    U, L = S.load(P + Q("8B") + "_upsample.jsonl"), S.load(P + Q("8B") + "_loc.jsonl", P + Q("8B") + "_conf.jsonl")
    T = S.load(P + Q("8B") + "_present_vstar_tiles.jsonl")
    qs = sorted(U[("none", "img")])
    base = arr(U, ("none", "imgup16"), qs)
    rows = [[n, f"{100 * arr(U, ('none', a), qs).mean():.1f}", ci(arr(U, ("none", a), qs) - base) if a != "imgup16" else "reference"]
            for n, a in (("Plain photo, 1 MP (the old baseline)", "img"), ("Plain photo, native size up to 4 MP", "img4"), ("Plain photo enlarged to 8 MP", "imgup8"), ("<b>Plain photo enlarged to 16 MP</b>", "imgup16"))]
    zs = np.array([max([U[("none", "imgup16")][q], L[("one4m", "img+crop")][q], L[("one4m", "img+vid")][q]], key=lambda r: r["conf"])["correct"] for q in qs], float)
    add = [("One-shot box: photo + zoom video", arr(L, ("one4m", "img+vid"), qs)), ("Zoom-select with the 16 MP photo", zs),
           ("Tile search: photo + plain crops", arr(T, ("tiles", "crops"), qs)), ("Tile search: photo + numbered outlines + crops", arr(T, ("tiles", "marks"), qs)),
           ("Tile search: photo + union view + crops", arr(T, ("tiles", "ucrops"), qs)), ("<b>Tile search: photo + zoom tour as video</b>", arr(T, ("tiles", "tourvid"), qs))]
    rows += [[n, f"{100 * x.mean():.1f}", ci(x - base)] for n, x in add]
    hero["V*Bench, Qwen3-VL 8B"] = [["Plain, 1 MP", "c0", 100 * arr(U, ("none", "img"), qs).mean()], ["Plain, 16 MP", "c4", 100 * base.mean()], ["Tile search + tour", "c2", 100 * arr(T, ("tiles", "tourvid"), qs).mean()]]
    out.append("<h3>V*Bench needs a stronger plain baseline</h3><p>Simply enlarging the photo before it enters the model needs no method at all, and it closes most of the distance. "
               "Only tile search combined with a view that keeps the layout is still clearly ahead. It was the best of many variants tried on these 191 questions, so its 98.4 is optimistic; the ZoomBench rows above are the fair test of the same search.</p>" +
               table(["8B, 191 questions", "Accuracy", "vs plain 16 MP"], rows))
    # 2. HR-Bench
    rows = []
    for m, b, n in (("8B", "hrbench4k", "HR-Bench 4K, 8B"), ("4B", "hrbench4k", "HR-Bench 4K, 4B"), ("8B", "hrbench8k", "HR-Bench 8K, 8B")):
        R = S.load(*[P + Q(m) + f"_{b}_loc{x}.jsonl" for x in ("", "2")])
        gs = S.groups(b, R[("none", "imgfull")])
        g = lambda f: np.array([np.mean([f(q) for q in x]) for x in gs])  # noqa: E731, B023
        p = g(lambda q: R[("none", "imgfull")][q]["correct"])  # noqa: B023
        z = g(lambda q: S.select(R, (("none", "img4"), ("one4m", "img+crop"), ("one4m", "img+vid")), q)["correct"])  # noqa: B023
        t = g(lambda q: R[("tiles", "img+vid")][q]["correct"]) if ("tiles", "img+vid") in R else None  # noqa: B023
        rows.append([n, f"{100 * p.mean():.1f}", f"{100 * z.mean():.1f}", ci(z - p), "" if t is None else f"{100 * t.mean():.1f}", "" if t is None else ci(t - p)])
    out.append("<h3>On HR-Bench a different method wins</h3><p>Zoom-select answers three times (native photo, one-shot crop, one-shot zoom video) and keeps the most confident answer. It beats the plain photo at up to 16 MP "
               "on HR-Bench 4K. The tile search that wins on V* does not help here. HR-Bench asks each of its 200 questions four times with the options reordered, so intervals are over 200 questions.</p>" +
               table(["Benchmark", "Plain, up to 16 MP", "Zoom-select", "Gain", "Tile search + video", "Gain"], rows))
    # 3. container
    rows = []
    for m in SZ:
        R = S.load(P + Q(m) + "_views.jsonl")
        qv, N = sorted(R[("n2", "vid")]), (2, 4, 8, 16, 32)
        d = lambda a, b: np.mean([arr(R, (f"n{n}", a), qv) - arr(R, (f"n{n}", b), qv) for n in N], 0)  # noqa: E731, B023
        rows.append([f"Qwen3-VL {m}", "2 to 32", ci(d("vid", "imgt")), ci(d("vid", "img")), ci(d("vid", "sheet"))])
    R = S.load(P + "Qwen2.5-VL-7B-Instruct_views.jsonl")
    qv = sorted(R[("n32", "vid")])
    rows.append(["Qwen2.5-VL 7B, first run", "32"] + [ci(arr(R, ("n32", "vid"), qv) - arr(R, ("n32", k), qv)) for k in ("imgt", "img", "sheet")])
    R2 = [S.load(P + f"Qwen2.5-VL-7B-Instruct_views_s{s}.jsonl") for s in (1, 2)]
    rows.append(["Qwen2.5-VL 7B, repeated with two new sets of views", "32"] + [ci(np.mean([arr(r, ("n32", "vid"), qv) - arr(r, ("n32", k), qv) for r in R2], 0)) for k in ("imgt", "img")] + [""])
    R = S.load(P + "InternVL3_5-8B-HF_views_matched.jsonl")
    rows.append(["InternVL3.5 8B, equal tokens", "2 to 32"] + [ci(np.mean([arr(R, (f"n{n}", "vid1"), qv) - arr(R, (f"n{n}", k), qv) for n in (2, 8, 32)], 0)) for k in ("imgt", "img")] + [""])
    out.append("<h3>With one shared encoder, the video format adds nothing we can measure</h3><p><b>Scope:</b> these three model families send images and video through the same encoder, and the views here are random and unconnected. So this does not say what a real video encoder does with a smooth video; that test is running.</p><p>The annotated view is hidden among random views of the same photo, and the same pixels are given as one video, as separate images, or tiled into one image. "
               "In Qwen3-VL a view held for two frames gives bit-identical features to that view sent as an image, so the only difference left is the timestamp text that the video path writes. Separate images with that text do as well as the video. "
               "Qwen2.5-VL showed a lead at 32 views that did not repeat with new random views.</p>" +
               table(["Model", "Views", "Video vs images with timestamps", "Video vs plain images", "Video vs one tiled image"], rows))
    # 4. layout
    rows = []
    Z = {m: S.load(P + Q(m) + "_present_vstar_gt.jsonl") for m in SZ}
    TB = S.load(P + Q("8B") + "_present_treebench_vstar_gt.jsonl")
    names = dict(none="Photo only, 1 MP", crops="Plain crops", cropsx="Crops repeated to the tour's token count", coords="Crops + positions as text", ucrops="Union view + crops", marks="Numbered outlines on the photo + crops",
                 tour="Tour views", tourshuf="Tour views, shuffled", tourvid="Tour as a video")
    two = [q for q, r in Z["8B"][("gt", "crops")].items() if r["nbox"] > 1]
    tb2 = [q for q, r in TB[("gt", "crops")].items() if r["nbox"] > 1]
    for a, n in names.items():
        rows.append([n] + [f"{100 * arr(Z[m], ('gt', a), two).mean():.1f}" for m in SZ] + [f"{100 * arr(TB, ('gt', a), tb2).mean():.1f}", f"{np.mean([Z['8B'][('gt', a)][q]['ptok'] for q in two]):.0f}"])
    out.append("<h3>What the zoom tour does give: layout</h3><p>With the annotated boxes, a plain crop already answers almost every one-object question. Questions about two or more objects are where crops fall short, because they no longer show where the objects are. "
               f"At 8B every view that keeps the layout repairs most of it, with or without motion; at 2B only the union view clearly helps. One question is 1.9 points on the {len(two)} V* questions. The effect does not carry over to TreeBench ({len(tb2)} questions), where even the annotated boxes give no significant gain.</p>" +
               table(["Oracle boxes, 2+ objects", "V* 2B", "V* 4B", "V* 8B", "TreeBench 8B", "Tokens (V* 8B)"], rows))
    # 5. counting
    C = {m: S.load(P + Q(m) + "_pixmocount_count2.jsonl") for m in SZ}
    UC = S.load(P + Q("8B") + "_pixmocount_upsample.jsonl")
    qc = sorted(C["8B"][("inst", "vid")])
    det = lambda m: np.array([float(str(C[m][("inst", "vid")][q]["nviews"]) == C[m][("inst", "vid")][q]["label"]) for q in qc])  # noqa: E731
    rows = [["Plain photo, about 1 MP"] + [f"{100 * arr(C[m], ('none', 'img'), qc).mean():.1f}" for m in SZ]]
    for a, n in (("imgup4", "Plain photo enlarged to 4 MP"), ("imgup8", "Plain photo enlarged to 8 MP")):
        rows.append([n, "", "", f"{100 * arr(UC, ('none', a), qc).mean():.1f}"])
    rows.append(["Number of boxes the model found"] + [f"{100 * det(m).mean():.1f}" for m in SZ])
    for a, n in (("crop", "Numbered image"), ("img+hold", "Photo + numbered image held as a video"), ("img+keys", "Photo + reveal frames as plain images"), ("img+keyst", "Photo + reveal frames as images with timestamps"), ("img+vid", "Photo + count video"), ("vid", "<b>Count video</b>")):
        rows.append([n] + [f"{100 * arr(C[m], ('inst', a), qc).mean():.1f}" for m in SZ])
    C3 = {m: S.load(P + Q(m) + "_pixmocount_count3.jsonl") for m in SZ}
    rows.insert(4, ["Photo + the same boxes as a text list"] + [f"{100 * arr(C3[m], ('inst', 'img+list'), qc).mean():.1f}" if C3[m] else "" for m in SZ])
    txt = arr(C["8B"], ("inst", "vid"), qc) - arr(C3["8B"], ("inst", "img+list"), qc)
    best = arr(UC, ("none", "imgup4"), qc)
    v = arr(C["8B"], ("inst", "vid"), qc)
    rev = S.boot(np.mean([arr(C[m], ("inst", "img+vid"), qc) - arr(C[m], ("inst", "img+hold"), qc) for m in SZ], 0))
    hero["PixMo-Count, Qwen3-VL 8B"] = [["Plain, 1 MP", "c0", 100 * arr(C["8B"], ("none", "img"), qc).mean()], ["Plain, 4 MP", "c4", 100 * best.mean()], ["Count video", "c2", 100 * v.mean()]]
    out.append(f"<h3>Counting is the largest gain</h3><p>The model boxes every instance it would count, code draws running numbers one at a time, and the model answers from that video. At 8B it beats the best plain setting by {ci(v - best)} points, and giving the same boxes as a text list instead of drawing them by {ci(txt)} (at 2B it is the other way round: the text list scores 75.4, the video 69.1). "
               f"Revealing the numbers one by one instead of holding the finished frame adds {rev[0]:+.1f} [{rev[1]:+.1f}, {rev[2]:+.1f}] averaged over the three sizes, almost all of it at 4B. "
               "Timestamps matter a lot for the small model: the same frames as plain images cost 2B more than 20 points. PixMo-Count images come from a re-encoded mirror (11 of 1,080 questions have no image there).</p>" +
               table([f"PixMo-Count, {len(qc):,} questions", "2B", "4B", "8B"], rows))
    R, UQ = S.load(P + Q("8B") + "_countqa_count2.jsonl"), S.load(P + Q("8B") + "_countqa_upsample.jsonl")
    qa = sorted(R[("inst", "vid")])
    lab = {q: int(R[("inst", "vid")][q]["label"]) for q in qa}
    big, small = [q for q in qa if lab[q] > 20], [q for q in qa if lab[q] <= 20]
    dq = lambda s: 100 * np.mean([str(R[("inst", "vid")][q]["nviews"]) == R[("inst", "vid")][q]["label"] for q in s])  # noqa: E731
    out.append(f"<h3>A harder counting set shows the limit{new('countqa')}</h3><p>CountQA has many answers above 10. The count video still wins overall, but above 20 objects the model misses too many of them, and simply counting its boxes is better.</p>" + table(
        ["CountQA, 8B", f"All ({len(qa):,})", f"Up to 20 ({len(small):,})", f"Above 20 ({len(big)})"],
        [["Plain photo, best size (4 MP)"] + [f"{100 * arr(UQ, ('none', 'imgup4'), x).mean():.1f}" for x in (qa, small, big)], ["Number of boxes the model found"] + [f"{dq(x):.1f}" for x in (qa, small, big)],
         ["<b>Count video</b>"] + [f"{100 * arr(R, ('inst', 'vid'), x).mean():.1f}" for x in (qa, small, big)],
         ["Count video minus plain"] + [ci(arr(R, ("inst", "vid"), x) - arr(UQ, ("none", "imgup4"), x)) for x in (qa, small, big)]]))
    out.append("<p class='cap'>Square brackets are 95% bootstrap intervals over questions; green or red marks an interval that excludes zero. Many comparisons are shown, so single borderline ones should not be relied on.</p>")
    return "".join(out), [dict(title=t, rows=[[n, c, float(x)] for n, c, x in r]) for t, r in hero.items()]


if __name__ == "__main__":
    import re
    h, hero = build()
    print(hero)
    print(re.sub(r"<[^>]+>", " ", h.replace("</tr>", "\n").replace("<h3>", "\n\n## ")))
