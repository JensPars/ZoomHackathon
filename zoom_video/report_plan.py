"""The report's first section: the paper in one picture (question, hypothesis, method, finding, novelty) and what is still missing."""
import html
import json
import os

import numpy as np

import stats as S
import report_steps as T
from report_new import new
from report_ideas import arrow, node, prompts, svg, text, view

P = "/work3/monka/Hackt/results/"
Q8 = P + "Qwen3-VL-8B-Instruct"
esc = html.escape


def gains():
    """The ingredients of a rendered video, each against its own control: (name, plain words, gain, low, high, where, colour)."""
    A, Zb = S.load(Q8 + "_zoombench_askbig.jsonl")[("ask", "img4+vid")], S.load(Q8 + "_zoombench_loc.jsonl")[("none", "imgup16")]
    c = lambda D, qs: np.array([D[q]["correct"] for q in qs], float)  # noqa: E731
    qs = sorted(A)
    z = S.boot(c(A, qs) - c(Zb, qs))
    pv = S.load(Q8 + "_present_vstar_gt.jsonl")
    two = [q for q, r in pv[("gt", "crops")].items() if r["nbox"] > 1]
    lay = S.boot(c(pv[("gt", "tour")], two) - c(pv[("gt", "crops")], two))
    C, U = S.load(Q8 + "_pixmocount_count2.jsonl")[("inst", "vid")], S.load(Q8 + "_pixmocount_upsample.jsonl")[("none", "imgup4")]
    qc = sorted(C)
    cnt = S.boot(c(C, qc) - c(U, qc))
    V = S.load(Q8 + "_views.jsonl")
    qv = sorted(V[("n2", "vid")])
    fmt = S.boot(np.mean([c(V[(f"n{n}", "vid")], qv) - c(V[(f"n{n}", "imgt")], qv) for n in (2, 4, 8, 16, 32)], 0))
    B = S.load(P + "VideoChat3-4B_spacetime_b.jsonl")
    qb = sorted(B[("gt", "flow")])
    lk = S.boot(c(B[("gt", "groups")], qb) - c(B[("gt", "shuffled")], qb))
    return [("The right close-up", "the model points, code zooms in", *z, "ZoomBench, against the big photo", "#f7e463"), ("Numbers on the objects", "1, 2, 3 ... drawn on each one", *cnt, "PixMo-Count, against the photo", "#f7e463"),
            ("Where things are", "a tour shows both objects and the way between", *lay, "V*, two or more objects, against close-ups", "#f7e463"), ("Smooth motion", "in a model that links frames", *lk, "VideoChat3, against broken-up frames", "#4fc1c6"),
            ("The video format itself", "same views, as video or as pictures", *fmt, "Qwen3-VL, against labelled pictures", "#8a95c9")]


def causal():
    """The key experiment: erase the place the model points at, erase another place, show only the film of it."""
    import analyze_causal as AC
    T = AC.table()
    v = next(v for M, n, k, v in T if (M, n) == ("8B", "vstar"))
    pct = {k: 100 * x.mean() for k, x in v.items()}
    blob = lambda x, y, w, h: f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="3" fill="#9c9aa5"/><rect x="{x}" y="{y}" width="{w}" height="{h}" rx="3" fill="none" stroke="#e8452c" stroke-width="1.6" stroke-dasharray="4 3"/>'  # noqa: E731
    cols = [("The photo", "what it normally sees", "photo", "", "0 0 160 120", "currentColor"), ("Random spot erased", "same size, somewhere else", "rand", blob(20, 14, 25, 34), "0 0 160 120", "currentColor"),
            ("Its spot erased", "where the model pointed", "erase", blob(83, 61, 25, 34), "0 0 160 120", "#ff8d78"), ("Only the film of its spot", "no photo at all", "film", "", "76 52 44 33", "#7fd88f")]
    o = ""
    for i, (t, s_, k, ex, crop, c) in enumerate(cols):
        x = 8 + i * 250
        o += view(x, 8, 226, 168, crop, ex) + text(x + 113, 204, t, 16.5, 700) + text(x + 113, 224, s_, 13, 400, "#aab4e2") + text(x + 113, 272, f"{pct[k]:.0f}%", 40, 800, c)
    d = S.boot(v["erase"] - v["rand"])
    tab = '<table><thead><tr><th>The same test elsewhere</th><th>Photo</th><th>Random spot erased</th><th>Its spot erased</th><th>Only the film</th></tr></thead><tbody>' + "".join(f"<tr><td>{dict(vstar='V*', zoombench='ZoomBench', hrbench4k='HR-Bench 4K')[n]}, {M}</td>" + "".join(f"<td>{100 * w[x].mean():.0f}%</td>" for x in ("photo", "rand", "erase", "film")) + "</tr>" for M, n, k, w in T if (M, n) != ("8B", "vstar")) + "</tbody></table>"
    return (svg(1000, 284, o, "Right answers: photo 84 percent, random spot erased 83, the spot the model points at erased 39, only the film of that spot 94") +
            f'<p class="one">The model already knows where the answer is. <b>Take that spot away and it fails. Show it only that spot and it does better than with the whole photo.</b></p>'
            f'<p class="cap">Right answers on V*, 191 questions, Qwen3-VL 8B. Erasing its own spot costs {-d[0]:.0f} points more than erasing a random spot of the same size (95% range {-d[2]:.0f} to {-d[1]:.0f}).' + "</p>" + tab)


def rows_of(stem):
    """Saved answers {arm: {question: row}} and whether the run is still going."""
    part = not os.path.exists(stem + ".jsonl")
    D = {}
    for line in open(stem + (".partial.jsonl" if part else ".jsonl")):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            break
        if "arm" in r:
            D.setdefault(r["arm"], {})[r["qid"]] = r
    return D, part


WHOLE, DOOR, BOTH, TREE = "0 0 160 120", "76 52 44 33", "0 30 120 90", "2 42 48 36"       # the camera stops of the drawings


def same_tokens():
    """One image or many frames, at the same number of tokens (frames_or_image.py)."""
    D, part = rows_of(Q8 + "_foi_vstar")
    qs = [q for q in D["photo:1"] if all(q in x for x in D.values())]
    wh = [q for q in qs if D["photo:1"][q]["cat"] == "relative_position"]
    c = lambda k, s: np.array([D[k][q]["correct"] for q in s], float)  # noqa: E731
    sheet = lambda x: view(x, 8, 84, 62, WHOLE, rx=0) + view(x + 84, 8, 84, 62, TREE, rx=0) + view(x, 70, 84, 62, BOTH, rx=0) + view(x + 84, 70, 84, 62, DOOR, rx=0)  # noqa: E731
    cards = lambda x: "".join(view(x + dx, y, 78, 56, v) for dx, y, v in ((0, 8, WHOLE), (90, 8, TREE), (0, 76, BOTH), (90, 76, DOOR)))  # noqa: E731
    film = lambda x: f'<rect x="{x - 4}" y="34" width="176" height="72" rx="5" fill="#05080f"/>' + "".join(f'<rect x="{x + 2 + n * 12}" y="{y}" width="6" height="5" rx="1" fill="#eef1ff" opacity=".8"/>' for n in range(14) for y in (38, 97)) + "".join(view(x + n * 42.5, 48, 40, 44, v, rx=2) for n, v in enumerate((WHOLE, TREE, BOTH, DOOR)))  # noqa: E731
    o = text(0, 226, "All questions", 15, 700, a="start") + text(0, 276, "Left or right of?", 15, 700, a="start") + text(0, 294, f"{len(wh)} questions", 12, 400, "#aab4e2", "start")
    for n, (t, sub, k, f) in enumerate((("The whole photo", "one image", "photo:1", lambda x: view(x, 8, 168, 124)), ("One close-up", "one image", "close:1", lambda x: view(x, 8, 168, 124, BOTH)), ("4 views in one image", "tiled", "grid4:1", sheet),
                                        ("The same 4 views", "separate images", "imgs4:1", cards), ("The same 4 views", "video", "video4:1", film))):
        x = 132 + n * 176
        bad = c(k, wh).mean() < .75
        o += f'<g transform="translate({x} 0) scale(.94 1)">{f(0)}</g>' + text(x + 80, 160, t, 15, 700) + text(x + 80, 179, sub, 13, 400, "#aab4e2")
        o += text(x + 80, 230, f"{100 * c(k, qs).mean():.0f}%", 25, 800, "#ff8d78" if c(k, qs).mean() < .75 else "currentColor") + text(x + 80, 284, f"{100 * c(k, wh).mean():.0f}%", 25, 800, "#ff8d78" if bad else "#7fd88f")
    a, w, e, z = (S.boot(c("video4:1", s_) - c(k, s_)) for k, s_ in (("grid4:1", qs), ("grid4:1", wh), ("imgs4:1", qs), ("close:1", qs)))
    ex = ('<h3>See it happen</h3><p class="cap">Two real questions, picked to show the effect. In 18 of the ' + str(len(wh)) + ' position questions the video is right and the tiled image is wrong.</p>' + T.tiles("165", "In the tiled image, the close-up of the bucket sits to the right of the tent. The likely reason for the mistake: the model reads the sheet as if it were one picture, so it answers 'right'. In the video the same close-up is a frame of its own.") +
          T.tiles("118", "The same mistake again: the close-up of the motorcycle is in the right half of the sheet, and the model says it is on the right."))
    tb = ""
    for b, nm in (("zoombench", "ZoomBench"), ("hrbench4k", "HR-Bench 4K")):
        if os.path.exists(Q8 + f"_foi_{b}.jsonl") or os.path.exists(Q8 + f"_foi_{b}.partial.jsonl"):
            E, pt = rows_of(Q8 + "_foi_" + b)
            gs = [x for x in S.groups(b, [q for q in E["photo:1"] if all(q in y for y in E.values())]) if b != "hrbench4k" or len(x) == 4]
            mm = {k: np.array([np.mean([E[k][q]["correct"] for q in x]) for x in gs]) for k in ("photo:1", "close:1", "grid4:1", "imgs4:1", "video4:1")}
            dd = S.boot(mm["video4:1"] - mm["grid4:1"])
            tb += f"<tr><td>{nm}, {'first ' if pt else ''}{len(gs)} questions</td>" + "".join(f"<td>{100 * x.mean():.0f}%</td>" for x in mm.values()) + f"<td>{dd[0]:+.1f} ({dd[1]:+.1f} to {dd[2]:+.1f})</td></tr>"
    tb = tb and '<div class="scroll"><table><thead><tr><th>Other benchmarks</th><th>Whole photo</th><th>One close-up</th><th>Tiled image</th><th>Separate images</th><th>Video</th><th>Video minus tiled</th></tr></thead><tbody>' + tb + "</tbody></table></div>"
    return (svg(1000, 300, o, "Right answers at equal tokens for the whole photo, one close-up, four views tiled in one image, four separate images and a video") +
            f'<p class="one"><b>Frames keep "where" intact. Tile the same views in one image and the model mixes up left and right.</b></p>'
            f'<p class="cap">V*, {"first " if part else ""}{len(qs)} of 191 questions{", still running" if part else ""}, Qwen3-VL 8B, about 1,000 visual tokens in every column; all but the photo also need one pointing step. Video minus tiled image: {a[0]:+.1f} points ({a[1]:+.1f} to {a[2]:+.1f}); on position questions, most of them \"left or right?\", {w[0]:+.1f} ({w[1]:+.1f} to {w[2]:+.1f}). '
            f'Video minus separate images: {e[0]:+.1f} ({e[1]:+.1f} to {e[2]:+.1f}). Video minus one close-up: {z[0]:+.1f} ({z[1]:+.1f} to {z[2]:+.1f}), so one good close-up is still enough on V*. A second model is queued.</p>' + tb +
            prompts([("One tiled image", "The image shows 4 views of one still photo side by side, in reading order: first the whole photo, then closer and closer to the part(s) that matter for the question.\n<question and options>"),
                     ("Video", "The video shows 4 views of one still photo, in order: first the whole photo, then closer and closer to the part(s) that matter for the question.\n<question and options>")]) + ex)


def merged():
    """Several films of one photo, read in parallel, scores averaged (multi.py)."""
    D, _ = rows_of(Q8 + "_hrbench4k_multi")
    z = {r["qid"]: r for r in map(json.loads, open(Q8 + "_hrbench4k_baselines.jsonl")) if r["method"] == "zoomrefine4"}
    gs = S.groups("hrbench4k", list(D["photo"]))

    def m(ks):
        def one(q):
            L = list(D[ks[0]][q]["dist"])
            p = np.array([[max(D[k][q]["dist"][x], 1e-5) for x in L] for k in ks])
            return float(L[int(np.log(p / p.sum(1, keepdims=True)).mean(0).argmax())] == D[ks[0]][q]["label"])
        return np.array([np.mean([one(q) for q in g]) for g in gs])
    R = {"The photo": m(["photo"]), "Zoom-Refine": np.array([np.mean([z[q]["correct"] for q in g]) for g in gs]), "One film": m(["ask@1.6"]), "Photo, 4 reasonings": m([f"think:photo#{k}" for k in range(4)]), "8 films merged": m([f"{s}@{x}" for s in ("ask", "names") for x in ("1.2", "1.6", "3", "6")])}
    o = view(0, 62, 150, 112) + text(75, 198, "One photo", 15, 700) + arrow(156, 118, 196, 118)
    for r, (cx, cy, nm) in enumerate(((98, 78, "Place 1"), (24, 66, "Place 2"))):
        y = 28 + r * 100
        o += text(206, y + 38, nm, 13.5, 700, a="start")
        for n, w in enumerate((76, 54, 38, 26)):
            h = w * .75
            x0, y0 = min(max(0, cx - w / 2), 160 - w), min(max(0, cy - h / 2), 120 - h)
            o += f'<rect x="{268 + n * 78}" y="{y - 5}" width="70" height="72" rx="4" fill="#05080f"/>' + view(272 + n * 78, y + 6, 62, 50, f"{x0:.0f} {y0:.0f} {w} {h:.0f}", rx=2)
    o += text(424, 222, "8 films: 2 places, 4 zoom levels", 14, 700) + text(424, 241, "each one is read on its own", 13, 400, "#aab4e2") + arrow(590, 118, 634, 118)
    for n, (l, v) in enumerate((("A", .16), ("B", .82), ("C", .28), ("D", .1))):
        y = 58 + n * 32
        o += text(654, y + 15, l, 15, 700) + f'<rect x="672" y="{y}" width="{150 * v:.0f}" height="20" rx="4" fill="{"#7fd88f" if l == "B" else "#8a95c9"}"/>'
    o += text(742, 222, "Average the scores", 14, 700) + text(742, 241, "of every answer option", 13, 400, "#aab4e2") + arrow(836, 118, 880, 118) + node(886, 92, 104, 52, "Answer B", "", "#eef1ff", "#0b1433")
    d, d1 = S.boot(R["8 films merged"] - R["Zoom-Refine"]), S.boot(R["8 films merged"] - R["One film"])
    d2 = S.boot(R["8 films merged"] - R["Photo, 4 reasonings"])
    b = ""
    say = {"The photo": "sees the photo once, answers", "Zoom-Refine": "earlier method: points once, sees one crop", "One film": "sees only one film, from the place it pointed at", "Photo, 4 reasonings": "no film: thinks 4 times, scores averaged", "8 films merged": "sees 8 films one by one, scores averaged"}
    for n, (k, v) in enumerate(R.items()):
        y = 8 + n * 48
        b += text(0, y + 12, k, 15, 700, a="start") + text(0, y + 30, say[k], 12.5, 400, "#aab4e2", "start") + f'<rect x="330" y="{y}" width="{6 * 100 * v.mean():.0f}" height="24" rx="4" fill="{"#7fd88f" if k.startswith("8") else "#8a95c9"}"/>' + text(342 + 600 * v.mean(), y + 18, f"{100 * v.mean():.1f}", 15, 800, a="start")
    return (T.one_film() + svg(1000, 254, o, "One photo becomes eight films, each film gives a score for every option, the scores are averaged") + svg(1000, 248, b, "HR-Bench 4K accuracy of the photo, Zoom-Refine, one film, four merged reasonings and eight merged films") +
            f'<p class="one"><b>Better than Zoom-Refine, but not clearly better than one film, and it costs about 4 times the tokens.</b></p><p class="cap">HR-Bench 4K, 200 questions asked 4 times each, Qwen3-VL 8B. 8 films minus Zoom-Refine: {d[0]:+.1f} ({d[1]:+.1f} to {d[2]:+.1f}); minus one film: {d1[0]:+.1f} ({d1[1]:+.1f} to {d1[2]:+.1f}); minus 4 merged reasonings on the plain photo (ThinkMerge without films): {d2[0]:+.1f} ({d2[1]:+.1f} to {d2[2]:+.1f}). On V*, 8 films get 93.2 and one film 92.1. ZoomBench is running.</p>' +
            T.films("180", "Example 1: merging saves the answer", "The two closest films of Place 2 can read the number. They are almost 100% sure and give '5' no chance at all, while the films that cannot read it still leave a little room for '15'. So the average follows the films that really saw it. A simple majority vote would have said 5.") +
            T.films("140", "Example 2: merging fails", "The two closest films of Place 1 read the label correctly, but Place 2 looked at the wrong sign and the wide films cannot read the label. Together they outweigh the two good films.") + gave_up())


def gave_up():
    """The improvement found by reading the replies: if the model points nowhere, ask only for the object."""
    A, N = (S.load(Q8 + "_hrbench4k_askbig.jsonl")[(k, "img4+vid")] for k in ("ask", "one4m"))
    B = json.load(open("/work3/monka/Hackt/boxes/Qwen3-VL-8B-Instruct/hrbench4k/ask_4m.json"))["res"]
    gs = S.groups("hrbench4k", A)
    m = lambda f: np.array([np.mean([f(q)["correct"] for q in g]) for g in gs])  # noqa: E731
    a, b = m(lambda q: A[q]), m(lambda q: A[q] if B[q]["found"] else N[q])
    miss = [q for q in A if not B[q]["found"]]
    d = S.boot(b - a)
    o = node(0, 20, 190, 60, "Asks the model", "the whole question", "#4fc1c6", "#0b1433") + arrow(194, 50, 250, 50) + node(256, 20, 190, 60, "Does it point?", "", "#1f2c66") + arrow(450, 50, 560, 50, "yes") + node(566, 20, 190, 60, "Film that place", "", "#f7e463", "#0b1433")
    o += '<path d="M351 84V128Q351 140 363 140H418" fill="none" stroke="currentColor" stroke-width="2" marker-end="url(#ARR)"/>' + text(364, 103, "no, it gives up", 13, 400, "currentColor", "start") + node(424, 110, 250, 60, "Ask only for the object", "\"Locate the boat\"", "#4fc1c6", "#0b1433") + '<path d="M678 140Q700 140 700 120V88" fill="none" stroke="currentColor" stroke-width="2" marker-end="url(#ARR)"/>' + arrow(760, 50, 806, 50) + node(812, 20, 120, 60, "Answer", "", "#eef1ff", "#0b1433")
    return (f'<h3>What these replies taught us{new("foi")}</h3><p class="one"><b>When the model gives up, ask a simpler question.</b> In Example 1 it wrote "cannot be determined" and pointed nowhere. Asked only to find the boat, it found it at once.</p>' + svg(1000, 178, o, "If the model points nowhere, ask it only to locate the object, then film that place") +
            f'<p class="one"><b>HR-Bench 4K: {100 * a.mean():.1f} becomes {100 * b.mean():.1f}.</b></p><p class="cap">Gain {d[0]:+.1f} points (95% range {d[1]:+.1f} to {d[2]:+.1f}). The model gave up on {len(miss)} of {len(A)} questions there; the extra step runs only for those. On V* and ZoomBench it rarely gives up (9 of 191 and 5 of 620), and the change is too small to matter. Found while reading results on these same benchmarks, so it was tested again on fresh data, with the plan written first.</p>'
            '<p class="one"><b>Fresh data, MME-RealWorld: 51.8 becomes 54.6</b> (+2.8, 95% range +1.9 to +3.6), against 49.8 for Zoom-Refine.</p><p class="cap">A caveat: every question there offers "not in the image" as an answer. It is right for 51 of 1,919 questions, but Zoom-Refine picks it 522 times and our method 304 times. On the 1,376 questions where neither picks it, both score 65.3. So much of this lead comes from giving up less often, not from reading better. A comparison with that answer forbidden for everyone is running.</p>')


def budget():
    """The compute study, as a picture (scale.py, multi.py)."""
    coin = lambda x, y, n: "".join(f'<ellipse cx="{x}" cy="{y - 7 * t}" rx="21" ry="7.5" fill="#f7e463" stroke="#0b1433" stroke-width="1.4"/>' for t in range(n))  # noqa: E731
    o = coin(70, 128, 10) + text(70, 168, "A fixed budget", 15, 700) + text(70, 187, "of tokens", 13, 400, "#aab4e2") + arrow(108, 96, 150, 96)
    ax = [("Sharper photo", lambda x: view(x, 52, 124, 92)), ("More frames", lambda x: "".join(view(x + t * 21, 68 - t * 4, 60, 48, v, rx=2) for t, v in enumerate((WHOLE, BOTH, DOOR, DOOR)))), ("Bigger frames", lambda x: view(x + 4, 84, 44, 34, DOOR) + view(x + 54, 60, 78, 60, DOOR)),
          ("Look again", lambda x: view(x, 52, 124, 92) + f'<rect x="{x + 54}" y="84" width="50" height="46" fill="none" stroke="#f7e463" stroke-width="2.5"/><rect x="{x + 67}" y="98" width="20" height="26" fill="none" stroke="#ff8d78" stroke-width="2.5"/>'),
          ("More films", lambda x: "".join(f'<rect x="{x + 2}" y="{50 + t * 33}" width="122" height="30" rx="3" fill="#05080f"/>' + "".join(view(x + 6 + n * 39, 54 + t * 33, 36, 22, v, rx=1) for n, v in enumerate(q)) for t, q in enumerate(((WHOLE, BOTH, DOOR), (WHOLE, BOTH, TREE), (WHOLE, TREE, DOOR)))))]
    for n, (t, f) in enumerate(ax):
        x = 166 + n * 168
        o += f(x) + text(x + 62, 168, t, 15, 700)
    import analyze_scale as Z
    R = Z.load("vstar", "8B")
    C, T = R["C"], R["T"]
    v = lambda k: 100 * C[k].mean()  # noqa: E731
    # one dial at a time
    dials = [("Sharpness of the photo", "when deciding where to look", [(f"{p} MP", f"film {p},0,8,0.25") for p in ("0.5", "1", "2", "4")]), ("Number of frames", "in the film", [(str(f), f"film 4,0,{f},0.25") for f in (2, 4, 8, 16)]),
             ("Size of each frame", "in the film", [(n, f"film 4,0,8,{x}") for n, x in (("tiny", "0.0625"), ("small", "0.25"), ("big", "1"))]), ("Looking again", "extra rounds of pointing", [(n, f"film 4,{r},8,0.25") for n, r in (("none", 0), ("1", 1), ("2", 2))])]
    d = ""
    for n, (t, sub, ks) in enumerate(dials):
        x0 = n * 256
        d += text(x0, 18, t, 16, 700, a="start") + text(x0, 37, sub, 12.5, 400, "#aab4e2", "start") + f'<line x1="{x0}" x2="{x0 + 224}" y1="196" y2="196" stroke="#aab4e2" stroke-opacity=".5"/>'
        for m, (l, k) in enumerate(ks):
            h = (v(k) - 50) * 2.7
            d += f'<rect x="{x0 + 4 + m * 56}" y="{196 - h:.0f}" width="44" height="{h:.0f}" rx="4" fill="{"#4fc1c6" if n == 0 else "#8a95c9"}"/>' + text(x0 + 26 + m * 56, 190 - h, f"{v(k):.0f}", 14, 800) + text(x0 + 26 + m * 56, 214, l, 12.5, 400, "#aab4e2")
    # accuracy against tokens
    X = lambda t: 60 + (np.log2(t) - 8) / (14.2 - 8) * 800  # noqa: E731
    Y = lambda a: 250 - (a - 55) * 5.4  # noqa: E731
    g = "".join(f'<line x1="60" x2="860" y1="{Y(a):.0f}" y2="{Y(a):.0f}" stroke="#aab4e2" stroke-opacity=".18"/>' + text(50, Y(a) + 5, f"{a}%", 12.5, 400, "#aab4e2", "end") for a in (60, 70, 80, 90, 100)) + "".join(text(X(t), 272, f"{t:,}", 12.5, 400, "#aab4e2") for t in (500, 1000, 2000, 4000, 8000, 16000)) + text(460, 294, "tokens per question (finding + watching)", 13, 400, "#aab4e2")
    for nm, c, ks, dy in (("Plain photo, sharper and sharper", "#8a95c9", [f"photo@{p}" for p in ("0.25", "1", "2", "4", "8", "16")], 34), ("Point and film", "#4fc1c6", [f"film {p},0,8,0.25" for p in ("0.5", "1", "2", "4")] + ["film 4,0,8,1"], -14)):
        pts = [(X(T[k]), Y(v(k))) for k in ks]
        g += f'<polyline points="{" ".join(f"{a:.0f},{b:.0f}" for a, b in pts)}" fill="none" stroke="{c}" stroke-width="2.5"/>' + "".join(f'<circle cx="{a:.0f}" cy="{b:.0f}" r="5" fill="{c}" stroke="#0b1433" stroke-width="2"><title>{k}: {v(k):.1f}% at {T[k]:,.0f} tokens</title></circle>' for (a, b), k in zip(pts, ks))
        g += text(pts[-1][0] + (12 if dy < 0 else 0), pts[-1][1] + dy, nm, 14.5, 700, "currentColor", "start" if dy < 0 else "end")
    e, f = S.boot(C["film 4,0,8,1"] - C["photo@8"]), S.boot(C["film 4,0,8,0.25"] - C["photo@16"])
    hard = R["sure"] < np.median(R["sure"])
    hv = lambda k, m: 100 * C[k][m].mean()  # noqa: E731
    return (svg(1000, 196, o, "A fixed token budget can buy a sharper photo, more frames, bigger frames, another look or more films") +
            '<p class="one"><b>Finding the place costs tokens. Looking at it is cheap.</b></p>' + svg(1000, 222, d, "V* accuracy when one setting changes: photo sharpness for pointing, number of frames, frame size, extra rounds") +
            f'<p class="cap">V*, 191 questions, Qwen3-VL 8B. Each group changes one setting and keeps the others (4 MP photo for pointing, 8 small frames, no extra round). Bars start at 50%. With only 2 frames, a question about two objects shows just one of them. 1 MP is about 1,000 tokens; a tiny frame is 0.06 MP, a small one 0.25 MP.</p>'
            '<h4 style="margin:26px 0 6px;font-size:18px">Same tokens, who wins?</h4>' + svg(1000, 300, g, "Accuracy against tokens for the plain photo and for point and film on V*") +
            f'<p class="cap">Below about 4,000 tokens the two are close. At about 8,000 tokens the film leads by {e[0]:.1f} points ({e[1]:+.1f} to {e[2]:+.1f}). Point and film with 5,400 tokens does as well as the plain photo with 16,300 ({v("film 4,0,8,0.25"):.1f} against {v("photo@16"):.1f}). '
            f'Hard questions, the half where the model is least sure, gain the most: photo {hv("photo@4", hard):.0f}, film {hv("film 4,0,8,0.25", hard):.0f}. Easy ones hardly change: {hv("photo@4", ~hard):.0f} and {hv("film 4,0,8,0.25", ~hard):.0f}. '
            f'Next test, written down in advance: if finding is the bottleneck, pointing on a 16 MP photo should help more. The smaller models and two more benchmarks are running. The idea follows Snell et al., "Scaling LLM Test-Time Compute Optimally".</p>')


def build():
    g = gains()
    # figure 1: what each ingredient adds
    x0, top, rows = 330, 14, ""
    k = 560 / 22
    for i, (n, sub, d, lo, hi, w, c) in enumerate(g):
        y = 46 + i * 62
        rows += text(0, y + 12, n, 18, 700, a="start") + text(0, y + 32, sub, 13.5, 400, "#aab4e2", "start")
        rows += f'<rect x="{x0 + min(0, d) * k:.1f}" y="{y - 6}" width="{max(3, abs(d) * k):.1f}" height="30" rx="5" fill="{c}"/><line x1="{x0 + lo * k:.1f}" x2="{x0 + hi * k:.1f}" y1="{y + 32}" y2="{y + 32}" stroke="#aab4e2" stroke-width="2"/><line x1="{x0 + lo * k:.1f}" x2="{x0 + lo * k:.1f}" y1="{y + 28}" y2="{y + 36}" stroke="#aab4e2" stroke-width="2"/><line x1="{x0 + hi * k:.1f}" x2="{x0 + hi * k:.1f}" y1="{y + 28}" y2="{y + 36}" stroke="#aab4e2" stroke-width="2"/>'
        rows += text(x0 + max(3, d * k) + 12, y + 15, "no gain" if lo <= 0 <= hi else f"+{d:.0f} points", 18, 800, a="start") + text(1000, y + 15, w, 12.5, 400, "#aab4e2", "end")
    rows += f'<line x1="{x0}" x2="{x0}" y1="28" y2="{46 + 5 * 62 - 14}" stroke="currentColor" stroke-opacity=".5"/>'
    f1 = svg(1000, 46 + 5 * 62, rows, "Gain of each ingredient: right close-up, numbers, layout and smooth motion help; the video format itself does not")
    # figure 2: the method as a loop
    lane = '<rect x="0" y="30" width="1000" height="92" rx="12" fill="#4fc1c6" opacity=".13"/><rect x="0" y="136" width="1000" height="92" rx="12" fill="#f7e463" opacity=".11"/>' + text(18, 82, "AI model", 16, 800, "#4fc1c6", "start") + text(18, 188, "Code", 16, 800, "#f7e463", "start")
    f2 = svg(1000, 236, lane + node(140, 46, 168, 60, "1. Looks, guesses", "", "#4fc1c6", "#0b1433") + arrow(312, 76, 352, 76) + node(358, 46, 190, 60, "2. Points", "\"I need to see here\"", "#4fc1c6", "#0b1433") +
             '<path d="M453 108V160Q453 182 475 182H484" fill="none" stroke="currentColor" stroke-width="2" marker-end="url(#ARR)"/>' + node(492, 152, 220, 60, "3. Films the evidence", "zoom, tour or numbers", "#f7e463", "#0b1433") +
             '<path d="M716 182H734Q756 182 756 160V114" fill="none" stroke="currentColor" stroke-width="2" marker-end="url(#ARR)"/>' + node(672, 46, 168, 60, "4. Looks again", "", "#4fc1c6", "#0b1433") + arrow(844, 76, 880, 76) + node(886, 50, 98, 52, "Answer", "", "#eef1ff", "#0b1433"), "The model looks and points, code films the evidence, the model looks again and answers", top=22)
    done = lambda f: os.path.exists(P + f)  # noqa: E731
    todo = [("Beats the closest rival we re-ran", "+3.8 points over Zoom-Refine, 1,011 questions (sets we also used while building it)", "Done", "ok"), ("Fair tests: biggest photo, equal tokens, same views as pictures", "", "Done", "ok"),
            ("Proof that the pointed spot is what counts", "erase it: fails; show only it: better than the photo. Holds on three benchmarks and three model sizes", "Done", "ok"), ("Holds on data never used before", "MME-RealWorld, 1,919 questions, tests fixed in advance: +2.0 over Zoom-Refine, +4.8 with the simpler question. But much of the lead comes from saying 'not in the image' less often; a comparison without that answer is running, and so is the plain photo", "Partly", "mid"), ("Against HiVES, on its own model", "LLaVA-OneVision-2: V* 97.9 against its published 96.3, HR-Bench 4K 80.9 against 80.4, HR-Bench 8K 75.5 against 77.6. All too close to be certain", "Even", "mid"),
            ("Drawing the evidence beats describing it in words", "in counting: 8B +8.1, 4B +2.6, but 2B -6.3; zoom test", "Running", "mid"), ("One method for zooming and counting", "the model decides what to film. ZoomBench 69.0: +5.2 over Zoom-Refine. PixMo-Count 74.5: +7.7 over the photo, but 4.8 below the version made only for counting", "Works", "mid"), ("Several films, answers merged", "HR-Bench 4K 81.2 with 8 films: +3.5 over Zoom-Refine, significant; +2.0 over one film, not significant", "Promising", "mid"), ("Frames beat the same views in one image", "V*: the gain comes from left-or-right questions. Separate images do as well as a video. ZoomBench, HR-Bench 4K and a second model are next", "On V*", "ok"), ("How to spend a token budget", "V*, 8B: pointing on a sharper photo matters most, the film itself can be tiny. Two more benchmarks and smaller models are running", "First result", "ok"),
            ("A clear win for real video encoders", "today a tie with pictures at equal tokens", "Missing", "bad")]
    li = "".join(f'<li><span class="vd {c}">{s}</span><div><b>{esc(t)}</b>{"<span>" + esc(n) + "</span>" if n else ""}</div></li>' for t, n, s, c in todo)
    return f'''{T.CSS}<p class="q">What does turning a photo into a video give an AI model?</p>
<p class="big"><b>Our hypothesis:</b> the model often fails because it never gets a clear look, not because it cannot think. Let it point, let code film what it pointed at, and it answers better, with no training. <b>What helps is the evidence in the video, not the video format.</b></p>
<h3>The key experiment: take the evidence away</h3>{causal()}
<h3>One image or many frames, at the same cost{new('foi')}</h3>{same_tokens()}
<h3>Many films, one answer{new('foi')}</h3>{merged()}
<h3>How should a token budget be spent?{new('foi')}</h3>{budget()}
<h3>What each ingredient of the video adds</h3>{f1}<p class="cap">Gain in right answers per 100 questions, each measured against its own control. Thin lines: 95% uncertainty. The bars come from different tests, so they do not add up.</p>
<h3>The core method: point and film</h3>{f2}
<div class="four"><div><h4>What is new</h4><p>Filming a still photo with code for a model that is never trained. In our searches we found no earlier paper that does this.</p></div>
<div><h4>What we contribute</h4><p>A two-call method, a count video, and a clean test that separates the evidence from the video format.</p></div>
<div><h4>What surprised us</h4><p>In Qwen3-VL, a held video frame and a photo give exactly the same encoder output, bit for bit. The one model we tested that links frames does gain from smooth motion.</p></div>
<div><h4>Where it stops</h4><p>Harder reasoning sets like TreeBench, and more than about 20 objects.</p></div></div>
<h3>Ready for a top conference? Not yet</h3><p class="one">The story is clear and the tests are strict. These points decide whether it is strong enough:</p><ul class="todo">{li}</ul>
<p class="one"><b>If real video encoders win,</b> the paper becomes "film it for models that see motion", which is bolder. <b>If they do not,</b> it stays "the evidence counts, not the format", which the results already support.</p>'''


if __name__ == "__main__":
    for r in gains():
        print(r[0], "%+.1f [%+.1f, %+.1f]" % r[2:5], r[5])
    print(len(build()))
