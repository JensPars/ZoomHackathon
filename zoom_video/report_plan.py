"""The report's first section: the paper in one picture (question, hypothesis, method, finding, novelty) and what is still missing."""
import html
import json
import os

import numpy as np

import stats as S
from report_new import new
from report_ideas import arrow, node, svg, text, view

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


def same_tokens():
    """One image or many frames, at the same number of tokens (frames_or_image.py). Reads the saved part while the run is going."""
    f = Q8 + "_foi_vstar.jsonl"
    part = not os.path.exists(f)
    D = {}
    for line in open(f if not part else Q8 + "_foi_vstar.partial.jsonl"):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            break
        if "arm" in r:
            D.setdefault(r["arm"], {})[r["qid"]] = r["correct"]
    qs = [q for q in D["photo:1"] if all(q in x for x in D.values())]
    m = lambda k: 100 * np.mean([D[k][q] for q in qs])  # noqa: E731
    o = ""
    for i, (n, k, c) in enumerate((("The whole photo, one image", "photo:1", "#8a95c9"), ("One close-up, one image", "close:1", "#f7e463"), ("4 views tiled in one image", "grid4:1", "#f7e463"), ("The same 4 views, separate images", "imgs4:1", "#f7e463"), ("The same 4 views, as a video", "video4:1", "#4fc1c6"))):
        y = 10 + i * 40
        o += text(0, y + 19, n, 16, 700, a="start") + f'<rect x="330" y="{y}" width="{5.6 * m(k):.0f}" height="26" rx="5" fill="{c}"/>' + text(342 + 5.6 * m(k), y + 19, f"{m(k):.0f}%", 17, 800, a="start")
    d = S.boot(np.array([D["video4:1"][q] - D["grid4:1"][q] for q in qs], float))
    return svg(1000, 212, o, "Right answers at equal tokens: photo, close-up, tiled views, separate views, video") + (f'<p class="one"><b>At the same cost, every way of showing the close look beats the whole photo by a wide margin. So far it makes no difference whether it comes as one image, several images or a video.</b></p>'
            f'<p class="cap">Right answers on V*, {"first " if part else ""}{len(qs)} of 191 questions{", still running" if part else ""}, Qwen3-VL 8B, about 1,000 visual tokens each, plus one pointing step for all but the photo. Video minus tiled image: {d[0]:+.1f} points (95% range {d[1]:+.1f} to {d[2]:+.1f}). ZoomBench, HR-Bench 4K and LLaVA-OneVision-2 come next.</p>')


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
            ("Proof that the pointed spot is what counts", "erase it: fails; show only it: better than the photo. Holds on three benchmarks and three model sizes", "Done", "ok"), ("Holds on data never used before", "MME-RealWorld, 1,919 questions, tests fixed in advance: +2.0 over Zoom-Refine and +1.4 for the film over still close-ups, both significant; the test against the plain photo is running", "2 of 3", "ok"), ("Ahead of HiVES on a second model family", "LLaVA-OneVision-2 on V*: 97.9 with tile search against its published 96.3 (187 and 184 of 191 right, too close to be certain)", "Ahead", "mid"),
            ("Drawing the evidence beats describing it in words", "in counting: 8B +8.1, 4B +2.6, but 2B -6.3; zoom test", "Running", "mid"), ("One method for zooming and counting", "the model decides what to film. ZoomBench 69.0: +5.2 over Zoom-Refine. PixMo-Count 74.5: +7.7 over the photo, but 4.8 below the version made only for counting", "Works", "mid"), ("Several films, answers merged", "HR-Bench 4K 81.2 with 8 films: +3.5 over Zoom-Refine, significant; +2.0 over one film, not significant", "Promising", "mid"), ("Video beats the same views as images", "the test above; so far a tie", "Running", "mid"), ("How to spend a token budget", "frames, resolution, refinement rounds, number of films, model size", "Running", "mid"),
            ("A clear win for real video encoders", "today a tie with pictures at equal tokens", "Missing", "bad")]
    li = "".join(f'<li><span class="vd {c}">{s}</span><div><b>{esc(t)}</b>{"<span>" + esc(n) + "</span>" if n else ""}</div></li>' for t, n, s, c in todo)
    return f'''<p class="q">What does turning a photo into a video give an AI model?</p>
<p class="big"><b>Our hypothesis:</b> the model often fails because it never gets a clear look, not because it cannot think. Let it point, let code film what it pointed at, and it answers better, with no training. <b>What helps is the evidence in the video, not the video format.</b></p>
<h3>The key experiment: take the evidence away</h3>{causal()}
<h3>One image or many frames, at the same cost{new('foi')}</h3>{same_tokens()}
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
