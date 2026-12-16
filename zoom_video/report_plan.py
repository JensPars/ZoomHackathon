"""The report's first section: the paper in one picture (question, hypothesis, method, finding, novelty) and what is still missing."""
import html
import json
import os

import numpy as np

import stats as S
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
    todo = [("Beats the closest rival we re-ran, over three benchmarks", "+3.8 points over Zoom-Refine, 1,011 questions (sets we also used while building it)", "Done", "ok"), ("Fair tests: biggest photo, equal tokens, same views as pictures", "", "Done", "ok"),
            ("Holds on data never used before", "MME-RealWorld, 1,919 questions, plan fixed in advance", "Running", "mid"), ("Works on a second model family, against HiVES", "LLaVA-OneVision-2", "Running", "mid"),
            ("Drawing the evidence beats describing it in words", "in counting: 8B +8.1, 4B +2.6, but 2B -6.3; zoom test", "Running", "mid"), ("One method for zooming and counting", "today these are two separate pipelines", "Missing", "bad"),
            ("A clear win for real video encoders", "today a tie with pictures at equal tokens", "Missing", "bad")]
    li = "".join(f'<li><span class="vd {c}">{s}</span><div><b>{esc(t)}</b>{"<span>" + esc(n) + "</span>" if n else ""}</div></li>' for t, n, s, c in todo)
    return f'''<p class="q">What does turning a photo into a video give an AI model?</p>
<p class="big"><b>Our hypothesis:</b> the model often fails because it never gets a clear look, not because it cannot think. Let it point, let code film what it pointed at, and it answers better, with no training. <b>What helps is the evidence in the video, not the video format.</b></p>
<h3>The core finding: what each ingredient adds</h3>{f1}<p class="cap">Gain in right answers per 100 questions, each measured against its own control. Thin lines: 95% uncertainty. The bars come from different tests, so they do not add up.</p>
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
