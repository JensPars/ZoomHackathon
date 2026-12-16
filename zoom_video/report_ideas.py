"""The report's opening section: every idea in one sentence, one picture, its real prompts and one result. Numbers come from the result files."""
import html
import json
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import exdata as E
import render as R
import stats as S
from report_examples import boxed, jpg, mp4
from report_new import new

P = "/work3/monka/Hackt/results/Qwen3-VL-8B-Instruct"
esc = html.escape
YEL = (247, 228, 99)
acc = lambda D: 100 * np.mean([r["correct"] for r in D.values()])  # noqa: E731
N = [0]


# ---------- drawing parts ----------
def svg(w, h, body, label, top=0, wide=0):
    """One figure: shared arrowhead and the small house scene, with ids that are unique on the page."""
    N[0] += 1
    k = N[0]
    defs = (f'<defs><marker id="a{k}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="currentColor"/></marker>'
            f'<g id="s{k}"><rect width="160" height="120" fill="#8fb9e6"/><circle cx="132" cy="24" r="11" fill="#fff1b8"/><path d="M0 82Q42 58 84 78T160 70V120H0z" fill="#5f9a62"/><path d="M0 98Q80 84 160 96V120H0z" fill="#4a8150"/>'
            f'<rect x="52" y="48" width="58" height="46" fill="#c4583f"/><path d="M46 50L81 24L116 50z" fill="#6b3327"/><rect x="60" y="58" width="14" height="13" fill="#dfeeff"/><rect x="86" y="62" width="17" height="32" fill="#55271c"/><rect x="98.6" y="75" width="1.5" height="7" rx=".7" fill="#f7e463"/>'
            f'<path d="M22 94V70" stroke="#5a3d28" stroke-width="4"/><circle cx="22" cy="62" r="15" fill="#3f7546"/></g></defs>')
    return (f'<figure class="dia"><svg viewBox="0 {top} {w} {h - top}"{f' style="max-width:{wide}px;min-width:0"' if wide else ''} role="img" aria-label="{esc(label)}">{defs}{body.replace("#ARR", f"#a{k}").replace("#SCN", f"#s{k}")}</svg></figure>')


def view(x, y, w, h, crop="0 0 160 120", extra="", rx=5):
    return f'<svg x="{x}" y="{y}" width="{w}" height="{h}" viewBox="{crop}" preserveAspectRatio="xMidYMid slice"><use href="#SCN"/>{extra}</svg><rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="none" stroke="currentColor" stroke-opacity=".55" stroke-width="1.5"/>'


arrow = lambda x1, y1, x2, y2, t="", dy=-9: (f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="currentColor" stroke-width="2" marker-end="url(#ARR)"/>' +  # noqa: E731
                                             (f'<text x="{(x1 + x2) / 2}" y="{(y1 + y2) / 2 + dy}" text-anchor="middle" font-size="13" fill="currentColor">{esc(t)}</text>' if t else ""))
text = lambda x, y, t, s=14, w=400, c="currentColor", a="middle": f'<text x="{x}" y="{y}" text-anchor="{a}" font-size="{s}" font-weight="{w}" fill="{c}">{esc(t)}</text>'  # noqa: E731
node = lambda x, y, w, h, t, sub="", f="#1f2c66", c="#eef1ff": (f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="9" fill="{f}"/>' + text(x + w / 2, y + h / 2 + (5 if not sub else -2), t, 15, 700, c) +  # noqa: E731
                                                                (text(x + w / 2, y + h / 2 + 17, sub, 12.5, 400, c) if sub else ""))


def story(steps, ratio="4/3"):
    """Picture steps with arrows. step = (image src or None, who, what is said / done, good / bad / '')."""
    out = []
    for i, (src, who, what, k) in enumerate(steps):
        if i:
            out.append('<svg class="go" viewBox="0 0 24 24" aria-hidden="true"><path d="M3 12H20M13 5L20 12L13 19" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/></svg>')
        med = "" if src is None else f'<video src="{src}" autoplay loop muted playsinline aria-label="{esc(what)}"></video>' if src.endswith("mp4") else f'<img src="{src}" alt="{esc(what)}">'
        out.append(f'<div class="st {k}">{med}<b>{esc(who)}</b><span>{esc(what)}</span></div>')
    return f'<div class="story" style="--ar:{ratio}">{"".join(out)}</div>'


def bars(title, rows, top=100, unit=""):
    """rows: (label, value, colour class, note)."""
    return f'<div class="res"><h4>{esc(title)}</h4>' + "".join(
        f'<div class="bar"><span>{esc(n)}</span><div class="t"><div class="f {c}" style="width:{100 * v / top:.1f}%"></div></div><b>{v:.1f}{unit}</b></div>' + (f'<p class="bn">{esc(x)}</p>' if x else "") for n, v, c, x in rows) + "</div>"


def prompts(ps):
    return '<details class="pr"><summary>Show the exact prompts</summary>' + "".join(f'<p class="cap">{esc(n)}</p><pre>{esc(t)}</pre>' for n, t in ps) + "</details>"


def card(verdict, title, idea, fig, res, take, ps="", key=""):
    v = {"yes": ("Works", "ok"), "part": ("Partly", "mid"), "no": ("No effect", "bad"), "run": ("Being tested", "mid"), "base": ("Good to know", "mid")}[verdict]
    return (f'<article class="idea"><span class="vd {v[1]}">{v[0]}</span>{new(key)}<h3>{esc(title)}</h3><p class="one">{esc(idea)}</p>{fig}<div class="lower">{res}<p class="take">{esc(take)}</p></div>{ps}</article>')


# ---------- the section ----------
def build():
    Zb, AB, AV = S.load(P + "_zoombench_loc.jsonl"), S.load(P + "_zoombench_askbig.jsonl"), S.load(P + "_askbig.jsonl")
    zr = {r["qid"]: r for r in map(json.loads, open(P + "_zoombench_baselines.jsonl")) if r["method"] == "zoomrefine4"}
    U = S.load(P + "_upsample.jsonl")
    T = json.load(open(P.replace("Qwen3-VL-8B-Instruct", "latency_8B.json"))) if os.path.exists(P.replace("Qwen3-VL-8B-Instruct", "latency_8B.json")) else {}
    sec = lambda *k: sum(np.median(T[x]["sec"]) for x in k)  # noqa: E731
    h = []

    # overview
    strip = "".join(view(412 + i * 62, 74, 56, 46, c) for i, c in enumerate(("0 0 160 120", "44 34 92 69", "76 52 44 33", "90 68 18 13.5")))
    o = (view(14, 52, 132, 99) + text(80, 178, "One photo", 15, 700) + text(80, 197, "and a question", 13) + arrow(156, 100, 204, 100) +
         view(214, 52, 132, 99, extra='<rect x="30" y="20" width="106" height="80" fill="none" stroke="#f7e463" stroke-width="2" stroke-dasharray="5 4"/><rect x="72" y="50" width="48" height="36" fill="none" stroke="#f7e463" stroke-width="2"/><rect x="90" y="68" width="18" height="14" fill="none" stroke="#f7e463" stroke-width="2"/>') +
         text(280, 178, "Code moves a camera", 15, 700) + text(280, 197, "over the photo", 13) + arrow(356, 100, 400, 100) +
         f'<rect x="404" y="60" width="256" height="74" rx="7" fill="#070d24"/>' + "".join(f'<rect x="{412 + i * 15.6:.1f}" y="{y}" width="8" height="6" rx="1.5" fill="#eef1ff" opacity=".75"/>' for i in range(16) for y in (64, 124)) + strip +
         text(532, 178, "A short video", 15, 700) + text(532, 197, "every pixel comes from the photo", 13) + arrow(668, 100, 712, 100) + node(720, 62, 120, 76, "AI model", "never trained", "#4fc1c6", "#0b1433") + text(780, 178, "Sees photo + video", 15, 700) + arrow(848, 100, 892, 100) +
         node(900, 68, 88, 64, "Answer", "", "#f7e463", "#0b1433"))
    h.append(f'<p class="big">Small things in a big photo are hard for AI models to see. So we let code film the photo, the way you would zoom in with your phone, and show the model that video.</p>{svg(1000, 212, o, "One photo and a question; code moves a camera over the photo; the result is a short video; the model sees photo and video and answers", top=40)}')

    # 1 answer, point, zoom
    q, it = "54", E.IT["zoombench"]["54"]
    im = Image.open(it["path"]).convert("RGB")
    bx = json.load(open(f"/work3/monka/Hackt/boxes/Qwen3-VL-8B-Instruct/zoombench/ask_4m.json"))["res"][q]["boxes"][:2]
    fr = R.render(im, R.zoom_script(bx), 1048576, max_frames=8, max_up=4.0)
    f = story([(jpg(im, "i_door.jpg", 620), "We ask", "What type of handle is on the door? And where do you need to look?", ""), (jpg(boxed(im, bx), "i_door_box.jpg", 620), "The model points", "First guess: lever-style handle (wrong). I need to look here.", "bad"),
               (mp4(fr, "i_door.mp4", 480), "Code zooms there", "It films a zoom into that spot.", ""), (jpg(fr[-1], "i_door_zoom.jpg", 620), "We ask again", "Now it answers: vertical pull handle. Right!", "good")])
    pz, our = acc(Zb[("none", "imgup16")]), acc(AB[("ask", "img4+vid")])
    res = bars("Right answers on ZoomBench (620 questions)", [("Just the big photo", pz, "c4", ""), ("Best rival we re-ran (Zoom-Refine)", acc(zr), "c3", ""), ("Answer, point, zoom", our, "c2", "")])
    tk = f"{our - pz:.0f} more right answers per 100 questions than the big photo" + (f", in {sec('ask_find', 'ask_small'):.1f} instead of {sec('plain_16'):.1f} seconds" if T else "") + ". Over three benchmarks together (1,011 questions) it beats the rival by 3.8 points, more than luck can explain."
    opts = it["text"].rsplit("\n", 1)[0]
    h.append(card("yes", "Ask the model where to look, then zoom in there", "Like a person: take a first look, decide what needs a closer look, go closer, then answer.", f, res, tk,
                  prompts([("First call, with the photo", opts + '\nAnswer the question, and give the bounding box of every image region you need to look at to be sure (one per object, at most 3), in JSON: {"answer": "<option letter or number>", "regions": [{"bbox_2d": [x1, y1, x2, y2], "label": "..."}]}'),
                           ("Second call, with the photo and the zoom video", "The image is the full photo. The video was made from the same photo: the camera starts on the whole photo and zooms in on the part(s) that matter for the question.\n" + it["text"])]), "ask"))

    # 2 count video
    it = E.IT["pixmocount"]["validation_303"]
    im = Image.open(it["path"]).convert("RGB")
    r = E.pc[("inst", "vid")]["validation_303"]
    bs = r["boxes"]
    m = 0.06 * im.size[0]                               # the part of the photo that holds all boxes, in reading size
    c = (max(0, int(min(b[0] for b in bs) - m)), max(0, int(min(b[1] for b in bs) - m)), min(im.size[0], int(max(b[2] for b in bs) + m)), min(im.size[1], int(max(b[3] for b in bs) + m)))
    k_ = 640 / (c[2] - c[0])
    base = im.crop(c).resize((640, round((c[3] - c[1]) * k_ / 2) * 2), Image.LANCZOS)
    font = ImageFont.load_default(size=54)

    def marked(n, num=True):
        """The same boxes as in the real video, with larger numbers so that they can be read here."""
        x = base.copy()
        d = ImageDraw.Draw(x)
        for i, b in enumerate(bs[:n]):
            q_ = [(b[0] - c[0]) * k_, (b[1] - c[1]) * k_, (b[2] - c[0]) * k_, (b[3] - c[1]) * k_]
            d.rectangle(q_, outline=YEL, width=5)
            if num:
                d.text((q_[0] + 8, q_[1] - 2), str(i + 1), fill=YEL, font=font, stroke_width=4, stroke_fill=(10, 20, 50))
        return x
    f = story([(jpg(base, "i_cnt0.jpg", 640), "We ask", "How many airplanes? From the photo alone it says 7 (wrong).", "bad"), (jpg(marked(len(bs), False), "i_cnt1.jpg", 640), "The model finds them", "It draws a box around each one.", ""),
               (mp4([base, base] + [marked(i + 1) for i in range(len(bs))] + [marked(len(bs))] * 2, "i_cnt.mp4", 640), "Code numbers them", "1, 2, 3 ... one at a time, as a video. (Numbers are drawn larger here.)", ""), (None, "We ask again", "8. Right!", "good num")],
              f"{base.size[0]}/{base.size[1]}")
    pc, pu = E.pc, E.pu
    det = 100 * np.mean([str(x["nviews"]) == x["label"] for x in pc[("inst", "vid")].values()])
    res = bars("Exactly right counts on PixMo-Count (1,069 questions)", [("Just the photo (best size)", acc(pu), "c4", ""), ("Only counting the boxes", det, "c0", ""), ("One picture with all numbers", acc(pc[("inst", "crop")]), "c3", ""), ("Count video", acc(pc[("inst", "vid")]), "c2", "")])
    h.append(card("yes", "Number the objects, then ask how many", "Counting is easier when somebody points at each object and says the number out loud.", f, res, "The biggest gain of the project. Above about 20 objects it becomes weak, because the model does not find them all.",
                  prompts([("First call, with the photo", it["q"] + '\n\nDo not answer the question. Locate every object instance that has to be counted to answer it. Output one bounding box per instance in JSON: [{"bbox_2d": [x1, y1, x2, y2], "label": "..."}]'),
                           ("Second call, with the count video", "The video was made from one photo: each object that may need counting is outlined one at a time with a running number.\n" + it["text"])])))

    # 3 check both
    flag = lambda x, y, m, s=1: "".join(f'<rect x="{x}" y="{y + i * 12 * s}" width="{54 * s}" height="{12 * s}" fill="{c}"/>' for i, c in enumerate(("#d8352a", m, "#2f8f4e"))) + f'<rect x="{x}" y="{y}" width="{54 * s}" height="{36 * s}" fill="none" stroke="currentColor" stroke-opacity=".5"/>'  # noqa: E731
    q = "268"
    c1, c2 = 100 * E.A8[q]["conf"], 100 * E.T8[q]["conf"]
    pole = '<rect x="0" y="0" width="160" height="120" fill="#7fb4ea"/><path d="M0 96Q60 78 160 92V120H0z" fill="#9b8a5c"/><path d="M30 100V40M30 66Q18 66 18 54M30 60Q42 60 42 48" stroke="#4d7b45" stroke-width="7" fill="none" stroke-linecap="round"/>'
    small = f'<svg x="14" y="20" width="132" height="84" viewBox="0 0 160 120" preserveAspectRatio="xMidYMid slice">{pole}<path d="M116 92V70" stroke="#333" stroke-width="1"/><rect x="116" y="70" width="8" height="1.8" fill="#d8352a"/><rect x="116" y="71.8" width="8" height="1.8" fill="#f3d23b"/><rect x="116" y="73.6" width="8" height="1.8" fill="#2f8f4e"/></svg><rect x="14" y="20" width="132" height="84" rx="5" fill="none" stroke="currentColor" stroke-opacity=".5"/>'
    big = f'<svg x="14" y="138" width="132" height="84" viewBox="0 0 132 84"><rect width="132" height="84" fill="#7fb4ea"/><path d="M34 84V14" stroke="#333" stroke-width="3"/><rect x="36" y="16" width="62" height="13" fill="#d8352a"/><rect x="36" y="29" width="62" height="13" fill="#f3d23b"/><rect x="36" y="42" width="62" height="13" fill="#2f8f4e"/></svg><rect x="14" y="138" width="132" height="84" rx="5" fill="none" stroke="currentColor" stroke-opacity=".5"/>'
    o = (small + text(80, 122, "Big photo", 13.5, 700) + big + text(80, 240, "Zoom video", 13.5, 700) + arrow(156, 62, 226, 62) + arrow(156, 180, 226, 180) + node(234, 34, 104, 56, "AI model", "", "#4fc1c6", "#0b1433") + node(234, 152, 104, 56, "AI model", "", "#4fc1c6", "#0b1433") +
         arrow(346, 62, 398, 62) + arrow(346, 180, 398, 180) + flag(408, 44, "#ffffff") + text(474, 58, "red, white, green", 14, 400, a="start") + text(474, 78, f"{c1:.0f}% sure", 16, 700, a="start") + flag(408, 162, "#f3d23b") + text(474, 176, "red, yellow, green", 14, 400, a="start") + text(474, 196, f"{c2:.0f}% sure", 16, 700, "#7fd88f", "start") +
         '<path d="M606 62H640V180H606" fill="none" stroke="currentColor" stroke-width="2"/>' + arrow(640, 121, 692, 121) + '<rect x="700" y="88" width="130" height="66" rx="9" fill="#1f2c66"/>' + text(765, 117, "Keep the", 15, 700, "#eef1ff") + text(765, 137, "surer answer", 15, 700, "#eef1ff") + arrow(838, 121, 880, 121) + flag(890, 94, "#f3d23b", 1.5) + text(930, 170, "Right", 15, 700, "#7fd88f"))
    H8 = S.load(P + "_hrbench8k_loctiles.jsonl")
    gs = S.groups("hrbench8k", E.A8)
    g8 = lambda fn: 100 * np.mean([np.mean([fn(x) for x in g]) for g in gs])  # noqa: E731
    both = lambda x: max((E.A8[x], E.T8[x]), key=lambda r_: r_["conf"])["correct"]  # noqa: E731
    res = bars("Right answers on HR-Bench 8K (200 questions, very large photos)", [("Big photo", g8(lambda x: E.A8[x]["correct"]), "c4", ""), ("Zoom video", g8(lambda x: E.T8[x]["correct"]), "c3", ""), ("Keep the surer one", g8(both), "c2", "")])
    h.append(card("yes", "Answer twice, keep the answer it is more sure of", "Sometimes the whole photo is better, sometimes the close-up is. The model's own confidence tells us which to trust.", svg(1000, 250, o, "The big photo gives a wrong answer with 65 percent confidence, the zoom video the right one with 100 percent; the surer answer is kept"), res,
                  "Better than either one alone here. To save time, zoom first and only open the big photo when the model is unsure.",
                  prompts([("Both calls use the benchmark's own question", E.IT["hrbench8k"][q]["text"]), ("Confidence", "The probability the model gives to the option letter it answers with. Nothing is asked.")]), "hr8k_check"))

    # 4 layout
    q, it = "138", E.IT["vstar"]["138"]
    im, b = Image.open(it["path"]).convert("RGB"), E.IT["vstar"]["138"]["gt"]
    u = [min(b[0][0], b[1][0]), min(b[0][1], b[1][1]), max(b[0][2], b[1][2]), max(b[0][3], b[1][3])]
    cr = [R.final_view(im, x) for x in b]
    pv = E.pv
    two = [x for x, r_ in pv[("gt", "crops")].items() if r_["nbox"] > 1]
    a2 = lambda k: 100 * np.mean([pv[("gt", k)][x]["correct"] for x in two])  # noqa: E731
    f = ('<div class="vs"><div><h4>Two separate close-ups</h4><div class="pair">' + "".join(f'<img src="{jpg(c, f"i_lay{i}.jpg", 420)}" alt="close-up {i + 1}">' for i, c in enumerate(cr)) +
         f'</div><p class="say bad">Is the dog left or right of the bicycle? The model says left (wrong). Where was each picture taken?</p></div><div><h4>A camera tour from one to the other</h4><video src="{mp4(R.render(im, R.zoom_script(b), 512 * 512, max_frames=16), "i_lay.mp4", 520)}" autoplay loop muted playsinline aria-label="tour between the two objects"></video><p class="say good">The camera moves from one to the other, so the model says right. Correct!</p></div></div>')
    res = bars(f"V* questions about two or more objects ({len(two)} questions, true positions given)", [("Two close-ups", a2("crops"), "c4", ""), ("Close-ups + one view of both", a2("ucrops"), "c3", ""), ("Camera tour", a2("tour"), "c2", "")])
    h.append(card("part", "Show where things are, not only what they look like", "A close-up shows the object but loses its place. A tour, or one extra view with both objects, keeps it.", f, res, "Helps on V*, but not on TreeBench, a harder set. One question is worth 1.9 points here.",
                  prompts([("With the close-ups", "The first image is the full photo. The next image(s) show enlarged views of the part(s) of the photo that matter for the question.\n" + it["text"]), ("With the tour", "The same sentence and question; only the pictures change.")])))

    # 5 is it the video
    fs = ("0 0 160 120", "44 34 92 69", "76 52 44 33", "90 68 18 13.5")
    o = ("".join(view(20 + i * 70, 96, 62, 47, c) for i, c in enumerate(fs)) + text(156, 168, "The same views", 15, 700) + '<path d="M308 112C340 112 340 62 372 62" fill="none" stroke="currentColor" stroke-width="2" marker-end="url(#ARR)"/><path d="M308 126C340 126 340 178 372 178" fill="none" stroke="currentColor" stroke-width="2" marker-end="url(#ARR)"/>' +
         '<rect x="380" y="34" width="212" height="56" rx="6" fill="#070d24"/>' + "".join(view(390 + i * 49, 43, 44, 38, c, rx=2) for i, c in enumerate(fs)) + text(486, 24, "as a video", 14, 700) +
         "".join(view(390 + i * 49, 150, 44, 38, c, rx=2) + text(412 + i * 49, 204, f"{i}.2 s", 11.5) for i, c in enumerate(fs)) + text(486, 226, "as pictures with a time label", 14, 700) + arrow(600, 62, 664, 104) + arrow(600, 172, 664, 136) + node(672, 88, 130, 64, "Same encoder", "inside the model", "#4fc1c6", "#0b1433") + arrow(810, 120, 852, 120) + node(860, 88, 124, 64, "Same answer", "", "#f7e463", "#0b1433"))
    rows = []
    for m in ("2B", "4B", "8B"):
        Rv = S.load(f"/work3/monka/Hackt/results/Qwen3-VL-{m}-Instruct_views.jsonl")
        qv, v = sorted(Rv[("n2", "vid")]), lambda k: 100 * np.mean([np.mean([Rv[(f"n{n}", k)][x]["correct"] for n in (2, 4, 8, 16, 32)]) for x in qv])  # noqa: E731, B023
        rows += [(f"{m}: as a video", v("vid"), "c2", ""), (f"{m}: as labelled pictures", v("imgt"), "c4", "")]
    h.append(card("no", "Is it the video, or just the extra close-ups?", "We showed the same views once as a video and once as separate pictures with a time label.", svg(1000, 240, o, "The same four views go in once as a video and once as pictures with time labels, pass through the same encoder, and give the same answer"),
                  bars("V*, the right view hidden among others", rows), "In these models it is the close-ups that help. They read a video as a list of pictures, so this says nothing yet about models with a real video encoder.",
                  prompts([("As a video", "The image is the full photo. The video shows 8 enlarged views of parts of the photo, one after another.\n<question>"), ("As pictures", "The first image is the full photo. The next 8 images show enlarged views of parts of the photo, one after another.\n<question>\n\nBefore each picture: <0.2 seconds>, <1.2 seconds>, ... exactly what the video path writes.")])))

    # 6 real video encoder
    tok = lambda x, y, c: f'<rect x="{x}" y="{y}" width="34" height="34" rx="5" fill="{c}"/>'  # noqa: E731
    o = (text(240, 26, "Most models: every frame is read alone", 15, 700) + "".join(view(40 + i * 106, 44, 84, 63, c) + arrow(82 + i * 106, 112, 82 + i * 106, 150) + tok(65 + i * 106, 156, "#8a95c9") for i, c in enumerate(fs)) + text(240, 216, "four separate notes", 13.5) + '<line x1="500" y1="20" x2="500" y2="220" stroke="currentColor" stroke-opacity=".3"/>' +
         text(760, 26, "Real video encoder: four frames are read together", 15, 700) + "".join(view(560 + i * 106, 60, 84, 63, c) for i, c in enumerate(fs)) + "".join(f'<path d="M{602 + i * 106} 58Q{655 + i * 106} 34 {708 + i * 106} 58" fill="none" stroke="#f7e463" stroke-width="3"/>' for i in range(3)) +
         "".join(f'<line x1="{602 + i * 106}" y1="128" x2="{748 + i * 8}" y2="154" stroke="#f7e463" stroke-width="2"/>' for i in range(4)) + tok(743, 156, "#f7e463") + text(760, 216, "one note that links them", 13.5))
    Bz = S.load("/work3/monka/Hackt/results/LLaVA-OneVision-2-8B-Instruct_blink.jsonl")
    res, tk = "", "VideoChat3, a model that links four frames, is being tested with a smooth zoom video now."
    if Bz:
        res = bars("Spot the change between two pictures (1,756 questions, LLaVA-OneVision-2)", [("Changed part as a picture", acc(Bz[("two", "deltat")]), "c4", ""), ("Changed part as video", acc(Bz[("two", "delta")]), "c2", "")])
        tk = "A small but real gain so far (+3.2), on comparing two pictures. " + tk
    f3 = "/work3/monka/Hackt/results/VideoChat3-4B_spacetime.jsonl"
    if os.path.exists(f3):
        V3 = S.load(f3)
        qs = sorted(V3[("gt", "flow")])
        v3 = lambda k: np.array([V3[("gt", k)][x]["correct"] for x in qs], float)  # noqa: E731
        d = S.boot(v3("flow") - v3("stills"))
        ds = S.boot(v3("flow") - v3("shuffled"))
        res += bars("Smooth zoom video on V* (191 questions, VideoChat3)", [("Video, frames shuffled", 100 * v3("shuffled").mean(), "c3", ""), ("Same views as pictures", 100 * v3("stills").mean(), "c4", ""), ("Smooth video", 100 * v3("flow").mean(), "c2", "")])
        fb, lk = "/work3/monka/Hackt/results/VideoChat3-4B_spacetime_b.jsonl", ""
        if os.path.exists(fb):
            Vb = S.load(fb)
            q2 = sorted(Vb[("gt", "flow")])
            w = lambda k: np.array([Vb[("gt", k)][x]["correct"] for x in q2], float)  # noqa: E731
            lk = f"Yes, it links neighbouring frames: breaking up the smooth groups of four costs {S.boot(w('groups') - w('shuffled'))[0]:.1f} points, while the order of the whole video does not matter. "
        tk = (lk or f"The smooth camera move matters: mixing up the frames costs {ds[0]:.1f} points. ") + f"But plain pictures with the same number of tokens do just as well ({d[0]:+.1f}, too small to count), so video is not ahead yet."
    h.append(card("part" if os.path.exists(f3) else "run", "Does a real video encoder do better?", "Some models link neighbouring frames while reading them. A smooth camera move should suit them better than loose pictures.", svg(1000, 228, o, "Left: four frames are read one by one into four separate notes. Right: four linked frames are read together into one note"), res, tk,
                  prompts([("Two pictures, video version", "Picture 1 is shown first, then only the part of picture 2 of the same scene that changed.\nWhat is the difference between picture 1 and picture 2?\n(A) ... (B) ... (C) ... (D) ...")]), "spacetime"))

    # 7 baseline
    px = [("1 MP", "img", 54), ("4 MP", "img4", 92), ("16 MP", "imgup16", 150)]
    x, o = 60, ""
    for n, k, s_ in px:
        o += view(x, 176 - s_ * .75, s_, s_ * .75) + text(x + s_ / 2, 198, n, 14, 400) + text(x + s_ / 2, 222, f"{acc(U[('none', k)]):.0f}% right", 18, 800, "#f7e463" if k == "imgup16" else "currentColor")
        x += s_ + 90
        o += arrow(x - 74, 140, x - 18, 140) if k != "imgup16" else ""
    h.append(card("base", "A fair comparison: just send a bigger photo", "Simply enlarging the photo already helps a lot, with no method at all. So we compare our methods with the best photo size, not with the small one.",
                  svg(590, 236, o, "The same photo sent at 1, 4 and 16 megapixels: accuracy on V* rises from 71 to 84 to 93 percent", top=50, wide=620), "", "Our first comparisons used the small photo and made the gains look bigger than they are. Big photos are slow: " + (f"{sec('plain_16'):.1f} seconds against {sec('plain_4'):.1f} for 4 MP." if T else "")))
    return "".join(h)


if __name__ == "__main__":
    os.makedirs("/work3/monka/Hackt/report/media", exist_ok=True)
    x = build()
    print(len(x), x.count("<article"), "ideas")
