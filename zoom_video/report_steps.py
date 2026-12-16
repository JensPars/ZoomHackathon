"""Worked examples for the report: every intermediate output of one real question (what the model is asked, its literal reply, the boxes, the films, the scores).
Replies come from raw_replies.py (results/raw_replies.json), scores from the saved answers of multi.py and frames_or_image.py."""
import html
import json
import re

import numpy as np
from PIL import Image

import bench
import render as R
from report_examples import boxed, jpg, mp4

P = "/work3/monka/Hackt/results/Qwen3-VL-8B-Instruct"
esc = html.escape
YEL, TEAL = (247, 228, 99), (79, 193, 198)
MARG = ("1.2", "1.6", "3", "6")
RAW = json.load(open("/work3/monka/Hackt/results/raw_replies.json"))
CSS = """<style>
.step{display:grid;grid-template-columns:2.2em minmax(0,1fr);gap:4px 14px;margin:26px 0 0}.step>i{font-style:normal;font-weight:800;font-size:17px;width:2em;height:2em;border-radius:50%;background:var(--teal);color:#0b1433;display:grid;place-items:center}
.step h4{margin:4px 0 8px;font-size:19px}.step p{margin:0 0 10px;font-size:16.5px;line-height:1.5;max-width:70ch}
.ex{background:var(--panel);border-radius:14px;padding:22px 24px 26px;margin:22px 0}.ex>h3{margin:0 0 4px!important;font-size:22px}
.two{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:20px}.two h5,.films h5{margin:0 0 6px;font-size:16px}
.say{background:#070d24;border-left:3px solid var(--teal);border-radius:6px;padding:10px 14px;font:13.5px/1.5 ui-monospace,Menlo,Consolas,monospace;white-space:pre-wrap;overflow-wrap:anywhere;margin:6px 0 10px}.say.we{border-color:var(--mute);color:var(--mute)}
.films{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:14px}.film{background:#070d24;border-radius:10px;padding:8px;border:2px solid transparent}.film.hit{border-color:var(--ok)}.film.mis{border-color:#ff8d78}
.film img,.film video{width:100%;border-radius:6px}.film small{display:block;font-size:12px;color:var(--mute);margin:4px 2px 0}.film b{display:block;font-size:14.5px;margin:8px 2px 4px}.sc{display:grid;grid-template-columns:minmax(1.2em,auto) minmax(0,1fr) 2.8em;gap:3px 8px;font-size:13.5px;align-items:center}.sc div{height:10px;border-radius:3px;background:#8a95c9}.sc div.r{background:var(--ok)}.sc span:nth-child(3n){text-align:right;font-variant-numeric:tabular-nums}
.strip{display:grid;grid-template-columns:repeat(8,minmax(0,1fr));gap:6px;background:#05080f;padding:10px;border-radius:8px}.strip figure{margin:0}.strip img{width:100%;border-radius:3px}.strip figcaption{font-size:12.5px;color:var(--mute);text-align:center;margin-top:4px}
.five{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:14px}
@media(max-width:820px){.two{grid-template-columns:minmax(0,1fr)}.films,.five{grid-template-columns:repeat(2,minmax(0,1fr))}.strip{grid-template-columns:repeat(4,minmax(0,1fr))}.ex{padding:16px}}
</style>"""


def rows(f):
    D = {}
    for line in open(f):
        r = json.loads(line)
        if "arm" in r:
            D.setdefault(r["arm"], {})[r["qid"]] = r
    return D


def options(it):
    return dict(re.findall(r"^\(([A-K])\) (.+)$", it["text"], re.M))


def scores(d, it, short=False):
    """One bar per option; green = the right option."""
    o = options(it)
    return '<div class="sc">' + "".join(f'<span>{esc(k if short else o.get(k, k))}</span><div class="{"r" if k == it["label"] else ""}" style="width:{max(1.5, 100 * v):.0f}%"></div><span>{100 * v:.0f}%</span>' for k, v in d.items()) + "</div>"


def step(n, t, body):
    return f'<div class="step"><i>{n}</i><div><h4>{esc(t)}</h4>{body}</div></div>'


say = lambda t, who="": f'<div class="say{" we" if who else ""}">{esc((who + ": " if who else "") + t)}</div>'  # noqa: E731
play = lambda src, alt: f'<video src="{src}" autoplay loop muted playsinline aria-label="{esc(alt)}"></video>'  # noqa: E731


def film(im, bs, m):
    return R.render_cached(im, R.zoom_script(bs), 512 * 512, 8, max_up=4.0, margin=float(m))


def merged_scores(D, ks, q):
    L = list(D[ks[0]][q]["dist"])
    p = np.array([[max(D[k][q]["dist"][x], 1e-5) for x in L] for k in ks])
    s = np.exp(np.log(p / p.sum(1, keepdims=True)).mean(0))
    return dict(zip(L, s / s.sum()))


def one_film(q="180"):
    """What "one film" means: the eight real frames and the film itself."""
    it = {i["qid"]: i for i in bench.load("hrbench4k", 0)}[q]
    im, bs = R.photo(it["path"]), RAW[f"hrbench4k/{q}"]["old"]["one_4m"]["boxes"][:2]
    fr = film(im, bs, "1.6")
    s = "".join(f'<figure><img src="{jpg(f, f"st_one_{i}.jpg", 260)}" alt="Frame {i + 1}" loading="lazy"><figcaption>frame {i + 1}</figcaption></figure>' for i, f in enumerate(fr))
    return (f'<p class="one"><b>One film = one short silent video that code makes from one photo.</b> It has 8 frames and costs about 1,000 tokens. It starts on the whole photo and moves in on one place. '
            f'The model then sees only this film and the question, not the photo, and gives a score to every answer option.</p><div class="strip">{s}</div>')


def films(q, title, why):
    """Every step of "many films, one answer" for one HR-Bench 4K question."""
    it, D, raw = {i["qid"]: i for i in bench.load("hrbench4k", 0)}[q], rows(P + "_hrbench4k_multi.jsonl"), RAW[f"hrbench4k/{q}"]
    im, o = R.photo(it["path"]), options(it)
    A, B = raw["old"]["ask_4m"], raw["old"]["one_4m"]
    none = '"regions": []' in raw["ask"]
    pic = boxed(im, A["boxes"][:2] + B["boxes"][:2], None, [YEL] * len(A["boxes"][:2]) + [TEAL] * len(B["boxes"][:2]))
    h = step(1, "The photo and the question", f'<div class="two"><div><img src="{jpg(im, f"st_{q}_photo.jpg", 700)}" alt="The photo" loading="lazy"></div><div><p><b>{esc(it["q"])}</b></p><p>Options: {esc(", ".join(o.values()))}. Right answer: <b>{esc(o[it["label"]])}</b>.</p><p>First, the model answers from the photo alone. Its score for each option:</p>{scores(D["photo"][q]["dist"], it)}</div></div>')
    loc = "".join(say(l["prompt"].split(" Output its")[0], "We ask") + say(l["reply"].replace("```json", "").replace("```", "").strip()) for l in raw["locate"] if l["obj"] in B["objs"])
    h += step(2, "Where should the camera go? The model is asked in two ways", f'<div class="two"><div><h5 style="color:#f7e463">Place 1: from the whole question</h5>{say("Answer the question, and give the bounding box of every image region you need to look at to be sure.", "We ask")}{say(raw["ask"])}'
              f'<p>{"It gives up and points nowhere, so the code uses the middle of the photo (yellow box)." if none else "It points at the yellow box."}</p></div>'
              f'<div><h5 style="color:#4fc1c6">Place 2: from the object names</h5>{say("Which objects must be found in the image to answer this question?", "We ask")}{say(raw["names"])}{"<p>The first two names are used.</p>" if raw["names"].count(chr(34)) > 4 else ""}{loc}<p>The blue box{"es" if len(B["boxes"]) > 1 else ""} in the photo below.</p></div></div><img src="{jpg(pic, f"st_{q}_boxes.jpg", 760)}" alt="The photo with both places marked" loading="lazy" style="max-width:560px;width:100%">')
    cells = ""
    for nm, s, bx, c in (("Place 1", "ask", A["boxes"][:2], "#f7e463"), ("Place 2", "names", B["boxes"][:2], "#4fc1c6")):
        cells += f'<h5 style="grid-column:1/-1;color:{c}">{nm}, four zoom levels</h5>'
        for m, t in zip(MARG, ("very close", "close", "wider", "widest")):
            r = D[f"{s}@{m}"][q]
            cells += f'<div class="film {"hit" if r["correct"] else "mis"}">{play(mp4(film(im, bx, m), f"st_{q}_{s}_{m}.mp4", 300), f"{nm}, {t}")}<img src="{jpg(film(im, bx, m)[-1], f"st_{q}_{s}_{m}.jpg", 300)}" alt="Last frame" loading="lazy" style="margin-top:6px"><small>above: the film; below: its last frame</small><b>{t}: {esc(o[r["pred"]])} {"✓" if r["correct"] else "✗"}</b>{scores(r["dist"], it)}</div>'
    ks = [f"{s}@{m}" for s in ("ask", "names") for m in MARG]
    n = sum(D[k][q]["correct"] for k in ks)
    h += step(3, "Code makes 8 films, the model reads each one on its own", f'<p>Every box is one film and one separate answer. Green border: right. Red border: wrong. {n} of 8 are right.</p><div class="films">{cells}</div>')
    ms = merged_scores(D, ks, q)
    top = max(ms, key=ms.get)
    h += step(4, "Average the 8 scores, take the best option", f'<div style="max-width:460px">{scores(ms, it)}</div><p style="margin-top:12px"><b>Final answer: {esc(o[top])} {"✓" if top == it["label"] else "✗"}</b> {esc(why)}</p>')
    return f'<div class="ex"><h3>{esc(title)}</h3>{h}</div>'


def tiles(q, why):
    """What the model sees and answers in each version of the same-cost test, for one V* question."""
    it, D, raw = {i["qid"]: i for i in bench.load("vstar", 0)}[q], rows(P + "_foi_vstar.jsonl"), RAW[f"vstar/{q}"]
    im, o, bs = R.photo(it["path"]), options(it), raw["old"]["ask_4m"]["boxes"][:2]
    W, H = im.size
    fw, fh = R.frame_size(W, H, 512 * 512)
    v = [R.cam_crop(im, R.to_cam(s["box"] or (0, 0, W, H), W, H, fw / fh, 1.6 if s["box"] else 1.0, fw / 4.0), (fw, fh)) for s in R.zoom_script(bs)]
    sheet = Image.new("RGB", (2 * fw, 2 * fh))
    gap = Image.new("RGB", (2 * fw + 40, 2 * fh + 40), (20, 30, 72))
    for i, p in enumerate(v):
        sheet.paste(p, (fw * (i % 2), fh * (i // 2)))
        gap.paste(p, ((fw + 40) * (i % 2), (fh + 40) * (i // 2)))
    u = [min(bs[0][0], bs[1][0]), min(bs[0][1], bs[1][1]), max(bs[0][2], bs[1][2]), max(bs[0][3], bs[1][3])]
    close = R.render(im, R.zoom_script([u]), 1024 * 1024, max_frames=2, max_up=4.0)[-1]
    img = lambda p, n, alt: f'<img src="{jpg(p, f"st_v{q}_{n}.jpg", 460)}" alt="{esc(alt)}" loading="lazy">'  # noqa: E731
    cells = ""
    for t, k, m in (("The whole photo", "photo:1", img(boxed(im, bs, ["1", "2"]), "photo", "The photo")), ("One close-up", "close:1", img(close, "close", "One close-up")), ("4 views in one image", "grid4:1", img(sheet, "sheet", "Four views tiled in one image")),
                    ("4 separate images", "imgs4:1", img(gap, "imgs", "Four separate images")), ("The same 4 as a video", "video4:1", play(mp4([p for p in v for _ in range(2)], f"st_v{q}.mp4", 420), "The four views as a video"))):
        r = D[k][q]
        cells += f'<div class="film {"hit" if r["correct"] else "mis"}">{m}<b>{t}: {esc(o[r["pred"]])} {"✓" if r["correct"] else "✗"}</b>{scores(r["dist"], it)}</div>'
    return (f'<div class="ex"><h3>{esc(it["q"])}</h3><p style="margin:0 0 6px">Right answer: <b>{esc(o[it["label"]])}</b>. The boxes 1 and 2 are drawn here only to show where the model pointed. It replied:</p>{say(raw["ask"])}<div class="five">{cells}</div><p style="margin:14px 0 0;max-width:75ch">{esc(why)}</p></div>')
