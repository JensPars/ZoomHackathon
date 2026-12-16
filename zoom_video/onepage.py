"""The one-method page: Point and Film. Builds onepage/index.html and onepage/media from saved results (final_numbers.py, raw_replies.json)."""
import html
import json
import os
import re
import shutil
import subprocess
import tempfile

import numpy as np
from PIL import Image, ImageDraw

import bench
import final_numbers as F
import render as R

OUT = "/work3/monka/Hackt/onepage"
esc = html.escape
RAW = json.load(open("/work3/monka/Hackt/results/raw_replies.json"))


# ---------- pictures ----------
def jpg(im, name, side=700, q=86):
    im = im.convert("RGB").copy()
    im.thumbnail((side, side), Image.LANCZOS)
    im.save(f"{OUT}/media/{name}", quality=q)
    return f"media/{name}"


def mp4(frames, name, width=560):
    w, h = frames[0].size
    size = (round(width / 2) * 2, round(h * width / w / 2) * 2)
    with tempfile.TemporaryDirectory() as t:
        for i, f in enumerate(frames):
            f.resize(size, Image.LANCZOS).save(f"{t}/{i:03d}.png")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "2", "-i", f"{t}/%03d.png", "-c:v", "libopenh264", "-pix_fmt", "yuv420p", "-b:v", "1200k", f"{OUT}/media/{name}"], check=True)
    return f"media/{name}"


def marked(im, bs):
    im = im.copy()
    d, lw = ImageDraw.Draw(im), max(4, im.size[0] // 160)
    for b in bs:
        for c, w in (((255, 255, 255), lw * 2), ((230, 60, 30), lw)):
            d.rectangle([b[0] - w, b[1] - w, b[2] + w, b[3] + w], outline=c, width=w)
    return im


# ---------- the drawn scene ----------
N = [0]


def svg(w, h, body, label):
    N[0] += 1
    k = N[0]
    defs = (f'<defs><marker id="a{k}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="var(--ink)"/></marker>'
            f'<g id="s{k}"><rect width="160" height="120" fill="#a9d3f5"/><circle cx="132" cy="24" r="11" fill="#fff3c4"/><path d="M0 82Q42 58 84 78T160 70V120H0z" fill="#7cb87a"/><path d="M0 98Q80 84 160 96V120H0z" fill="#5f9f62"/>'
            f'<rect x="52" y="48" width="58" height="46" fill="#d8674a"/><path d="M110 48V94H96V48z" fill="#bd5238"/><path d="M46 50L81 24L116 50z" fill="#7a3a2b"/><rect x="60" y="58" width="14" height="13" fill="#eaf5ff"/><rect x="86" y="62" width="17" height="32" fill="#55271c"/><rect x="98.6" y="75" width="1.5" height="7" rx=".7" fill="#ffd54a"/>'
            f'<path d="M22 94V70" stroke="#6a4a30" stroke-width="4"/><circle cx="22" cy="62" r="15" fill="#4c8a52"/></g></defs>')
    return f'<div class="scroll"><svg class="dia" viewBox="0 0 {w} {h}" role="img" aria-label="{esc(label)}">{defs}{body.replace("#ARR", f"#a{k}").replace("#SCN", f"#s{k}")}</svg></div>'


def view(x, y, w, h, crop="0 0 160 120", extra="", rx=4):
    return f'<svg x="{x}" y="{y}" width="{w}" height="{h}" viewBox="{crop}" preserveAspectRatio="xMidYMid slice"><use href="#SCN"/>{extra}</svg><rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="none" stroke="var(--ink)" stroke-width="1.5"/>'


text = lambda x, y, t, s=15, w=400, c="var(--ink)", a="middle": f'<text x="{x}" y="{y}" text-anchor="{a}" font-size="{s}" font-weight="{w}" fill="{c}">{esc(t)}</text>'  # noqa: E731
arrow = lambda p: f'<path d="{p}" fill="none" stroke="var(--ink)" stroke-width="2.5" marker-end="url(#ARR)"/>'  # noqa: E731
BLOB = '<rect x="{0}" y="{1}" width="{2}" height="{3}" rx="3" fill="#9c9aa5"/><rect x="{0}" y="{1}" width="{2}" height="{3}" rx="3" fill="none" stroke="#e23c1e" stroke-width="1.8" stroke-dasharray="4 3"/>'
STOPS = ("0 0 160 120", "38 25 94 70", "62 43 66 50", "76 52 44 33")


def strip(x, y, w, n=4):
    """A piece of film with n frames."""
    fw = (w - 12 - 6 * (n - 1)) / n
    fh = fw * .75
    o = f'<rect x="{x}" y="{y}" width="{w}" height="{fh + 36}" rx="6" fill="#14171f"/>'
    for k in range(int(w // 16)):
        for yy in (y + 5, y + fh + 24):
            o += f'<rect x="{x + 6 + k * 16}" y="{yy}" width="8" height="6" rx="1.5" fill="#fff" opacity=".85"/>'
    return o + "".join(view(x + 6 + k * (fw + 6), y + 18, fw, fh, STOPS[k], rx=2) for k in range(n)), fh + 36


def pipeline():
    """The whole method in one picture."""
    card = lambda x, t, who: f'<rect x="{x}" y="46" width="236" height="286" rx="16" fill="var(--soft)"/>' + f'<rect x="{x}" y="46" width="236" height="44" rx="16" fill="var(--{who})"/><rect x="{x}" y="70" width="236" height="20" fill="var(--{who})"/>' + text(x + 118, 75, t, 19, 800, "var(--on)" if who == "model" else "#14171f")  # noqa: E731
    X = (0, 288, 576, 864)
    o = text(118, 26, "The AI model", 15, 700, "var(--model)") + text(694, 26, "Plain code", 15, 700, "var(--codet)") + text(982, 26, "The AI model", 15, 700, "var(--model)") + text(406, 26, "The AI model", 15, 700, "var(--model)")
    o += card(X[0], "1. Read", "model") + view(X[0] + 23, 108, 190, 142) + text(X[0] + 118, 280, "The photo and a question:", 15) + text(X[0] + 118, 304, "\"What colour is the door handle?\"", 14, 700)
    o += card(X[1], "2. Point", "model") + view(X[1] + 23, 108, 190, 142, "0 0 160 120", '<rect x="80" y="57" width="29" height="40" fill="none" stroke="#e23c1e" stroke-width="3"/>') + text(X[1] + 118, 280, "\"I need to look here.\"", 15, 700) + text(X[1] + 118, 304, "It gives a first guess and a box", 14)
    s, _ = strip(X[2] + 14, 124, 208)
    o += card(X[2], "3. Film", "code") + s + text(X[2] + 118, 226, "8 frames, 4 seconds", 14, 400, "var(--mute)") + text(X[2] + 118, 280, "Code zooms from the whole", 15) + text(X[2] + 118, 304, "photo into that place", 15)
    o += card(X[3], "4. Answer", "model") + view(X[3] + 16, 112, 92, 69) + strip(X[3] + 116, 112, 106, 2)[0] + text(X[3] + 118, 214, "sees the photo and the film", 14, 400, "var(--mute)") + f'<rect x="{X[3] + 58}" y="252" width="120" height="50" rx="12" fill="var(--ok)"/>' + text(X[3] + 118, 284, "Yellow", 20, 800, "var(--on)")
    for x in X[:3]:
        o += arrow(f"M{x + 240} 190H{x + 282}")
    return svg(1100, 344, o, "The method in four steps: the model reads the photo and question, points at the place it needs, code films that place, the model answers from photo and film")


def cases(T, pool):
    """What happens after pointing: nowhere, one place, several places."""
    box = lambda x, y, w, h: f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="none" stroke="#e23c1e" stroke-width="3"/>'  # noqa: E731
    pct = lambda k: [t["acc"][k] for n, t in T.items() if "several" in t["acc"]]  # noqa: E731
    gave = [t["gave_up"] for n, t in T.items() if "several" in t["acc"]]
    o = ""
    for n, (t, share, marks) in enumerate((("It points nowhere", f"{min(gave):.0f} to {max(gave):.0f}% of questions", ""), ("It points at one place", "most questions", box(80, 57, 29, 40)), ("It points at several places", f"{min(pct('several')):.0f} to {max(pct('several')):.0f}% of questions", box(80, 57, 29, 40) + box(6, 46, 32, 50)))):
        x = n * 376
        o += f'<rect x="{x}" y="0" width="348" height="386" rx="16" fill="var(--bg)"/>' + text(x + 174, 34, t, 19, 800) + text(x + 174, 56, share, 14, 400, "var(--mute)") + view(x + 24, 74, 144, 108, "0 0 160 120", marks)
        if n == 0:
            o += text(x + 258, 118, "“It cannot be", 15, 700, "var(--bad)") + text(x + 258, 138, "read.”", 15, 700, "var(--bad)") + arrow(f"M{x + 174} 194V216") + f'<rect x="{x + 34}" y="222" width="280" height="62" rx="12" fill="var(--model)"/>' + text(x + 174, 248, "Ask a simpler question", 17, 800, "var(--on)") + text(x + 174, 270, "“Locate the boat.”", 14.5, 400, "var(--on)") + arrow(f"M{x + 174} 290V312") + text(x + 174, 340, "Now it points. Film that place.", 16, 800)
        else:
            o += strip(x + 184, 92, 140, 2)[0] + arrow(f"M{x + 174} 194V216")
            if n == 1:
                o += f'<rect x="{x + 34}" y="222" width="280" height="62" rx="12" fill="var(--model)"/>' + text(x + 174, 260, "Answer at once", 17, 800, "var(--on)") + arrow(f"M{x + 174} 290V312") + text(x + 174, 340, "Done: one answer", 16, 800)
            else:
                for m, (a, b) in enumerate((("Answer", "at once"), ("Think with", "the photo"), ("Think with", "photo + film"))):
                    o += f'<rect x="{x + 14 + m * 108}" y="222" width="104" height="62" rx="12" fill="var(--model)"/>' + text(x + 66 + m * 108, 249, a, 14.5, 800, "var(--on)") + text(x + 66 + m * 108, 269, b, 13.5, 400, "var(--on)")
                o += arrow(f"M{x + 174} 290V312") + text(x + 174, 340, "Average the three answers", 16, 800)
        g = {0: pool["no simpler question"], 2: pool["film, no thinking"]}.get(n)
        if g:
            o += text(x + 174, 366, f"adds {g['d'][0]:+.1f} points overall", 14, 400, "var(--mute)")
    return svg(1100, 386, o, "Three cases after pointing: nowhere, ask a simpler question; one place, answer at once; several places, also think twice and average three answers")


# ---------- worked examples ----------
def opts(it):
    return dict(re.findall(r"^\(([A-K])\) (.+)$", it["text"], re.M))


def bars(d, it):
    o = opts(it)
    return '<div class="sc">' + "".join(f'<span>{esc(o.get(k, k))}</span><i><b class="{"r" if k == it["label"] else ""}" style="width:{max(1, 100 * v):.0f}%"></b></i><em>{100 * v:.0f}%</em>' for k, v in d.items()) + "</div>"


def verdict(p, it):
    ok = p == it["label"]
    return f'<p class="v {"y" if ok else "n"}">{"✓" if ok else "✗"} {esc(opts(it)[p])}</p>'


def example(key, title, note, data):
    """Every step for one question, from the saved rows of pf.py (--think)."""
    import route
    b, q = key.split("/")
    W, box, _, _ = route.load(b)
    it, p0 = {i["qid"]: i for i in bench.load(b, 0)}[q], W["photo"][q]
    im, g, bs = R.photo(it["path"]), bool(p0["A"]), box[q]
    fr = R.render(im, R.zoom_script(bs[:2]), 1024 * 1024, max_frames=8, max_up=4.0)
    k = key.replace("/", "_")
    st = "".join(f'<img src="{jpg(f, f"{k}_f{i}.jpg", 300)}" alt="Film frame {i + 1}" loading="lazy">' for i, f in enumerate(fr))
    say = lambda t: f'<pre>{esc(t)}</pre>'  # noqa: E731
    clean = lambda t: re.sub(r"\s+", " ", t.replace("```json", "").replace("```", "")).strip()  # noqa: E731
    point = f'<p>The model replies:</p>{say(clean(p0["reply"]))}'
    if not g:
        loc = [x for x in RAW[key]["locate"] if "bbox" in x["reply"]][0]
        point += f'<p class="alt">It points nowhere, so we ask the simpler question: <b>"Locate the {esc(loc["obj"])}."</b></p>{say(clean(loc["reply"]))}'
    ours, film_ = data[b][0]["ours"][q], W["A"][q]
    ans = f'<p>From the photo alone</p>{verdict(p0["pred"], it)}{bars(p0["dist"], it)}<p class="sep">With the film</p>{verdict(film_["pred"], it)}{bars(film_["dist"], it)}'
    think = ""
    if len(bs) >= 2:
        ans += f'<p class="sep">Several places, so it also thinks first. All three answers averaged:</p>{verdict(ours["pred"], it)}{bars(ours["dist"], it)}'
        if key in THINK:
            think = f'<div class="g2"><div><p><b>It thinks, looking at the photo:</b></p>{say(THINK[key]["photo"].strip())}</div><div><p><b>It thinks, looking at photo and film:</b></p>{say(THINK[key]["film"].strip())}</div></div>'
    return f'''<article class="ex"><h3>{esc(title)}</h3><p class="q">“{esc(it["q"])}” <span>Right answer: {esc(opts(it)[it["label"]])}</span></p>
<div class="g3"><section><h4 class="m">Point</h4><img src="{jpg(marked(im, bs), f"{k}_box.jpg")}" alt="The photo with the place marked" loading="lazy">{point}</section>
<section><h4 class="c">Film</h4><video src="{mp4(fr, f"{k}.mp4")}" autoplay loop muted playsinline aria-label="The film made from this photo"></video><p>The film the model watches: 8 frames, made by code from the photo.</p></section>
<section><h4 class="m">Answer</h4>{ans}</section></div><div class="strip">{st}</div>{think}<p class="note">{esc(note)}</p></article>'''


THINK = json.load(open("/work3/monka/Hackt/results/think_text.json")) if os.path.exists("/work3/monka/Hackt/results/think_text.json") else {}


# ---------- results ----------
def rows_of(f):
    D = {}
    for line in open(f):
        r = json.loads(line)
        if "arm" in r:
            D.setdefault(r["arm"], {})[r["qid"]] = r
    return D


def same_tokens():
    """Film against one image at equal tokens, three benchmarks (frames_or_image.py; main test fixed in advance: film minus tiled image)."""
    import stats as S
    A, P = {}, {"grid4:1": [], "photo:1": [], "imgs4:1": [], "close:1": []}
    for b in ("vstar", "zoombench", "hrbench4k"):
        D = rows_of(f"/work3/monka/Hackt/results/Qwen3-VL-8B-Instruct_foi_{b}.jsonl")
        gs = S.groups(b, list(D["photo:1"]))
        m = {k: np.array([np.mean([D[k][q]["correct"] for q in g]) for g in gs]) for k in ("photo:1", "grid4:1", "video4:1", "imgs4:1", "close:1")}
        A[b] = {k: 100 * v.mean() for k, v in m.items()}
        for k in P:
            P[k].append(m["video4:1"] - m[k])
    rng = np.random.default_rng(0)
    ci = {}
    for k, v in P.items():
        n = sum(map(len, v))
        bs = sum(x[rng.integers(0, len(x), (5000, len(x)))].sum(1) for x in v) * 100 / n
        ci[k] = (100 * sum(x.sum() for x in v) / n, *np.percentile(bs, [2.5, 97.5]))
    return A, ci, n


def scaling():
    """How accuracy grows along each setting (scale.py on V*, multi.py on HR-Bench 4K), and tokens against accuracy."""
    import analyze_scale as Z
    import stats as S
    Rz = Z.load("vstar", "8B")
    C, T = Rz["C"], Rz["T"]
    v = lambda k: 100 * C[k].mean()  # noqa: E731
    M = rows_of("/work3/monka/Hackt/results/Qwen3-VL-8B-Instruct_hrbench4k_multi.jsonl")
    gs = S.groups("hrbench4k", list(M["photo"]))

    def films(ks):
        def one(q):
            L = list(M[ks[0]][q]["dist"])
            p = np.array([[max(M[k][q]["dist"][c], 1e-5) for c in L] for k in ks])
            return float(L[int(np.log(p / p.sum(1, keepdims=True)).mean(0).argmax())] == M[ks[0]][q]["label"])
        return 100 * np.mean([np.mean([one(q) for q in g]) for g in gs])
    G = [("Sharper photo for pointing", "megapixels", [(p, v(f"film {p},0,8,0.25")) for p in ("0.5", "1", "2", "4")], 1), ("More frames", "frames in the film", [(str(f), v(f"film 4,0,{f},0.25")) for f in (2, 4, 8, 16)], 0), ("Bigger frames", "megapixels per frame", [(n, v(f"film 4,0,8,{x}")) for n, x in (("0.06", "0.0625"), ("0.25", "0.25"), ("1", "1"))], 0),
         ("More films", "films merged, HR-Bench 4K", [("1", films(["ask@1.6"])), ("2", films(["ask@1.6", "names@1.6"])), ("8", films([f"{s}@{m}" for s in ("ask", "names") for m in ("1.2", "1.6", "3", "6")]))], 0), ("Pointing again", "extra rounds", [(str(r), v(f"film 4,{r},8,0.25")) for r in (0, 1, 2)], 0)]
    d = ""
    for n, (t, sub, ks, hi) in enumerate(G):
        x0 = n * 222
        d += text(x0, 20, t, 15.5, 800, a="start") + text(x0, 39, sub, 13, 400, "var(--mute)", "start") + f'<path d="M{x0} 206H{x0 + 196}" stroke="var(--ink)" stroke-width="1.5"/>'
        for m, (l, a) in enumerate(ks):
            h = (a - 50) * 2.9
            d += f'<rect x="{x0 + m * 49}" y="{206 - h:.0f}" width="42" height="{h:.0f}" rx="4" fill="var(--{"model" if hi else "bar"})"/>' + text(x0 + 21 + m * 49, 199 - h, f"{a:.0f}", 15, 800) + text(x0 + 21 + m * 49, 226, l, 13.5, 400, "var(--mute)")
    X = lambda t: 70 + (np.log2(t) - 8) / 6.1 * 800  # noqa: E731
    Y = lambda a: 262 - (a - 55) * 5.6  # noqa: E731
    g = "".join(f'<path d="M70 {Y(a):.0f}H890" stroke="var(--bar)" stroke-opacity=".5"/>' + text(58, Y(a) + 5, f"{a}%", 13.5, 400, "var(--mute)", "end") for a in (60, 70, 80, 90, 100)) + "".join(text(X(t), 286, f"{t:,}", 13.5, 400, "var(--mute)") for t in (500, 1000, 2000, 4000, 8000, 16000)) + text(470, 310, "tokens per question, finding and watching together", 14, 400, "var(--mute)")
    for nm, c, ks, (dx, dy, an) in (("Sharper and sharper photo", "mute", [f"photo@{p}" for p in ("0.25", "1", "2", "4", "8", "16")], (0, 34, "end")), ("Point and Film", "model", [f"film {p},0,8,0.25" for p in ("0.5", "1", "2", "4")] + ["film 4,0,8,1"], (0, -16, "middle"))):
        pts = [(X(T[k]), Y(v(k))) for k in ks]
        g += f'<polyline points="{" ".join(f"{a:.0f},{b:.0f}" for a, b in pts)}" fill="none" stroke="var(--{c})" stroke-width="3"/>' + "".join(f'<circle cx="{a:.0f}" cy="{b:.0f}" r="6" fill="var(--{c})" stroke="var(--bg)" stroke-width="2"><title>{v(k):.1f}% at {T[k]:,.0f} tokens</title></circle>' for (a, b), k in zip(pts, ks)) + text(pts[-1][0] + dx, pts[-1][1] + dy, nm, 16, 800, f"var(--{c})", an)
    e = S.boot(C["film 4,0,8,1"] - C["photo@8"])
    return (svg(1100, 234, d, "Accuracy when one setting grows: photo sharpness for pointing, frames, frame size, films, pointing rounds") + '<p class="cap">Right answers in %; bars start at 50%. V*, 191 questions, except “More films”. Each group changes one setting and keeps the rest (pointing on a 4-megapixel photo, 8 frames of 0.25 megapixels, the film alone).</p><h3 style="margin-top:30px">Same tokens, who wins?</h3>' + svg(900, 318, g, "Accuracy against tokens for sharper photos and for Point and Film") +
            f'<p class="cap">V*. Below about 4,000 tokens the two are equal. At about 8,000 tokens the film leads by {e[0]:.1f} points ({e[1]:+.1f} to {e[2]:+.1f}), and with 5,400 tokens it matches the photo with 16,300.</p>')


sg = lambda t: f"{t[0]:+.1f} ({t[1]:+.1f} to {t[2]:+.1f})".replace("-", "−")  # noqa: E731


def hbar(n, v, cls, sub=""):
    return f'<div class="hb {cls}"><span>{esc(n)}{f"<small>{esc(sub)}</small>" if sub else ""}</span><i><b style="width:{v:.1f}%"></b></i><em>{v:.1f}</em></div>'


def build():
    shutil.rmtree(OUT, ignore_errors=True)
    os.makedirs(f"{OUT}/media")
    import analyze_causal as AC
    T, pool = F.table()
    A, ci, nsame = same_tokens()
    data = {b: F.load(b) for b in ("vstar", "zoombench", "hrbench4k")}
    ca = {(M, n): {k: 100 * x.mean() for k, x in v.items()} for M, n, k_, v in AC.table()}
    L = json.load(open("/work3/monka/Hackt/results/latency_8B.json"))
    sec = lambda *k: sum(float(np.median(L[x]["sec"])) for x in k)  # noqa: E731
    tok = lambda *k: sum(L[x]["prompt"] + L[x]["output"] for x in k)  # noqa: E731

    # hero: the canoe
    it = {i["qid"]: i for i in bench.load("hrbench4k", 0)}["180"]
    e, im = RAW["hrbench4k/180"], R.photo(it["path"])
    bs = e["old"]["one_4m"]["boxes"][:1]
    fr = R.render(im, R.zoom_script(bs), 1024 * 1024, max_frames=8, max_up=4.0)
    W, H = im.size
    wide = im.crop((0, int(H * .26), W, int(H * .26) + int(W * .56)))
    pw = max(e["photo16"], key=e["photo16"].get)
    ours = data["hrbench4k"][0]["ours"]["180"]
    o180 = opts(it)
    hero = f'''<div class="hero"><figure><img src="{jpg(wide, "hero_photo.jpg", 1100)}" alt="A wide photo of a lake with a tiny canoe"><figcaption>One photo. <b class="n">Model: “{esc(o180[pw])}” ✗</b></figcaption></figure>
<figure><video src="{mp4([f.crop((0, int(f.size[1] * .22), f.size[0], int(f.size[1] * .22) + int(f.size[0] * .56))) for f in fr], "hero.mp4", 720)}" autoplay loop muted playsinline aria-label="The film: the camera moves from the whole lake to the canoe"></video><figcaption>The same photo as a film. <b class="y">Model: “{esc(o180[ours["pred"]])}” ✓</b></figcaption></figure></div>
<div class="strip">{"".join(f'<img src="{jpg(f, f"hero_f{i}.jpg", 320)}" alt="Film frame {i + 1}">' for i, f in enumerate(fr))}</div>
<p class="cap" style="margin-top:12px">The question: “{esc(it["q"])}” Below the pictures: all 8 frames of the film. Same AI model both times (Qwen3-VL 8B), never trained for this.</p>'''

    # evidence 1: same tokens
    nm = F.NAME
    st = "".join(f'<section><h4>{nm[b]}</h4>{hbar("Whole photo", A[b]["photo:1"], "")}{hbar("Views in one image", A[b]["grid4:1"], "")}{hbar("Film", A[b]["video4:1"], "us")}</section>' for b in A)
    fs, fh = strip(700, 40, 330)
    sheet = "".join(view(x, y, 92, 69, STOPS[i], rx=0) for i, (x, y) in enumerate(((398, 22), (490, 22), (398, 91), (490, 91))))
    same = svg(1100, 226, view(60, 22, 184, 138) + text(152, 190, "Whole photo", 17, 800) + text(152, 212, "one image", 14, 400, "var(--mute)") + sheet + text(490, 190, "Views in one image", 17, 800) + text(490, 212, "4 views side by side", 14, 400, "var(--mute)") + fs + text(865, 190, "Film", 17, 800) + text(865, 212, "the same 4 views, one after another", 14, 400, "var(--mute)"), "Three ways to spend the same number of tokens: the whole photo, four views in one image, a film of the same four views")

    # evidence 2: erase test
    v = ca[("8B", "vstar")]
    cols = (("The photo", "photo", "0 0 160 120", "", ""), ("A random spot erased", "rand", "0 0 160 120", BLOB.format(20, 14, 25, 34), ""), ("The spot it pointed at erased", "erase", "0 0 160 120", BLOB.format(83, 61, 25, 34), "var(--bad)"), ("Only the film of that spot", "film", "76 52 44 33", "", "var(--ok)"))
    er = "".join(view(10 + i * 275, 10, 250, 188, c, x) + text(135 + i * 275, 226, t, 16, 700) + text(135 + i * 275, 276, f"{v[k]:.0f}%", 42, 800, col or "var(--ink)") for i, (t, k, c, x, col) in enumerate(cols))
    erase = svg(1100, 292, er, "Erasing a random spot changes nothing, erasing the spot the model pointed at ruins the answer, the film of that spot alone gives the best answers")
    other = "<div class=scroll><table><thead><tr><th>Same test</th><th>Photo</th><th>Random spot erased</th><th>Its spot erased</th><th>Only the film</th></tr></thead><tbody>" + "".join(f"<tr><td>{nm[n]}, {M} model</td>" + "".join(f"<td>{w[x]:.0f}%</td>" for x in ("photo", "rand", "erase", "film")) + "</tr>" for (M, n), w in ca.items() if (M, n) != ("8B", "vstar")) + "</tbody></table></div>"

    # main results
    order = (("photo, as sharp as possible", "Sharpest photo", ""), ("ZoomEye", "ZoomEye", ""), ("Zoom-Refine", "Zoom-Refine", ""), ("ours", "Point and Film", "us"))
    res = "".join(f'<section><h4>{nm[n]} <small>{t["n"]:,} questions</small></h4>' + "".join(hbar(l, t["acc"][k], c) for k, l, c in order if k in t["acc"]) + "</section>" for n, t in T.items())
    seen = {"vstar": (("LazyMCoT", 91.1), ("Plan, score, loop", 95.3)), "zoombench": (("Plan, score, loop", 60.8),), "hrbench4k": (("LazyMCoT", 80.4), ("Plan, score, loop", 83.1)), "hrbench8k": (("LazyMCoT", 77.4),)}     # plan, score, loop: the better of its two stopping rules on each benchmark
    res = mme = ""
    for n, t in T.items():
        b = [(l, t["acc"][k], c, "") for k, l, c in order if k in t["acc"]]
        b[-1:-1] = [(l, v_, "", "reported, not re-run") for l, v_ in seen.get(n, ())]
        if "tile search + film" in t["acc"]:
            b[-1:-1] = [("Tile search + film", t["acc"]["tile search + film"], "", "our slower variant")]
        sec_ = f'<section><h4>{nm[n]} <small>{t["n"]:,} questions{"" if "several" in t["acc"] else "; thinking step not run yet"}</small></h4>' + "".join(hbar(l, v_, c, s_) for l, v_, c, s_ in b) + "</section>"
        if n.startswith("mmerw"):
            mme += sec_
        else:
            res += sec_
    zr = pool["Zoom-Refine"]
    plain = pool["photo, as sharp as possible"]
    nb = len(T) - 1                                       # the stricter version is the same benchmark
    m1, m2 = T["mmerw"]["d"]["Zoom-Refine"], T["mmerw_fair"]["d"]["Zoom-Refine"]
    ban = f"With that answer forbidden for every method (“stricter”), our lead over Zoom-Refine shrinks from {m1[0]:+.1f} to {sg(m2)}" + (", so on this benchmark alone it is not certain." if m2[1] <= 0 else ".")
    parts = [("Film instead of still close-ups", pool["close-ups"]), ("The simpler question when it points nowhere", pool["no simpler question"]), ("Thinking first when there are several places", pool["film, no thinking"])]
    k = 300 / max(p["d"][2] for _, p in parts)
    pt = "".join(f'<div class="part"><h4>{esc(n)}</h4><p class="big">{p["d"][0]:+.1f}</p><svg viewBox="0 0 320 22" aria-hidden="true"><rect x="0" y="4" width="{p["d"][0] * k:.0f}" height="12" rx="3" fill="var(--model)"/><path d="M{p["d"][1] * k:.0f} 10H{p["d"][2] * k:.0f}" stroke="var(--ink)" stroke-width="2"/></svg><p class="cap">points, 95% range {p["d"][1]:+.1f} to {p["d"][2]:+.1f}, {p["n"]:,} questions</p></div>' for n, p in parts)
    cost = [("Tile search + film", sec("tiles_find", "tiles_tour"), tok("tiles_find", "tiles_tour"), ""), ("Zoom-Refine", sec("zoomrefine"), tok("zoomrefine"), ""), ("ZoomEye", sec("zoomeye"), tok("zoomeye"), ""), ("Point and Film", sec("ask_find", "ask_big"), tok("ask_find", "ask_big"), "us"), ("Sharpest photo", sec("plain_16"), tok("plain_16"), "")]
    ct = "".join(f'<div class="hb {c}"><span>{n}<small>{t:,.0f} tokens</small></span><i><b style="width:{100 * s / 5.2:.0f}%"></b></i><em>{s:.1f} s</em></div>' for n, s, t, c in cost)

    ex = "".join(example(*x, data) for x in EX)
    page = open("/work3/monka/Hackt/onepage_template.html").read()
    for a, b in dict(HERO=hero, PIPE=pipeline(), CASES=cases(T, pool), MME=mme, EXAMPLES=ex, SAME=same, SAMEBARS=st, ERASE=erase, RESULTS=res, PARTS=pt, COST=ct, SCALING=scaling()).items():
        page = page.replace(f"<!--{a}-->", b)
    nums = dict(ZRD=f"{zr['d'][0]:+.1f}", ZRCI=sg(zr["d"]), ZRN=f"{zr['n']:,}", NB=("zero one two three four five six".split())[nb], PLD=sg(plain["d"]), PLN=f"{plain['n']:,}", SAMEPH=f"{ci['photo:1'][0]:+.0f}", SAMEPHCI=sg(ci["photo:1"]), SAMEGRCI=sg(ci["grid4:1"]), SAMEIMG=sg(ci["imgs4:1"]), SAMECL=sg(ci["close:1"]), SAMEN=f"{nsame:,}",
                OTHER=other, BAN=ban, GAVE="; ".join(f"{nm[n]} {t['gave_up']:.0f}%" for n, t in T.items() if n != "mmerw_fair"), TIES=" and ".join(nm[n] for n, t in T.items() if n != "mmerw" and "photo, as sharp as possible" in t["d"] and t["d"]["photo, as sharp as possible"][1] <= 0),
                NOPLAIN=", ".join(nm[n] for n, t in T.items() if n != "mmerw_fair" and "photo, as sharp as possible" not in t["acc"]))
    import route
    tp = {}
    for n in ("vstar", "zoombench", "hrbench4k"):
        W, _, g_, _ = route.load(n)
        tp[n] = 100 * np.mean([np.mean([W["think:photo#0"][q]["correct"] for q in g]) for g in g_])
    nums["THINKP"] = ", ".join(f"{nm[n]} {v_:.1f}" for n, v_ in tp.items())
    for k_, n in (("TV", "vstar"), ("TZ", "zoombench"), ("T8", "hrbench8k")):
        nums[k_] = sg(T[n]["d"]["film, no thinking"])
    nums["SEV"] = "; ".join(f"{nm[n]} {t['acc']['several']:.0f}%" for n, t in T.items() if "several" in t["acc"])
    nums["FULL"] = ", ".join(nm[n] for n, t in T.items() if "several" in t["acc"])
    nums["PLDN"] = f"{plain['d'][0]:+.1f}"
    nums["TILE"] = sg(pool["tile search + film"]["d"])
    nums["MMEPL"], nums["MMEPT"] = (sg(T[k]["d"]["photo, as sharp as possible"]) for k in ("mmerw_fair", "mmerw"))
    nums["NOPLAINTXT"] = f"The photo-only runs for {nums['NOPLAIN']} are still going." if nums["NOPLAIN"] else ""
    for a, b in nums.items():
        page = page.replace("{{" + a + "}}", str(b))
    import route

    assert "{{" not in page, re.findall(r"\{\{\w+\}\}", page)
    open(f"{OUT}/index.html", "w").write(page)
    print("wrote", len(page), "bytes,", len(os.listdir(f"{OUT}/media")), "media files |", {k: (round(v['d'][0], 1), v['on']) for k, v in pool.items()}, ci)


EX = [("zoombench/308", "It points straight at the place", "The car hangs upside down. In the whole photo the plate is a smudge; in the film the model can read it."),
      ("hrbench4k/180", "It gives up, so we ask a simpler question", "The first reply says the number cannot be read. Asked only to find the boat, the same model finds it at once."),
      ("hrbench4k/411", "Several places, so it thinks first", "Answering at once gives four. Thinking about the photo alone also gives four. Thinking while it watches the film, it counts five, which tips the average to the right answer."),
      ("hrbench4k/786", "Where it fails", "The model marks several people, but our film visits at most two places, so the others are left out. Thinking does not repair that.")]

if __name__ == "__main__":
    build()
