"""Qualitative examples for the ideas tried since 15 December: what the model saw (re-rendered with the same code and saved boxes) and what each
method answered. Cases are picked by hand from the rule-based lists in exdata.py; each card says how often its case happens."""
import html
import json
import os
import re
import subprocess
import tempfile

from PIL import Image, ImageDraw, ImageFont

import exdata as E
import render as R

OUT = "/work3/monka/Hackt/report"
B8 = "/work3/monka/Hackt/boxes/Qwen3-VL-8B-Instruct/"
YEL, TEAL = (247, 228, 99), (79, 193, 198)
esc = html.escape
res = lambda f: json.load(open(B8 + f))["res"]  # noqa: E731


def jpg(im, name, side=900, q=85):
    im = im.convert("RGB")
    im.thumbnail((side, side), Image.LANCZOS)
    im.save(f"{OUT}/media/{name}", quality=q)
    return f"media/{name}"


def mp4(frames, name, width=640):
    w, h = frames[0].size
    s = min(1, width / w)
    size = (round(w * s / 2) * 2, round(h * s / 2) * 2)
    with tempfile.TemporaryDirectory() as t:
        for i, f in enumerate(frames):
            f.convert("RGB").resize(size, Image.LANCZOS).save(f"{t}/{i:03d}.png")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "2", "-i", f"{t}/%03d.png", "-c:v", "libopenh264", "-pix_fmt", "yuv420p", "-b:v", "900k",
                        f"{OUT}/media/{name}"], check=True)
    return f"media/{name}"


def boxed(im, boxes, labels=None, colors=None):
    im = im.copy()
    d, lw = ImageDraw.Draw(im), max(3, im.size[0] // 220)
    f = ImageFont.load_default(size=max(16, im.size[0] // 32))
    for i, b in enumerate(boxes):
        c = colors[i] if colors else YEL
        d.rectangle([b[0] - lw, b[1] - lw, b[2] + lw, b[3] + lw], outline=c, width=lw)
        if labels:
            d.text((min(b[0] + lw, im.size[0] * .9), max(0, b[1] - f.size * 1.4)), labels[i], fill=c, font=f, stroke_width=3, stroke_fill=(0, 0, 0))
    return im


def opt(it, p):
    m = dict(re.findall(r"^\(([A-K])\) (.+)$", it["text"], re.M))
    return f"{p}: {m[p]}" if p in m else str(p)


def card(kind, title, it, left, right, answers, note, freq):
    """left / right: (html media, caption); answers: (method, answer, confidence or None)."""
    good = {"win": ("Works", "ok"), "loss": ("Fails", "bad"), "same": ("No difference", "")}[kind]
    rows = "".join(f'<tr><td>{esc(n)}</td><td><b class="{"ok" if p == it["label"] else "bad"}">{esc(opt(it, p))} {"✓" if p == it["label"] else "✗"}</b></td><td class="n">{"" if c is None else f"{100 * c:.0f}%"}</td></tr>' for n, p, c in answers)
    med = "".join(f'<div>{m}<p class="cap">{esc(c)}</p></div>' for m, c in (left, right) if m)
    return (f'<div class="ex"><span class="tag p">{esc(title)}</span><span class="tag {good[1]}">{good[0]}</span><h3>{esc(it["q"])}</h3><p class="cap">Right answer: {esc(opt(it, it["label"]))}. {esc(freq)}</p>'
            f'<div class="two" style="margin-top:12px;grid-template-columns:repeat(auto-fit,minmax(min(100%,420px),1fr))">{med}</div><div class="scroll"><table style="margin-top:12px"><thead><tr><th>Method</th><th>Answer</th><th style="text-align:right">Confidence</th></tr></thead><tbody>{rows}</tbody></table></div><p style="margin-top:10px">{esc(note)}</p></div>')


img = lambda src, alt: f'<img src="{src}" alt="{esc(alt)}" loading="lazy" style="width:100%;border-radius:8px">'  # noqa: E731
vid = lambda src, alt: f'<video src="{src}" controls loop muted playsinline preload="metadata" aria-label="{esc(alt)}" style="width:100%;border-radius:8px"></video>'  # noqa: E731
opn = lambda it: Image.open(it["path"]).convert("RGB")  # noqa: E731
A = lambda n, D, q: (n, D[q]["pred"], D[q].get("conf"))  # noqa: E731
N = lambda k: len(E.RULES[k][1])  # noqa: E731
rev = lambda X, Y: (sum(X[q]["correct"] > Y[q]["correct"] for q in X), sum(X[q]["correct"] < Y[q]["correct"] for q in X))  # noqa: E731   (fixed, broken)


def build():
    h = []
    # answer, point, zoom
    bx = res("zoombench/ask_4m.json")
    t = f"Over 620 questions the method is right and the plain photo wrong {N('ask_beats_plain')} times; the reverse happens {N('ask_loss')} times."
    for k, q, note in (("win", "481", "The pot is small in the photo. The model points at it, and close up the material is clear."),
                       ("win", "54", "The handle cannot be made out in the photo. Close up it is clear."),
                       ("loss", "435", "The zoom makes the model very sure of the wrong trim level; with only the enlarged photo it was right.")):
        it, b = E.IT["zoombench"][q], bx[q]["boxes"][:2]
        im = opn(it)
        fr = R.render(im, R.zoom_script(b), 1048576, max_frames=8, max_up=4.0)
        h.append(card(k, "Answer, point, zoom", it, (img(jpg(boxed(im, b), f"n_ask{q}.jpg"), "photo with the region the model pointed at"), f"The photo; yellow: where the model pointed. Its first answer in that call: {bx[q]['first']}."),
                      (vid(mp4(fr, f"n_ask{q}.mp4"), "zoom tour"), "The zoom tour it then saw."), [A("Plain photo, 16 MP", E.zplain, q), A("Zoom-Refine", E.zr, q), A("Answer, point, zoom", E.ask, q)], note, t))
    # count
    for k, b, q, P_, C, note, t in (("win", "pixmocount", "validation_303", E.pu, E.pc, "The numbers leave no doubt; from the plain photo the model misses one.", f"Over 1,069 questions: right where the best plain photo is wrong {N('count_win')} times, the reverse {N('count_loss')} times."),
                                    ("win", "pixmocount", "test_292", E.pu, E.pc, "Birds that blend into the grass: marking them one by one helps.", "Same benchmark."),
                                    ("loss", "countqa", "270_0", E.cu, E.cq, "The model drew one box around the whole pile instead of one per almond, so the video has nothing useful to show. Finding too few separate objects is the main reason the method fails above 20.", f"Above 20 objects the count video is wrong on {N('count_big_fail')} of 166 questions.")):
        it, r = E.IT[b][q], C[("inst", "vid")][q]
        im = opn(it)
        fr = R.count_frames(im, r["boxes"])
        ans = [A("Plain photo, 4 MP", P_, q), ("Number of boxes found", str(r["nviews"]), None), A("Numbered image", C[("inst", "crop")], q), A("Count video", C[("inst", "vid")], q)]
        h.append(card(k, "Count video", it, (img(jpg(fr[-1], f"n_cnt{q}.jpg"), "photo with numbered objects"), "The last frame, with every box the model drew, numbered."), (vid(mp4(fr, f"n_cnt{q}.mp4"), "numbers appear one at a time"), "The count video."), ans, note, t))
    # check both
    tb = res("hrbench8k/tiles_1m_0.5_2_2.json")
    t = f"Over the 200 questions (first option order), the check fixes {N('check_win')} and breaks {N('check_loss')}."
    for k, q, note in (("win", "268", "From the photo the model is only fairly sure. The zoom shows the flag clearly, so the more confident answer wins."), ("loss", "96", "The search zoomed in on the wrong sign (a hotel). The zoom answer is still slightly more confident, so the check picks it.")):
        it, b = E.IT["hrbench8k"][q], tb[q]["boxes"][:2]
        im = opn(it)
        h.append(card(k, "Check both, keep the surer answer", it, (img(jpg(boxed(im, b), f"n_chk{q}.jpg"), "photo with the region found"), "HR-Bench 8K photo; yellow: the region the search found."),
                      (vid(mp4(R.render(im, R.zoom_script(b), 512 * 512, max_frames=16), f"n_chk{q}.mp4"), "zoom tour"), "The zoom tour."), [A("Photo, 16 MP", E.A8, q), A("Zoom tour", E.T8, q), ("Check: keeps the surer one", E.T8[q]["pred"], E.T8[q]["conf"])], note, t))
    # zoom first
    q, o = "24", res("one_4m.json")
    it, b = E.IT["vstar"][q], o[q]["boxes"][:2]
    im, V = opn(it), E.vc[("one4m", "img+vid")]
    sure = sum(V[x]["conf"] >= .9 for x in V)
    h.append(card("win", "Zoom first, big photo only if unsure", it, (img(jpg(boxed(im, b), "n_first.jpg"), "photo with the region found"), "Yellow: the box found in one call."), (vid(mp4(R.render(im, R.zoom_script(b), 512 * 512, max_frames=16), "n_first.mp4"), "zoom tour"), "The zoom tour."),
                  [A("Big photo, 16 MP (skipped here)", E.vu, q), A("Zoom tour", V, q)], "The zoom answer is more than 90% sure, so the 16 MP photo is never read. Here it would also have been wrong.", f"On V* the big photo is skipped for {sure} of {len(V)} questions."))
    # layout
    q = "139"
    it = E.IT["vstar"][q]
    im, b = opn(it), it["gt"]
    crops = [R.final_view(im, x) for x in b]
    w, hh = crops[0].size
    s = Image.new("RGB", (w, hh * len(crops) + 8), (14, 26, 66))
    for i, c in enumerate(crops):
        s.paste(c, (0, i * (hh + 8)))
    pv = E.pv
    h.append(card("win", "Zoom tour keeps the layout", it, (img(jpg(s, "n_lay_crops.jpg"), "two separate crops"), "Plain crops: each object is clear, but where they are is lost."), (vid(mp4(R.render(im, R.zoom_script(b), 512 * 512, max_frames=16), "n_lay.mp4"), "tour between the two objects"), "The tour: first object, both, second object."),
                  [A("Photo + plain crops", pv[("gt", "crops")], q), A("Photo + union view + crops", pv[("gt", "ucrops")], q), A("Photo + tour", pv[("gt", "tour")], q)], "Telling left from right is easier when one view shows both objects. A single extra view of both works here too.", f"Annotated boxes, V*, 191 questions: the tour fixes {N('layout_win')} and breaks {N('layout_loss')}."))
    same = sum(pv[("gt", "tourcam")][x]["pred"] == pv[("gt", "tourvid")][x]["pred"] for x in pv[("gt", "tourvid")])
    h.append(card("same", "Video or the same views as images", it, ("", ""), ("", ""), [A("Tour views as images with timestamps", pv[("gt", "tourcam")], q), A("The same tour as a video", pv[("gt", "tourvid")], q)], "Same views, same answer. The video format adds nothing here.", f"The two give the same answer on {same} of 191 questions."))
    # camera speed
    q = "140"
    it = E.IT["vstar"][q]
    im = opn(it)
    v0, v2 = (mp4(R.render(im, R.tour_script(it["gt"], "tour", d), 512 * 512, max_frames=16), f"n_speed{d}.mp4") for d in (0, 2))
    h.append(card("win", "Camera speed: pause on each target", it, (vid(v0, "tour without pauses"), "No pause: the camera keeps moving."), (vid(v2, "tour with pauses"), "Pausing 2 frames on each object."), [A("No pause", E.tj[("gt", "img+tvid@tour:0")], q), A("2-frame pause", E.tj[("gt", "img+tvid@tour:2")], q)],
                  "Without a pause, the video shows each object close up for an instant at most.", "V*, 191 questions: pausing fixes %d and breaks %d." % rev(E.tj[("gt", "img+tvid@tour:2")], E.tj[("gt", "img+tvid@tour:0")])))
    # thinking
    ar = ("one4m", "img4+crop")
    al = [x for x in E.ct[ar]]
    w_, l_ = sum(E.ct[ar][x]["correct"] > E.dr[ar][x]["correct"] for x in al), sum(E.ct[ar][x]["correct"] < E.dr[ar][x]["correct"] for x in al)
    for k, q, note in (("win", "648", "Reasoning brings in what the model knows about the order of the faces."), ("loss", "300", "The reasoning talks itself out of the right answer.")):
        it = E.IT["hrbench4k"][q]
        tx = re.sub(r"[*#]+", "", E.ct[ar][q]["think"]).strip()
        tx = tx if len(tx) < 900 else tx[:420].rsplit(" ", 1)[0] + " [...] " + tx[-420:].split(" ", 1)[1]
        h.append(card(k, "Think before answering", it, (img(jpg(opn(it), f"n_think{q}.jpg"), "photo"), "HR-Bench 4K photo (the model also sees a crop)."), (f'<pre style="white-space:pre-wrap">{esc(tx)}</pre>', "What the model wrote (shortened if long)."), [A("Direct answer", E.dr[ar], q), A("After thinking", E.ct[ar], q)], note,
                      f"Over all 800 rows thinking fixes {w_} and breaks {l_}."))
    # searches
    bi, so = res("bin_2m_0.25_1.json"), res("som_1m_0.15_1.json")
    at = json.load(open("/work3/monka/Hackt/attn/Qwen3-VL-8B-Instruct_px1048576_k16.json"))["res"]
    q = "24"
    it = E.IT["vstar"][q]
    im = opn(it)
    st = [x["view"] for x in bi[q]["trace"][0]["steps"]]
    st = [v for i, v in enumerate(st) if i == 0 or v != st[i - 1]][1:]
    pk = [x["peak"] for x in at[q]["objects"][0]["seeds"]]
    ai = im.copy()
    d, rad = ImageDraw.Draw(ai), im.size[0] // 60
    f = ImageFont.load_default(size=rad * 2)
    for i, (x, y) in enumerate(pk):
        d.ellipse([x - rad, y - rad, x + rad, y + rad], outline=TEAL, width=max(4, rad // 5))
        d.text((x + rad * 1.2, y - rad), str(i + 1), fill=TEAL, font=f, stroke_width=3, stroke_fill=(0, 0, 0))
    pal = [tuple(round(a + (b_ - a) * i / max(1, len(st) - 1)) for a, b_ in zip((110, 125, 190), YEL)) for i in range(len(st))]
    ai = boxed(ai, it["gt"], colors=[YEL])
    h.append(f'<div class="ex"><span class="tag p">Finding the object: binary search and attention</span><span class="tag ok">Works</span><h3>Looking for: {esc(bi[q]["objs"][0])}</h3><p class="cap">Share of V* targets in the final view at 8B: binary search 96.7%, one direct question on a 4 MP photo 96.3%.</p>'
             f'<div class="two" style="margin-top:12px;grid-template-columns:repeat(auto-fit,minmax(min(100%,420px),1fr))"><div>{img(jpg(boxed(im, st, [str(i + 1) for i in range(len(st))], pal), "n_bin.jpg"), "nested search views")}<p class="cap">Binary search: each numbered box is the part kept at that step.</p></div>'
             f'<div>{img(jpg(ai, "n_att.jpg"), "attention peaks")}<p class="cap">Attention: circles are the strongest peaks for the object; yellow is the annotated target.</p></div></div><p style="margin-top:10px">Both find small objects, but asking once on a sharp photo is about as good and simpler.</p></div>')
    hit = lambda g, v: v[0] <= (g[0] + g[2]) / 2 <= v[2] and v[1] <= (g[1] + g[3]) / 2 <= v[3]  # noqa: E731
    miss = [x for x in so if len(E.IT["vstar"][x]["gt"]) == 1 and so[x]["trace"] and len(so[x]["trace"][0]["steps"]) > 1 and not hit(E.IT["vstar"][x]["gt"][0], so[x]["trace"][0]["steps"][1]["view"])]
    q = next(x for x in ("9", "65", "45", "82", "78") if x in miss) if any(x in miss for x in ("9", "65", "45", "82", "78")) else miss[0]
    it = E.IT["vstar"][q]
    im = opn(it)
    (W, H), o_ = im.size, 0.15
    cells = [[max(0, (c + .5) * W / 3 - W / 6 * (1 + o_)), max(0, (r + .5) * H / 3 - H / 6 * (1 + o_)), min(W, (c + .5) * W / 3 + W / 6 * (1 + o_)), min(H, (r + .5) * H / 3 + H / 6 * (1 + o_))] for r in range(3) for c in range(3)]
    cn = [("red", (235, 45, 45)), ("green", (40, 190, 70)), ("blue", (45, 100, 240)), ("yellow", (245, 225, 40)), ("purple", (160, 70, 210)), ("orange", (250, 145, 30)), ("pink", (245, 120, 190)), ("cyan", (40, 215, 225)), ("white", (250, 250, 250))]
    v1 = so[q]["trace"][0]["steps"][1]["view"]
    pick = min(range(9), key=lambda i: sum(abs(a - b_) for a, b_ in zip(cells[i], v1)))
    cm = im.copy()
    d, lw = ImageDraw.Draw(cm), max(4, W // 250)
    f = ImageFont.load_default(size=max(18, W // 34))
    for (n, c), b in zip(cn, cells):
        d.rectangle([b[0] + lw, b[1] + lw, b[2] - lw, b[3] - lw], outline=c, width=lw)
        d.text((b[0] + 3 * lw, b[1] + 2 * lw), n, fill=c, font=f, stroke_width=3, stroke_fill=(0, 0, 0))
    g = it["gt"][0]
    h.append(f'<div class="ex"><span class="tag p">Finding the object: choose a coloured box</span><span class="tag bad">Fails</span><h3>Looking for: {esc(so[q]["objs"][0])}</h3><p class="cap">At this setting the target ends up in view for only 70% of V* targets (8B); the first pick is already wrong on {len(miss)} of the one-object questions.</p>'
             f'<div class="two" style="margin-top:12px;grid-template-columns:repeat(auto-fit,minmax(min(100%,420px),1fr))"><div>{img(jpg(cm, "n_som.jpg"), "photo with nine coloured boxes")}<p class="cap">The model is asked which coloured box holds the object. It chose: {cn[pick][0]}.</p></div>'
             f'<div>{img(jpg(boxed(im, [v1, g], ["chosen", "target"], [(232, 69, 44), YEL]), "n_som2.jpg"), "chosen box and true target")}<p class="cap">Red: the chosen part. Yellow: where the object really is.</p></div></div><p style="margin-top:10px">One wrong pick at the first step cannot be undone, and small objects are easy to miss at this size.</p></div>')
    # director
    q = "54"
    it, r = E.IT["vstar"][q], E.di[("director", "img+dir")][q]
    im = opn(it)
    h.append(card("loss", "Model chooses the camera move", it, (img(jpg(boxed(im, r["boxes"][:1] + it["gt"], ["asked for", "target"], [(232, 69, 44), YEL]), "n_dir.jpg"), "region asked for and true target"), f"The model wrote {r['loc']}. Red: what that shows. Yellow: the scooter."),
                  (vid(mp4(R.render(im, R.zoom_script(r["boxes"][:2]), 512 * 512, max_frames=16), "n_dir.mp4"), "video the model asked for"), "The video it asked for."), [A("Plain photo, native size", E.di[("none", "img4")], q), A("Photo + its own video", E.di[("director", "img+dir")], q)], "Its targets are coarse grid cells, so the view is far too wide to show a small object.", "V*, 191 questions: against the plain photo it fixes %d and breaks %d." % rev(E.di[("director", "img+dir")], E.di[("none", "img4")])))
    # loupe
    q = "9"
    it = E.IT["vstar"][q]
    im = opn(it)
    h.append(card("loss", "Moving magnifier", it, (vid(mp4(R.loupe_frames(im, it["gt"], 512 * 512), "n_loupe.mp4"), "magnifier moves to the target"), "The magnifier glides to the target and shows it inside the lens."), (vid(mp4(R.render(im, R.zoom_script(it["gt"]), 512 * 512, max_frames=16), "n_loupe_zoom.mp4"), "zoom video"), "The zoom video of the same target."),
                  [A("Photo + magnifier video", E.lp[("gt", "img+loupe")], q), A("Photo + zoom video", E.lp[("gt", "img+vid")], q)], "The lens covers only a small part of each frame, so the object gets few visual tokens.", "V*, annotated boxes, 191 questions: against the zoom video it fixes %d and breaks %d." % rev(E.lp[("gt", "img+loupe")], E.lp[("gt", "img+vid")])))
    # patch video
    for k, q, note in (("win", "138", "Right, but so is the version with the locations removed, so the location may not be the reason."), ("loss", "82", "Only the version that opens in place gets the colour wrong here.")):
        it = E.IT["vstar"][q]
        im = opn(it)
        W, H = im.size
        wb, hb = max(4, round(W * (1048576 / (W * H)) ** .5 / 56) * 2), max(4, round(H * (1048576 / (W * H)) ** .5 / 56) * 2)
        ph, rw, rh = im.resize((wb * 28, hb * 28), Image.LANCZOS), wb // 2, max(2, round(hb / 4) * 2)
        cams = [R.to_cam(b, W, H, rw / rh, 1.6, rw * 28 / 2.0) for b in it["gt"][:2]]
        vw = max(c[2] for c in cams)
        cams = [R.clamp((c[0], c[1], vw, vw * rh / rw), W, H) for c in cams]
        fr = [ph, ph]
        for c in cams:
            f_ = ph.copy()
            x, y = min(max(round(c[0] / W * 2 * wb) - rw, 0), 2 * wb - 2 * rw) * 14, min(max(round(c[1] / H * 2 * hb) - rh, 0), 2 * hb - 2 * rh) * 14
            f_.paste(R.cam_crop(im, c, (rw * 28, rh * 28)), (x, y))
            ImageDraw.Draw(f_).rectangle([x, y, x + rw * 28 - 1, y + rh * 28 - 1], outline=YEL, width=4)
            fr += [f_, f_]
        O = E.ov
        h.append(card(k, "Patch video for a real video encoder", it, (img(jpg(boxed(im, it["gt"]), f"n_patch{q}.jpg"), "photo with the annotated targets"), "Photo with the annotated target(s)."), (vid(mp4(fr, f"n_patch{q}.mp4"), "close-ups open in place"), "Illustration: after the photo, only the patches inside the yellow frame are sent (the frame itself is not)."),
                      [A("Photo + plain crops", O[("gt", "sepimg")], q), A("Patch video, opens in place", O[("gt", "loupe")], q), A("Patch video, locations removed", O[("gt", "reset")], q), A("Photo + zoom tour", O[("gt", "tour")], q)], note, f"LLaVA-OneVision-2, V*: against plain crops it fixes {N('patch_win')} and breaks {N('patch_loss')}."))
    return "".join(h)


if __name__ == "__main__":
    os.makedirs(f"{OUT}/media", exist_ok=True)
    x = build()
    print(len(x), x.count('class="ex"'), "cards")
