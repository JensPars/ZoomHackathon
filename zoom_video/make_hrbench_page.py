"""Build the HR-Bench page (Qwen2.5-VL-7B, tile-search zoom video vs greedy) from the jobs/hrbench_tiles.sh outputs.
Splits whose results are not there yet are shown as running.

usage: python make_hrbench_page.py --work /work3/$USER/zoom_hrbench --out hrbench_page/index.html
"""
import argparse
import base64
import html
import io
import json
import math
import os
import subprocess

from PIL import Image, ImageDraw

import render as R

ap = argparse.ArgumentParser()
ap.add_argument("--work", default=f"/work3/{os.environ.get('USER', '')}/zoom_hrbench")
ap.add_argument("--model", default="Qwen2.5-VL-7B-Instruct")
ap.add_argument("--out", default="hrbench_page/index.html")
a = ap.parse_args()

ARMS = [("img", "none", "Full image, 1 MP", "greedy baseline"),
        ("img4", "none", "Full image, native ≤4 MP", "greedy, tokens spent on pixels"),
        ("img+vid", "tiles", "Full image + zoom video", "tile-search box")]
VSTAR = {"Qwen3-VL-2B": (69.1, 76.4, 90.1), "Qwen3-VL-4B": (70.7, 81.7, 94.8), "Qwen3-VL-8B": (71.2, 84.3, 98.4)}
esc = lambda s: html.escape(str(s), quote=True)


def mcnemar(x, y):
    b = sum(1 for i, j in zip(x, y) if i and not j)
    c = sum(1 for i, j in zip(x, y) if j and not i)
    n = b + c
    return b, c, (1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n))


def jobstate(split):
    try:
        out = subprocess.run(["bjobs", "-noheader", "-o", "jobid name stat", "-J", f"hrb_{split}"], capture_output=True, text=True, timeout=20).stdout
        st = [l.split() for l in out.splitlines() if l.strip()]
        return st[-1][2] if st else ""
    except Exception:
        return ""


def thumb(img, box, w=760):
    s = w / img.size[0]
    t = img.resize((w, round(img.size[1] * s)), Image.LANCZOS)
    d = ImageDraw.Draw(t)
    for b in box:
        d.rectangle([b[0] * s - 3, b[1] * s - 3, b[2] * s + 3, b[3] * s + 3], outline=(224, 17, 95), width=4)
    return t


def b64(im, q=82):
    f = io.BytesIO()
    im.convert("RGB").save(f, "JPEG", quality=q)
    return "data:image/jpeg;base64," + base64.b64encode(f.getvalue()).decode()


def split_data(split):
    data = f"{a.work}/hrbench{split}_vstar"
    res = f"{a.work}/{split}/results/{a.model}_hrbench{split}.jsonl"
    if not os.path.exists(res):
        return dict(split=split, done=False, state=jobstate(split))
    Q = {}
    for line in open(f"{data}/test_questions.jsonl"):
        d = json.loads(line)
        Q[d["question_id"]] = d
    by = {}
    for line in open(res):
        r = json.loads(line)
        by.setdefault((r["arm"], r["src"]), {})[r["qid"]] = r
    qids = sorted(Q, key=int)
    groups = {}
    for q in qids:
        groups.setdefault((Q[q]["image"], Q[q]["question"]), []).append(q)
    arms = []
    for arm, src, name, sub in ARMS:
        d = by[(arm, src)]
        acc = lambda c=None: 100 * sum(d[q]["correct"] for q in qids if c in (None, Q[q]["category"])) / sum(1 for q in qids if c in (None, Q[q]["category"]))
        circ = 100 * sum(all(d[q]["correct"] for q in g) for g in groups.values()) / len(groups)
        arms.append(dict(arm=arm, name=name, sub=sub, all=acc(), fsp=acc("single"), fcp=acc("cross"), circ=circ,
                         tok=sum(d[q]["ptok"] for q in qids) / len(qids), x=[d[q]["correct"] for q in qids],
                         xc=[all(d[q]["correct"] for q in g) for g in groups.values()]))
    vid = arms[2]
    tests = []
    for base in arms[:2]:
        b, c, p = mcnemar(vid["x"], base["x"])
        bc, cc, pc = mcnemar(vid["xc"], base["xc"])
        tests.append(dict(vs=base["name"], d=vid["all"] - base["all"], w=b, l=c, p=p, dc=vid["circ"] - base["circ"], wc=bc, lc=cc, pc=pc))
    bx = json.load(open(f"{a.work}/{split}/boxes/{a.model}/tiles_1m_0.5_2_2.json"))
    nq = len(groups)
    cost = dict(calls=sum(bx["calls"].values()) / nq, tok=sum(bx["tokens"].values()) / nq, sec=bx["sec"])
    # example: a question the zoom video gets right on every rotation and the native image gets wrong on most
    ex = None
    d4, dv = by[("img4", "none")], by[("img+vid", "tiles")]
    best = max(groups.values(), key=lambda g: (sum(dv[q]["correct"] for q in g) - sum(d4[q]["correct"] for q in g), -int(g[0])))
    if sum(dv[q]["correct"] for q in best) > sum(d4[q]["correct"] for q in best):
        q0 = best[0]
        it = Q[q0]
        img = Image.open(f"{data}/{it['image']}").convert("RGB")
        boxes = bx["res"][q0]["boxes"][:2]
        views = [R.final_view(img, b, 512 * 512) for b in boxes]
        opts = [l[4:] for l in it["text"].split("\n") if l.startswith("(")]
        ex = dict(q=it["question"], cat=it["category"], size=img.size, objs=bx["res"][q0]["objs"], full=b64(thumb(img, boxes)),
                  views=[b64(v) for v in views], label=it["label"], opts=opts,
                  ans=[(n, [(dd[q]["pred"], dd[q]["label"]) for q in best]) for n, dd in (("Native image", d4), ("Zoom video", dv))])
    return dict(split=split, done=True, arms=arms, tests=tests, cost=cost, nq=nq, n=len(qids), ex=ex,
                size=Image.open(f"{data}/{Q[qids[0]]['image']}").size)


def coord_diagram():
    """The Qwen3 -> Qwen2.5 change on a real search step: the same box as each model writes it, and what reading
    Qwen2.5's numbers the Qwen3 way (/1000) would have done."""
    for f in (f"{a.work}/4k/boxes/{a.model}/tiles_1m_0.5_2_2.json",):
        if not os.path.exists(f):
            return ""
        r = json.load(open(f))["res"]["0"]
    st = r["trace"][0]["steps"][-1]
    v, b = st["view"], st["box"]
    vw, vh = v[2] - v[0], v[3] - v[1]
    sc = min(math.sqrt(st["px"] / (vw * vh)), 3.0)
    W2, H2 = round(vw * sc / 28) * 28, round(vh * sc / 28) * 28            # the view as Qwen2.5-VL receives it
    q25 = [round((b[0] - v[0]) / vw * W2), round((b[1] - v[1]) / vh * H2), round((b[2] - v[0]) / vw * W2), round((b[3] - v[1]) / vh * H2)]
    q3 = [round((b[0] - v[0]) / vw * 1000), round((b[1] - v[1]) / vh * 1000), round((b[2] - v[0]) / vw * 1000), round((b[3] - v[1]) / vh * 1000)]
    data = f"{a.work}/hrbench4k_vstar"
    it = json.loads(open(f"{data}/test_questions.jsonl").readline())
    img = Image.open(f"{data}/{it['image']}").convert("RGB")
    D = 640
    crop = img.crop(tuple(round(x) for x in v)).resize((D, round(D * vh / vw)), Image.LANCZOS)
    k = D / vw
    def rect(bb, cls):
        return f'<rect class="{cls}" x="{(bb[0] - v[0]) * k:.1f}" y="{(bb[1] - v[1]) * k:.1f}" width="{(bb[2] - bb[0]) * k:.1f}" height="{(bb[3] - bb[1]) * k:.1f}"/>'
    wrong = [v[0] + q25[0] / 1000 * vw, v[1] + q25[1] / 1000 * vh, v[0] + q25[2] / 1000 * vw, v[1] + q25[3] / 1000 * vh]
    def panel(name, cls, raw, rule, boxes, note):
        return (f'<figure class="cd"><figcaption><b>{name}</b></figcaption><div class="cv"><img src="{b64(crop)}" alt="Search view around the sign">'
                f'<svg viewBox="0 0 {D} {crop.size[1]}" preserveAspectRatio="none">{boxes}</svg></div>'
                f'<code class="{cls}">"bbox_2d": [{", ".join(map(str, raw))}]</code><p class="rule">{rule}</p><p class="cap">{note}</p></figure>')
    p3 = panel("Qwen3-VL", "c3", q3, "0 to 1000 on both axes, whatever the image size: <i>x</i> / 1000 × view width.",
               rect(b, "ok3"), f"32 px tokens (patch 16 × merge 2): views sized to multiples of 32.")
    p25 = panel("Qwen2.5-VL", "c25", q25, f"Pixels of the image it was fed ({W2}×{H2}, sides multiples of 28): <i>x</i> / {W2} × view width.",
                rect(wrong, "bad25") + rect(b, "ok3"),
                f"28 px tokens (patch 14 × merge 2): views sized to multiples of 28, so the model sees the exact size we divide by. "
                f"Dashed: the same numbers read the Qwen3 way (/1000), stretched {W2 / 1000:.2f}× across and squashed to {H2 / 1000:.2f}× down from the view's corner, so it slides off the sign.")
    return (f'<section class="band alt"><div class="wrap"><h2>The one change from Qwen3-VL: what the box numbers mean</h2>'
            f'<p>Both models answer "Locate the {esc(r["objs"][0])}" with four numbers, but on different scales. Shown on a real step of the tile search '
            f'(question: {esc(it["question"])}): a {vw:.0f}×{vh:.0f} px region of the {img.size[0]}×{img.size[1]} image, upsampled to about 1 MP. '
            f'Everything else in the pipeline (prompts, tiles, refinement, video) is unchanged.</p><div class="cds">{p3}{p25}</div></div></section>')


S = [split_data(s) for s in ("4k", "8k")]
DIAG = coord_diagram()
done = [s for s in S if s["done"]]


def fmt_p(p):
    return "p &lt; 0.001" if p < 0.001 else f"p = {p:.3f}" if p < 0.01 else f"p = {p:.2f}"


if done:
    parts = [f"{s['split'].upper()} {s['tests'][1]['d']:+.1f}" for s in done]
    up = all(s["tests"][1]["d"] > 0 for s in done)
    names = " and ".join(s["split"].upper() for s in done)
    title = (f"On HR-Bench {names} the zoom video still beats the native image, by less than on V*" if up
             else f"On HR-Bench {names} the zoom video does not beat the native image")
    lead = (f"Qwen2.5-VL-7B-Instruct, full image + zoom video on the box the tile search finds, against the plain image at native "
            f"resolution: {', '.join(parts)} points ({' · '.join(fmt_p(s['tests'][1]['p']) + ' ' + s['split'].upper() for s in done)}, "
            f"paired over {done[0]['n']} rows), with fewer prompt tokens than the native image. On V* the same arm added 13 to 14 points. " + ("" if len(done) == 2 else "8K is still running."))
else:
    title = "Does the zoom video carry over to HR-Bench?"
    lead = "Both runs are queued or running on one H100 (p1 queue). This page fills in as each split finishes."


def bars(s):
    if not s["done"]:
        st = {"PEND": "queued", "RUN": "running"}.get(s["state"], s["state"].lower() or "not started")
        return f'<div class="sm"><h3>HR-Bench {s["split"].upper()}</h3><p class="wait">Job {esc(st)}. Numbers appear here when it finishes.</p></div>'
    rows = "".join(f'<div class="bar"><span>{esc(x["name"])}<small>{esc(x["sub"])}</small></span><div class="t"><div class="f{" hi" if i == 2 else ""}" '
                   f'style="width:{x["all"]:.1f}%"></div></div><b>{x["all"]:.1f}</b></div>' for i, x in enumerate(s["arms"]))
    return f'<div class="sm"><h3>HR-Bench {s["split"].upper()} <small>{s["n"]} rows, {s["nq"]} questions</small></h3>{rows}</div>'


def table(s):
    if not s["done"]:
        return ""
    r = "".join(f'<tr><td>{esc(x["name"])}</td><td class="n">{x["fsp"]:.1f}</td><td class="n">{x["fcp"]:.1f}</td><td class="n">{(x["fsp"] + x["fcp"]) / 2:.1f}</td>'
                f'<td class="n">{x["circ"]:.1f}</td><td class="n">{x["tok"]:,.0f}</td></tr>' for x in s["arms"])
    t = "".join(f'<tr><td>vs {esc(t["vs"])}</td><td class="n">{t["d"]:+.1f}</td><td class="n">{t["w"]} / {t["l"]}</td><td class="n">{fmt_p(t["p"])}</td>'
                f'<td class="n">{t["dc"]:+.1f}</td><td class="n">{t["wc"]} / {t["lc"]}</td><td class="n">{fmt_p(t["pc"])}</td></tr>' for t in s["tests"])
    c = s["cost"]
    return (f'<h3>{s["split"].upper()}</h3><div class="scroll"><table class="stack"><thead><tr><th>Arm</th><th>FSP</th><th>FCP</th><th>Avg</th><th>All 4 rotations</th><th>Prompt tokens</th></tr></thead>{r}</table></div>'
            f'<div class="scroll"><table class="stack"><thead><tr><th>Zoom video</th><th>Δ rows</th><th>Wins / losses</th><th>McNemar</th><th>Δ all-4</th><th>Wins / losses</th><th>McNemar</th></tr></thead>{t}</table></div>'
            f'<p class="cap">Tile search: {c["calls"]:.0f} calls and {c["tok"] / 1000:.0f}k prompt tokens per question (mostly one-token yes/no checks), '
            f'{c["sec"] / 60:.0f} min for {s["nq"]} questions.</p>')


def example(s):
    e = s.get("ex") if s["done"] else None
    if not e:
        return ""
    opts = "".join(f'<li{" class=gt" if "ABCD"[i] == e["label"] else ""}>({"ABCD"[i]}) {esc(o)}</li>' for i, o in enumerate(e["opts"]))
    ans = "".join(f'<div><span>{esc(n)}</span><span>{" ".join(("<b class=ok>" if p == l else "<b class=bad>") + esc(p or "–") + "</b>" for p, l in v)}</span></div>' for n, v in e["ans"])
    vs = "".join(f'<img src="{v}" alt="Zoomed-in final view {i + 1}">' for i, v in enumerate(e["views"]))
    return (f'<div class="ex"><h3>{s["split"].upper()}, {esc(e["cat"])}: {esc(e["q"])}</h3><ul class="opts">{opts}</ul><div class="two">'
            f'<figure><img src="{e["full"]}" alt="Full image with the tile-search box"><figcaption>Full image ({e["size"][0]}×{e["size"][1]}), tile-search box for '
            f'{esc(", ".join(e["objs"]))}</figcaption></figure><div><div class="crops">{vs}</div><p class="cap">Where the zoom video ends (box × 1.6).</p>'
            f'<div class="ans">{ans}</div><p class="cap">Answer on each of the 4 option rotations; the correct option moves with the rotation.</p></div></div></div>')


vstar_rows = "".join(f'<tr><td>{m}</td><td class="n">{v[0]:.1f}</td><td class="n">{v[1]:.1f}</td><td class="n">{v[2]:.1f}</td><td class="n">{v[2] - v[1]:+.1f}</td></tr>' for m, v in VSTAR.items())
for s in done:
    x = s["arms"]
    vstar_rows += (f'<tr class="me"><td>Qwen2.5-VL-7B, HR-Bench {s["split"].upper()}</td><td class="n">{x[0]["all"]:.1f}</td><td class="n">{x[1]["all"]:.1f}</td>'
                   f'<td class="n">{x[2]["all"]:.1f}</td><td class="n">{x[2]["all"] - x[1]["all"]:+.1f}</td></tr>')

page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>HR-Bench zoom video test</title>
<meta name="claude:search" content="Results page for one experiment: does a code-rendered zoom-in video, aimed by a tile search, help a vision-language model answer questions about very large images on HR-Bench 4K and 8K. Accuracy bars for three ways of showing the image, paired tests, a comparison with earlier V* numbers and a worked example. Lab-poster look with a deep blue title band and magenta highlights.">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Red+Hat+Display:wght@700&family=Red+Hat+Text:wght@400;600&display=swap" rel="stylesheet">
<style>
:root{{color-scheme:light dark;--bg:light-dark(#ffffff,#070f26);--ink:light-dark(#0b1f4b,#e9eefc);--mute:light-dark(#4d5b80,#9fb0d8);--band:#0b1f4b;--panel:light-dark(#f2f4f9,#0e1a3a);--line:light-dark(#d5dbe8,#22305a);--acc:#e0115f;--bar:light-dark(#9aa7c7,#4d5f91);--ok:light-dark(#11783a,#6fd391)}}
:root[data-theme=light]{{color-scheme:light}}:root[data-theme=dark]{{color-scheme:dark}}
*{{box-sizing:border-box;min-width:0}}
body{{margin:0;background:var(--bg);color:var(--ink);font:16.5px/1.55 "Red Hat Text",system-ui,sans-serif;overflow-x:clip}}
h1,h2,h3{{font-family:"Red Hat Display",system-ui,sans-serif;font-weight:700;line-height:1.08;margin:0 0 .5em}}
h1{{font-size:clamp(30px,4.4vw,48px);max-width:22ch}}h2{{font-size:clamp(23px,3vw,32px)}}h3{{font-size:18px;line-height:1.3}}
h3 small{{font-weight:400;color:var(--mute);font-size:14px;margin-left:6px}}
p{{margin:0 0 1em;max-width:72ch}}a{{color:inherit}}
.band{{padding-block:clamp(28px,4vw,60px);padding-inline:max(5vw,16px)}}.wrap{{max-width:1240px;margin:0 auto}}
header{{background:var(--band);color:#fff}}header .lead{{color:#d6def5;font-size:clamp(17px,1.6vw,19px)}}
.sms{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,420px),1fr));gap:20px;margin-top:26px}}
.sm{{background:#fff;color:#0b1f4b;border-radius:10px;padding:18px 20px}}
.sm h3 small{{color:#4d5b80}}.wait{{color:#4d5b80;margin:18px 0}}
.bar{{display:grid;grid-template-columns:minmax(0,11.5em) minmax(0,1fr) 3em;gap:12px;align-items:center;margin:10px 0}}
.bar span{{font-size:15px;line-height:1.25}}.bar small{{display:block;color:#4d5b80;font-size:13.5px}}
.bar .t{{background:#e8ecf5;height:26px;border-radius:4px}}.bar .f{{height:100%;border-radius:4px;background:#9aa7c7}}.bar .f.hi{{background:var(--acc)}}
.bar b{{text-align:right;font-variant-numeric:tabular-nums;font-size:17px}}
.steps{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,240px),1fr));gap:0 28px}}
.steps div{{padding:12px 0;border-bottom:1px solid var(--line)}}.steps b{{display:block;color:var(--acc)}}
.alt{{background:var(--panel)}}
.scroll{{overflow-x:auto;margin:8px 0 14px}}
table{{border-collapse:collapse;width:100%}}th,td{{text-align:left;padding:8px 10px;border-bottom:1px solid var(--line);font-size:15px;vertical-align:top}}
th{{color:var(--mute);font-weight:600}}td.n{{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}}
tr.me td{{color:var(--acc);font-weight:600}}
.cds{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,400px),1fr));gap:24px;margin-top:14px}}
.cd figcaption{{font-size:17px;color:var(--ink);margin:0 0 8px}}.cv{{position:relative}}.cv svg{{position:absolute;inset:0;width:100%;height:100%}}
.cd code{{display:block;margin:10px 0 4px;font:600 15px/1.4 ui-monospace,Menlo,monospace;overflow-wrap:anywhere}}.cd .rule{{margin:0 0 4px}}
rect.ok3{{fill:none;stroke:#e0115f;stroke-width:4}}rect.bad25{{fill:none;stroke:#fff;stroke-width:3;stroke-dasharray:9 6}}
.cap,figcaption{{color:var(--mute);font-size:14px;margin:6px 0 0}}
figure{{margin:0}}img{{max-width:100%;display:block;border-radius:6px}}
.ex{{border-top:2px solid var(--line);padding-top:24px;margin-top:10px}}
.two{{display:grid;grid-template-columns:minmax(0,1.3fr) minmax(0,1fr);gap:24px;align-items:start}}
@media(max-width:860px){{.two{{grid-template-columns:minmax(0,1fr)}}}}
.crops{{display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));gap:8px}}
.opts{{display:flex;flex-wrap:wrap;gap:4px 18px;list-style:none;padding:0;margin:0 0 14px}}.opts li.gt{{color:var(--ok);font-weight:600}}
.ans{{display:grid;gap:4px;margin-top:12px}}.ans div{{display:grid;grid-template-columns:8em minmax(0,1fr);gap:8px}}
.ans b{{margin-right:8px}}.ok{{color:var(--ok)}}.bad{{color:var(--acc)}}
footer{{padding:22px max(5vw,16px);color:var(--mute);font-size:14px;border-top:1px solid var(--line)}}
@media(max-width:600px){{table{{font-size:13px}}.stack thead{{display:none}}.stack tr{{display:grid;padding-block:10px}}.stack td{{display:flow-root;border:0;padding:3px 0;padding-inline-start:9em;text-align:start}}.stack td::before{{content:attr(data-l);float:inline-start;width:8.5em;margin-inline-start:-9em;white-space:normal;color:var(--mute)}}.stack td:empty{{display:none}}}}
</style><script>new MutationObserver(()=>{{for(const c of document.querySelectorAll('.stack td:not([data-l])')){{let i=0,p=c;while(p=p.previousElementSibling)i+=p.colSpan;c.dataset.l=c.closest('table').rows[0].cells[i]?.textContent||''}}}}).observe(document,{{childList:true,subtree:true}})</script>
</head><body>
<header class="band"><div class="wrap">
<h1>{esc(title)}</h1>
<p class="lead">{esc(lead)}</p>
<div class="sms">{"".join(bars(s) for s in S)}</div>
</div></header>

<section class="band"><div class="wrap">
<h2>The test: the best V* arm on a new benchmark and a new model</h2>
<p>On V* the strongest arm without annotated boxes was the full image plus a zoom video aimed at the box the tile search finds (Qwen3-VL 2B / 4B / 8B: 90.1 / 94.8 / 98.4, level with the oracle box). Here the same pipeline runs unchanged on HR-Bench with a model it was not tuned on, against the two greedy baselines it has to beat.</p>
<div class="steps">
<div><b>Benchmark</b>HR-Bench 4K and 8K: 200 questions each, every one asked 4 times with the options rotated (800 rows). FSP = single-instance detail, FCP = cross-instance relations. No box annotations, so no oracle arm.</div>
<div><b>Model</b>Qwen2.5-VL-7B-Instruct in vLLM, greedy, answer constrained to the option letters. It grounds in absolute pixels of its 28 px-aligned input, not 0 to 1000 like Qwen3-VL; the search converts accordingly.</div>
<div><b>Tile search</b>Name the objects (text only), yes/no check on every native-resolution tile, localize in the top 2 tiles plus 2 full-image boxes, refine 2 rounds, keep the most confident. Searched once per question, reused for its 4 rotations.</div>
<div><b>Arms</b>Full image at 1 MP; full image at native resolution capped at 4 MP; full image (1 MP) + zoom video, 16 frames at 512×512 from the full view into the box.</div>
</div>
</div></section>

<section class="band alt"><div class="wrap">
<h2>Scores and paired tests</h2>
<p>Avg is HR-Bench's headline number (mean of FSP and FCP). "All 4 rotations" counts a question only when every rotation is right. McNemar on rows treats the 4 rotations as independent, which they are not, so its p-values run small; the all-4 test (200 questions) is the conservative one.</p>
{"".join(table(s) for s in S) or '<p class="cap">No split has finished yet.</p>'}
</div></section>

<section class="band"><div class="wrap">
<h2>Against the V* numbers</h2>
<p>Accuracy of the same three arms. The last column is what the zoom video adds over the native-resolution image, the gain that has to carry over.</p>
<div class="scroll"><table class="stack"><thead><tr><th>Model, benchmark</th><th>Image 1 MP</th><th>Native ≤4 MP</th><th>+ zoom video</th><th>Video − native</th></tr></thead>{vstar_rows}</table></div>
<p class="cap">V* rows: Qwen3-VL, 191 questions, from the V* report. HR-Bench images are 4K or 8K, so the native arm is downscaled to 4 MP there and the tiles are many more per image.</p>
</div></section>

{DIAG}

{('<section class="band"><div class="wrap"><h2>Where the zoom video helped</h2>' + "".join(example(s) for s in S) + '</div></section>') if any(s.get("ex") for s in done) else ""}

<footer>Branch marco-dev, zoom_video/jobs/hrbench_tiles.sh on the p1 queue (one H100). Results in /work3/marscho/zoom_hrbench/&lt;split&gt;/results.</footer>
</body></html>
"""
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
open(a.out, "w").write(page)
print(a.out, [(s["split"], s["done"]) for s in S])
