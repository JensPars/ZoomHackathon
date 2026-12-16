"""Build report/: index.html + media (inputs with boxes, zoom crops, zoom videos as mp4) from results/*.jsonl.
usage: python make_report.py [--main Qwen3-VL-4B-Instruct] [--k 12]"""
import argparse
import json
import math
import os
import shutil
import subprocess
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import render as R

RAW = "/work3/monka/TTAugV2/data/vstar_raw"
HERE = "/work3/monka/Hackt"
ap = argparse.ArgumentParser()
ap.add_argument("--main", default="Qwen3-VL-4B-Instruct")
ap.add_argument("--models", default="Qwen3-VL-2B-Instruct,Qwen3-VL-4B-Instruct,Qwen3-VL-8B-Instruct")
ap.add_argument("--k", type=int, default=12)
ap.add_argument("--frame_px", type=int, default=512 * 512)
ap.add_argument("--max_frames", type=int, default=16)
a = ap.parse_args()
OUT = f"{HERE}/report"
shutil.rmtree(OUT, ignore_errors=True)
os.makedirs(f"{OUT}/media", exist_ok=True)
ARMS = ["img", "img4", "crop", "img+crop", "vid", "img+vid", "img+keys"]
NAMES = {"img": "Greedy, full image 1 MP", "img4": "Greedy, full image native (≤4 MP)", "crop": "Zoomed-in image only",
         "img+crop": "Full image + zoomed-in image", "vid": "Zoom video only", "img+vid": "Full image + zoom video",
         "img+keys": "Full image + video frames as images"}

# ---------------- results ----------------
def load(srcs):
    out = {}
    for m in a.models.split(","):
        if os.path.exists(f"{HERE}/results/{m}.jsonl"):
            for line in open(f"{HERE}/results/{m}.jsonl"):
                r = json.loads(line)
                if r["src"] in srcs:
                    out.setdefault(m, {}).setdefault(r["arm"], {})[r["qid"]] = r
    return out


res, resp = load(("none", "gt")), load(("none", "pred"))
models = list(res)
items = [json.loads(l) for l in open(f"{RAW}/test_questions.jsonl")]
qids = [d["question_id"] for d in items]


def mcnemar(x, y):
    b = sum(1 for i, j in zip(x, y) if i and not j)
    c = sum(1 for i, j in zip(x, y) if j and not i)
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n), b, c


def stats(res):
    acc, tests, boxq = {}, {}, {}
    for m, R_ in res.items():
        acc[m] = {}
        for arm in ARMS:
            d = R_.get(arm)
            if not d or len(d) < len(qids):
                continue
            acc[m][arm] = dict(all=100 * np.mean([d[q]["correct"] for q in qids]),
                               attr=100 * np.mean([d[q]["correct"] for q in qids if d[q]["cat"] == "direct_attributes"]),
                               pos=100 * np.mean([d[q]["correct"] for q in qids if d[q]["cat"] == "relative_position"]),
                               tok=float(np.mean([d[q]["ptok"] for q in qids])))
        for k, (u, v) in {"img+crop vs img": ("img+crop", "img"), "img+vid vs img": ("img+vid", "img"),
                          "img+vid vs img+crop": ("img+vid", "img+crop"), "vid vs crop": ("vid", "crop"),
                          "img+vid vs img+keys": ("img+vid", "img+keys"), "img+vid vs img4": ("img+vid", "img4")}.items():
            if u in acc[m] and v in acc[m]:
                p, b, c = mcnemar([R_[u][q]["correct"] for q in qids], [R_[v][q]["correct"] for q in qids])
                tests.setdefault(m, {})[k] = dict(p=p, win=b, loss=c, d=acc[m][u]["all"] - acc[m][v]["all"])
        d = R_.get("img+crop")
        if d and len(d) == len(qids) and d[qids[0]].get("hit") is not None:
            boxq[m] = 100 * np.mean([v for q in qids for v in d[q]["hit"]])
    return acc, tests, boxq


acc, tests, _ = stats(res)
accp, testsp, boxq = stats(resp)

# ---------------- box-free snake scan (results/<model>_snake.jsonl), compared with the no-oracle arms ----------------
ress1, ress2 = {}, {}   # snake1 = one frame per view, snake2 = every view held for a frame pair
for m in models:
    f = f"{HERE}/results/{m}_snake.jsonl"
    if os.path.exists(f):
        for line in open(f):
            r = json.loads(line)
            if r["src"] in ("snake1", "snake2"):
                (ress1 if r["src"] == "snake1" else ress2).setdefault(m, {}).setdefault(r["arm"], {})[r["qid"]] = r
SROWS = [("Greedy, full image 1 MP", res, "img"), ("Greedy, full image native (≤4 MP)", res, "img4"),
         ("Own box: full image + zoomed-in image", resp, "img+crop"), ("Own box: full image + zoom video", resp, "img+vid"),
         ("Snake: full image + all scan views as images (tiling)", ress1, "img+crop"),
         ("Snake, continuous: full image + video", ress1, "img+vid"),
         ("Snake, continuous: full image + its frames as images (same tokens)", ress1, "img+keys"),
         ("Snake, continuous: video only", ress1, "vid"),
         ("Snake, paired: full image + video", ress2, "img+vid"),
         ("Snake, paired: full image + its frames as images (same tokens)", ress2, "img+keys"),
         ("Snake, paired: video only", ress2, "vid")]
STESTS = [("continuous video vs its frames as images", 5, 6), ("paired video vs its frames as images", 8, 9),
          ("continuous video vs tiling", 5, 4), ("paired video vs tiling", 8, 4), ("paired vs continuous video", 8, 5),
          ("continuous video vs greedy native", 5, 1), ("paired video vs greedy native", 8, 1),
          ("paired video vs own-box zoomed-in image", 8, 2)]
scan = dict(rows=[], tests=[])
for label, R_, arm in SROWS:
    row = dict(label=label, acc={})
    for m in models:
        d = R_.get(m, {}).get(arm)
        if d and len(d) == len(qids):
            row["acc"][m] = dict(all=100 * np.mean([d[q]["correct"] for q in qids]),
                                 attr=100 * np.mean([d[q]["correct"] for q in qids if d[q]["cat"] == "direct_attributes"]),
                                 pos=100 * np.mean([d[q]["correct"] for q in qids if d[q]["cat"] == "relative_position"]),
                                 tok=float(np.mean([d[q]["ptok"] for q in qids])))
    scan["rows"].append(row)
for label, i, j in STESTS:
    t = dict(label=label, m={})
    for m in models:
        u, v = SROWS[i][1].get(m, {}).get(SROWS[i][2]), SROWS[j][1].get(m, {}).get(SROWS[j][2])
        if u and v and len(u) == len(v) == len(qids):
            p, b, c = mcnemar([u[q]["correct"] for q in qids], [v[q]["correct"] for q in qids])
            t["m"][m] = dict(p=p, win=b, loss=c, d=100 * (np.mean([u[q]["correct"] for q in qids]) - np.mean([v[q]["correct"] for q in qids])))
    scan["tests"].append(t)

# ---------------- closing the gap: box search (boxes/<model>/*.json, results/<model>_loc.jsonl, _traj.jsonl) ----------------
def slabel(spec, tag=""):
    kind, rest = spec.split("@")
    p = rest.split(":")
    if kind == "attn":
        return (f"Attention peaks (top {p[0]})" + (f" + {p[1]} full-image candidates" if p[1] != "0" else "") +
                f", {p[2]} round{'s' if p[2] != '1' else ''}, yes/no pick")
    res_ = {"512": "0.26 MP", "1m": "1 MP", "2m": "2 MP", "4m": "native ≤4 MP"}[p[0]]
    if kind == "bin":
        return f"Binary search, yes/no on each half at {res_}" + (f", beam {p[3]}" if len(p) > 3 and p[3] != "1" else "")
    if kind == "binvp":
        return f"Binary search with a drawn line (left/right?) at {res_}"
    if kind == "som":
        return f"Coloured-box grid (which colour?) at {res_}"
    if kind == "one":
        return f"One shot, {res_}"
    if kind == "ref":
        return f"Refine from {res_}, λ {p[1]}, {p[2]} rounds"
    if kind == "tree":
        return f"Stack of {p[3]} candidates from {res_}, λ {p[1]}, {p[2]} rounds, yes/no pick"
    return (f"Tile search{' (coarse tiles)' if tag else ''}: top {p[3]} tile{'s' if p[3] != '1' else ''} + 2 full-image candidates, "
            f"{p[2]} rounds, yes/no pick")


ORDER = ["one@1m", "one@4m", "bin@1m:0.25:1", "bin@2m:0.25:1", "bin@1m:0.25:1:2", "binvp@1m:0.25:1", "binvp@2m:0.25:1", "som@1m:0.15:1",
         "som@2m:0.15:1", "som@4m:0.15:1", "attn@1:0:1", "attn@3:0:1", "attn@3:2:1", "attn@3:2:2", "ref@1m:0.5:2", "ref@1m:0.5:4", "ref@1m:0.3:4", "ref@1m:0.7:2", "ref@4m:0.5:3", "tree@1m:0.5:3:3",
         "tree@4m:0.5:3:3", "tiles@1m:0.5:0:1", "tiles@1m:0.5:1:1", "tiles@1m:0.5:0:2", "tiles@1m:0.5:2:1", "tiles@1m:0.5:2:2"]
gap = dict(loc=[], acc=[], tests=[])
TOKRUN = {}   # *_tok.json: the same strategy rerun with token counting; its tokens fill the original row
for m in models:
    for f in sorted(os.listdir(f"{HERE}/boxes/{m}")) if os.path.isdir(f"{HERE}/boxes/{m}") else []:
        if f.endswith("_tok.json") and os.path.isfile(f"{HERE}/boxes/{m}/{f}"):
            d = json.load(open(f"{HERE}/boxes/{m}/{f}"))
            TOKRUN[(m, d["spec"])] = sum(d["tokens"].values()) / len(qids)
for m in models:
    for f in sorted(os.listdir(f"{HERE}/boxes/{m}")) if os.path.isdir(f"{HERE}/boxes/{m}") else []:
        if f.endswith("_tok.json"):
            continue
        if not f.endswith(".json") or os.path.isdir(f"{HERE}/boxes/{m}/{f}"):
            continue
        d = json.load(open(f"{HERE}/boxes/{m}/{f}"))
        tag = "_coarse" if f.endswith("_coarse.json") else ""
        if "metrics" not in d:                          # per-round boxes of the look-elsewhere test
            continue
        mt = d["metrics"]
        if d["spec"] not in ORDER or any(r["model"] == m and r["spec"] == d["spec"] + tag for r in gap["loc"]):
            continue                              # unknown spec, or a rerun of one already listed (first file wins)
        gap["loc"].append(dict(model=m, spec=d["spec"] + tag, label=slabel(d["spec"], tag), order=ORDER.index(d["spec"]) + (0.5 if tag else 0),
                               view=mt["all"]["view_hit"], dev=mt["dev"]["view_hit"], held=mt["held"]["view_hit"], box=mt["all"]["box_hit"],
                               iou=mt["all"]["iou"], calls=sum(d["calls"].values()) / len(qids),
                               tok=(sum(d["tokens"].values()) / len(qids)) if d.get("tokens") else TOKRUN.get((m, d["spec"]) if not tag else None)))
gap["loc"].sort(key=lambda r: (r["order"], models.index(r["model"])))


def loadsrc(f, src):
    out = {}
    if os.path.exists(f):
        for line in open(f):
            r = json.loads(line)
            if r["src"] == src:
                out.setdefault(r["arm"], {})[r["qid"]] = (r["correct"], r["pred"])
    return out


GROWS = [("Oracle box (V* annotation)", "", "gt"), ("One shot, 1 MP", "", "pred"), ("One shot, native ≤4 MP", "_loc", "one4m"),
         ("Refine from native, λ 0.5, 3 rounds", "_loc", "ref4m"), ("Stack of 3 from native, λ 0.5, 3 rounds, yes/no pick", "_loc", "tree4m"),
         ("Tile search, top 2 tiles, 2 rounds, yes/no pick", "_loc", "tiles")]
G = {}
for m in models:
    for label, suf, src in GROWS:
        d = loadsrc(f"{HERE}/results/{m}{suf}.jsonl", src)
        if src == "tiles":
            d.update(loadsrc(f"{HERE}/results/{m}_traj.jsonl", "tiles"))
        G[(m, src)] = d
for label, suf, src in GROWS:
    row = dict(label=label, acc={})
    for m in models:
        d = G[(m, src)]
        row["acc"][m] = {arm: dict(all=100 * np.mean([d[arm][q][0] for q in qids]), dev=100 * np.mean([d[arm][q][0] for q in qids if int(q) % 2 == 0]),
                                   held=100 * np.mean([d[arm][q][0] for q in qids if int(q) % 2 == 1]))
                         for arm in ("img+crop", "img+vid", "img+traj") if arm in d and len(d[arm]) == len(qids)}
    gap["acc"].append(row)
for arm in ("img+crop", "img+vid"):
    for src in ("one4m", "tiles"):
        t = dict(label=f"{'tile search' if src == 'tiles' else 'one shot, native'} vs oracle, {'crop' if arm == 'img+crop' else 'zoom video'}", m={})
        for m in models:
            u, v = G[(m, src)].get(arm), G[(m, "gt")].get(arm)
            if u and v and len(u) == len(v) == len(qids):
                p, b, c = mcnemar([u[q][0] for q in qids], [v[q][0] for q in qids])
                t["m"][m] = dict(p=p, win=b, loss=c, d=100 * (np.mean([u[q][0] for q in qids]) - np.mean([v[q][0] for q in qids])))
        gap["tests"].append(t)
TILES = {m: json.load(open(f"{HERE}/boxes/{m}/tiles_1m_0.5_2_2.json"))["res"] for m in models
         if os.path.exists(f"{HERE}/boxes/{m}/tiles_1m_0.5_2_2.json")}

# ---------------- smoothness: accuracy vs number of frames (results/<model>_frames.jsonl) ----------------
NS = [2, 4, 8, 16, 32, 48]
fdata = dict(ns=NS, models=[], series={}, refs={}, tests=[])
for m in models:
    f = f"{HERE}/results/{m}_frames.jsonl"
    if not os.path.exists(f):
        continue
    F = {}
    for line in open(f):
        r = json.loads(line)
        F.setdefault(r["arm"], {})[r["qid"]] = r
    if not all(len(F.get(f"{b}@{n}", {})) == len(qids) for b in ("img+vid", "vid") for n in NS):
        continue
    fdata["models"].append(m)
    for b in ("img+vid", "vid"):
        for o, suf in (("in order", ""), ("shuffled frames", "s"), ("shuffled pairs", "p")):
            pts = []
            for n in NS:
                d = F.get(f"{b}@{n}{suf}") if (n, suf) != (2, "p") else F.get(f"{b}@{n}")
                if d and len(d) == len(qids):
                    pts.append(dict(n=n, acc=100 * np.mean([d[q]["correct"] for q in qids]), tok=float(np.mean([d[q]["ptok"] for q in qids]))))
            fdata["series"].setdefault(m, {}).setdefault(b, {})[o] = pts
        for n in NS:
            u = F[f"{b}@{n}"]
            row = dict(model=m, base=b, n=n)
            for o, suf in (("s", "s"), ("p", "p")):
                v = F.get(f"{b}@{n}{suf}")
                if v and len(v) == len(qids) and (n, suf) != (2, "p"):
                    p_, w, l = mcnemar([u[q]["correct"] for q in qids], [v[q]["correct"] for q in qids])
                    row[o] = dict(p=p_, win=w, loss=l)
            fdata["tests"].append(row)
    fdata["refs"][m] = {"img+vid": acc[m]["img+crop"]["all"], "vid": acc[m]["crop"]["all"], "greedy": acc[m]["img"]["all"]}

# ---------------- example selection (main model) ----------------
M = res[a.main]
pat = {}
for d in items:
    q = d["question_id"]
    key = (M["img"][q]["correct"], M["img+crop"][q]["correct"], M["img+vid"][q]["correct"])
    pat.setdefault(key, []).append(d)
order = [((0, 1, 1), 3), ((0, 0, 1), 3), ((0, 1, 0), 3), ((1, 0, 0), 1), ((1, 1, 0), 1), ((1, 0, 1), 1), ((0, 0, 0), 2), ((1, 1, 1), 1)]
chosen = []
for key, k in order:
    pool = pat.get(key, [])
    pos = [d for d in pool if d["category"] == "relative_position"]
    att = [d for d in pool if d["category"] != "relative_position"]
    pick = (pos[:1] + att + pos[1:])[:k]       # at least one two-object (tour) case per pattern when there is one
    chosen += [(d, key) for d in pick]
chosen = chosen[:a.k]
LABEL = {(0, 1, 1): "both zooms fix greedy", (0, 0, 1): "only the video fixes greedy", (0, 1, 0): "only the image fixes greedy",
         (1, 0, 0): "both zooms break a correct greedy answer", (1, 1, 0): "the video breaks a correct answer",
         (1, 0, 1): "the image breaks a correct answer", (0, 0, 0): "all three wrong", (1, 1, 1): "all three right"}


DESC = {"img+crop": "The first image is the full photo. The next image(s) show enlarged views of the part(s) of the photo that "
                    "matter for the question.\n",
        "img+vid": "The image is the full photo. The video was made from the same photo: the camera starts on the whole photo and "
                   "zooms in on the part(s) that matter for the question.\n"}


def opts(text):
    out = {}
    for line in text.split("\n")[1:]:
        if line.startswith("(") and line[2] == ")":
            out[line[1]] = line[4:].strip()
    return out


def jpg(img, path, q=88):
    img.save(f"{OUT}/media/{path}", quality=q)
    return f"media/{path}"


def mp4(frames, path, rate="700k"):
    with tempfile.TemporaryDirectory() as t:
        for i, f in enumerate(frames):
            f.save(f"{t}/{i:02d}.png")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "2", "-i", f"{t}/%02d.png", "-c:v", "libopenh264",
                        "-pix_fmt", "yuv420p", "-b:v", rate, f"{OUT}/media/{path}"], check=True)
    return f"media/{path}"


ex = []
for d, key in chosen:
    q = d["question_id"]
    im = Image.open(f"{RAW}/{d['image']}").convert("RGB")
    W, H = im.size
    ann = json.load(open(f"{RAW}/{d['image'].replace('.jpg', '.json')}"))
    gt = [[x, y, x + w, y + h] for x, y, w, h in ann["bbox"]]
    script = R.zoom_script(gt)
    cams = R.cam_path(im, script, a.frame_px, max_frames=a.max_frames)
    frames = R.render(im, script, a.frame_px, max_frames=a.max_frames)
    views = [R.final_view(im, b, a.frame_px) for b in gt]
    s = 1100 / W
    vis = im.resize((1100, round(H * s)), Image.LANCZOS)
    dr = ImageDraw.Draw(vis)
    for cx, cy, w, h in cams[1:]:
        dr.rectangle([(cx - w / 2) * s, (cy - h / 2) * s, (cx + w / 2) * s, (cy + h / 2) * s], outline=(79, 193, 198), width=1)
    for b in gt:
        dr.rectangle([v * s for v in b], outline=(247, 228, 99), width=3)
    fw, fh = frames[0].size
    strip = Image.new("RGB", (len(frames) * (fw // 4 + 4), fh // 4), (11, 20, 51))
    for i, f in enumerate(frames):
        strip.paste(f.resize((fw // 4, fh // 4), Image.LANCZOS), (i * (fw // 4 + 4), 0))
    keys = frames[1::2]
    e = dict(qid=q, cat=d["category"], pattern=LABEL[key], question=d["text"].split("\n")[0], options=opts(d["text"]),
             label=d["label"], size=[W, H], targets=ann["target_object"], bbox_xywh=ann["bbox"],
             cams=[[round(v) for v in (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)] for cx, cy, w, h in cams],
             nframes=len(frames), frame=[fw, fh], nkeys=len(keys),
             input=jpg(vis, f"q{q}_input.jpg"), crops=[jpg(v, f"q{q}_crop{i}.jpg") for i, v in enumerate(views)],
             video=mp4(frames, f"q{q}_zoom.mp4"), strip=jpg(strip, f"q{q}_strip.jpg", 85),
             full_seen=list(R.frame_size(W, H, 1024 * 32 * 32)),
             prompts={"img": "<image: full photo>\n" + d["text"],
                      "img+crop": "<image: full photo>" + "".join(f"<image: zoomed view {i + 1}>" for i in range(len(views))) + "\n" + DESC["img+crop"] + d["text"],
                      "img+vid": f"<image: full photo><video: {len(frames)} frames>\n" + DESC["img+vid"] + d["text"]},
             ans={m: {arm: dict(p=res[m][arm][q]["pred"], out=res[m][arm][q]["out"], ok=res[m][arm][q]["correct"],
                                tok=res[m][arm][q]["ptok"]) for arm in ARMS if arm in res[m]} for m in models})
    P = resp.get(a.main, {})
    if "img+crop" in P and q in P["img+crop"]:
        r = P["img+crop"][q]
        pb = r["boxes"]
        pframes = R.render(im, R.zoom_script(pb), a.frame_px, max_frames=a.max_frames)
        e["pred"] = dict(loc=r.get("loc"), boxes=pb, hit=r["hit"], fallback=not r["box_ok"], nframes=len(pframes),
                         crops=[jpg(R.final_view(im, b, a.frame_px), f"q{q}_pcrop{i}.jpg") for i, b in enumerate(pb)],
                         video=mp4(pframes, f"q{q}_pzoom.mp4"),
                         ans={arm: dict(p=P[arm][q]["pred"], ok=P[arm][q]["correct"]) for arm in ARMS if arm in P and q in P[arm]})
        for b in r["boxes"]:
            dr.rectangle([v * s for v in b], outline=(232, 69, 44), width=3)
        e["input"] = jpg(vis, f"q{q}_input.jpg")
    if a.main in TILES and q in TILES[a.main]:
        T = TILES[a.main][q]
        tr = T["trace"][:2]
        tf = R.render(im, R.traj_script(tr, T["boxes"][:len(tr)], W, H), a.frame_px, max_frames=a.max_frames, margin=1.0) if tr else []
        GL = G.get((a.main, "tiles"), {})
        e["search"] = dict(objs=T["objs"], boxes=[[round(v) for v in b] for b in T["boxes"]],
                           steps=[dict(obj=t_["obj"], score=t_["score"], ncand=t_["ncand"],
                                       views=[dict(view=[round(v) for v in st["view"]], box=None if st["box"] is None else [round(v) for v in st["box"]],
                                                   found=st.get("found")) for st in t_["steps"]]) for t_ in tr],
                           crops=[jpg(R.final_view(im, b, a.frame_px), f"q{q}_scrop{i}.jpg") for i, b in enumerate(T["boxes"][:2])],
                           video=mp4(tf, f"q{q}_straj.mp4") if tf else None, nframes=len(tf),
                           ans={arm: dict(ok=GL[arm][q][0], p=GL[arm][q][1]) for arm in ("img+crop", "img+vid", "img+traj") if arm in GL and q in GL[arm]})
    if any(q in ress1.get(m, {}).get("img+vid", {}) for m in models):
        sf, sviews, smag = R.snake(im, a.frame_px, 1.0, 0.2, 30, hold=1)
        sstrip = Image.new("RGB", (len(sf) * (fw // 5 + 3), fh // 5), (11, 20, 51))
        for i, f in enumerate(sf):
            sstrip.paste(f.resize((fw // 5, fh // 5), Image.LANCZOS), (i * (fw // 5 + 3), 0))
        get = lambda RR, m, arm: dict(p=RR[m][arm][q]["pred"], ok=RR[m][arm][q]["correct"], tok=RR[m][arm][q]["ptok"])
        e["scan"] = dict(video=mp4(sf, f"q{q}_snake.mp4", "600k"), strip=jpg(sstrip, f"q{q}_snakestrip.jpg", 85), nframes=len(sf),
                         nviews=len(sviews), mag=round(smag, 2),
                         ans={m: {k: get(RR, m, arm) for k, RR, arm in (("c", ress1, "img+vid"), ("ck", ress1, "img+keys"), ("tiles", ress1, "img+crop"),
                                                                        ("p", ress2, "img+vid"), ("pk", ress2, "img+keys"))
                                  if m in RR and arm in RR[m]} for m in models})
    ex.append(e)
    print("example", q, LABEL[key], len(frames), "frames")

# ---------------- still video vs image: the same picture through the video path (results/<model>_still.jsonl) ----------------
STILLROWS = [("Full image 1 MP, as an image", "img"), ("Full image 1 MP, as a 2-frame still video", "still@2"),
             ("Full image 1 MP, given 2 times as images", "imgx2"), ("Full image 1 MP, as a 4-frame still video", "still@4"),
             ("Full image 1 MP, given 8 times as images", "imgx8"), ("Full image 1 MP, as a 16-frame still video", "still@16"),
             ("Full image native ≤4 MP, as an image", "img4"), ("Full image native ≤4 MP, as a 2-frame still video", "stilln@2"),
             ("Oracle crop, as an image", "crop"), ("Oracle crop, as a 2-frame still video", "cstill@2"), ("Oracle crop, as an 8-frame still video", "cstill@8")]
STILLTESTS = [("2-frame still video vs image (1 MP)", "still@2", "img"), ("4-frame still video vs image given 2 times", "still@4", "imgx2"),
              ("16-frame still video vs image given 8 times", "still@16", "imgx8"), ("2-frame still video vs image (native)", "stilln@2", "img4"),
              ("crop: 2-frame still video vs image", "cstill@2", "crop"), ("crop: 8-frame still video vs image", "cstill@8", "crop")]
still = dict(rows=[], tests=[], models=[])
SR = {}
for m in models:
    f = f"{HERE}/results/{m}_still.jsonl"
    if os.path.exists(f):
        for line in open(f):
            r = json.loads(line)
            SR.setdefault(m, {}).setdefault(r["arm"], {})[r["qid"]] = r
        if all(len(SR[m].get(k, {})) == len(qids) for _, k in STILLROWS):
            still["models"].append(m)
for label, k in STILLROWS:
    still["rows"].append(dict(label=label, arm=k, acc={m: dict(all=100 * np.mean([SR[m][k][q]["correct"] for q in qids]),
                                                                tok=float(np.mean([SR[m][k][q]["ptok"] for q in qids])))
                                                         for m in still["models"]}))
for label, u, v in STILLTESTS:
    t = dict(label=label, m={})
    for m in still["models"]:
        x, y = [SR[m][u][q]["correct"] for q in qids], [SR[m][v][q]["correct"] for q in qids]
        p_, w, l = mcnemar(x, y)
        same = sum(SR[m][u][q]["pred"] == SR[m][v][q]["pred"] for q in qids)
        t["m"][m] = dict(p=p_, win=w, loss=l, d=100 * (np.mean(x) - np.mean(y)), same=100 * same / len(qids))
    still["tests"].append(t)

# ---------------- other benchmarks (results/<model>_<bench>_loc.jsonl) and the confidence gate ----------------
BNAMES = {"hrbench4k": "HR-Bench 4K", "hrbench8k": "HR-Bench 8K", "mmerw": "MME-RealWorld-Lite", "treebench": "TreeBench", "countbench": "CountBenchQA",
          "vstar": "V*Bench", "treebenchhf": "TreeBench (official form)"}
BASEL = {"zoomrefine": "Zoom-Refine (re-impl., stage 1 at 1 MP as in the paper)", "zoomrefine4": "Zoom-Refine (re-impl., stage 1 native)",
         "zoomeye": "ZoomEye (re-impl., τ 0.6 as in the paper)", "zoomeye_d1": "ZoomEye (re-impl., at least one zoom, τ 0.8)"}
BCOLS = [("Greedy, full image 1 MP", "none", "img"), ("Greedy, full image native ≤4 MP", "none", "img4"),
         ("Greedy, full image ≤16 MP (model default)", "none", "imgfull"),
         ("One-shot box: full image + crop", "one4m", "img+crop"), ("One-shot box: full image + zoom video", "one4m", "img+vid"),
         ("Tile search: full image + crop", "tiles", "img+crop"), ("Tile search: full image + zoom video", "tiles", "img+vid"),
         ("Tile search: full image 4 MP + crop", "tiles", "img4+crop"), ("Tile search: full image 4 MP + zoom video", "tiles", "img4+vid"),
         ("One-shot box: full image 4 MP + crop", "one4m", "img4+crop"), ("One-shot box: full image 4 MP + zoom video", "one4m", "img4+vid"),
         ("One-shot box at 16 MP: full image + crop", "one16m", "img+crop"), ("One-shot box at 16 MP: full image + zoom video", "one16m", "img+vid"),
         ("One-shot box at 16 MP: full image 4 MP + crop", "one16m", "img4+crop"), ("One-shot box at 16 MP: full image 4 MP + zoom video", "one16m", "img4+vid")]
ZSEL = [("Zoom-select: most confident of native, crop, video", [("none", "img4"), ("one4m", "img+crop"), ("one4m", "img+vid")]),
        ("Zoom-select with 16 MP boxes", [("none", "img4"), ("one16m", "img+crop"), ("one16m", "img+vid")]),
        ("Zoom-select with 4 and 16 MP boxes", [("none", "img4"), ("one4m", "img+crop"), ("one4m", "img+vid"), ("one16m", "img+crop"), ("one16m", "img+vid")])]
benches = dict(rows=[], gates=[], loc=[])
for m in models:                                  # localization on benchmarks with annotated target boxes (TreeBench)
    for bname in ("treebenchhf",):
        dd = f"{HERE}/tbhf/boxes/{m}"
        for f in sorted(os.listdir(dd)) if os.path.isdir(dd) else []:
            d = json.load(open(f"{dd}/{f}"))
            if "metrics" in d and d["metrics"]["all"]["view_hit"] == d["metrics"]["all"]["view_hit"]:     # not NaN
                benches["loc"].append(dict(bench=bname, model=m, label=slabel(d["spec"]), view=d["metrics"]["all"]["view_hit"],
                                           dev=d["metrics"]["dev"]["view_hit"], held=d["metrics"]["held"]["view_hit"],
                                           iou=d["metrics"]["all"]["iou"], tok=sum(d["tokens"].values()) / max(1, len(d["res"]))))


def gate(base, alt, qs, taus=(0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.98, 0.99, 1.01)):
    """Keep the base answer when its confidence is at least tau, else take the alternative. tau picked on dev (even ids)."""
    def run(t, sub):
        acc = np.mean([(base[q]["correct"] if (base[q].get("conf") or 0) >= t else alt[q]["correct"]) for q in sub])
        skip = np.mean([(base[q].get("conf") or 0) >= t for q in sub])
        return 100 * acc, 100 * skip
    dev = [q for q in qs if int(q) % 2 == 0]
    held = [q for q in qs if int(q) % 2 == 1]
    best = max(taus, key=lambda t: (run(t, dev)[0], -t))
    return dict(tau=best, all=run(best, qs), held=run(best, held), dev=run(best, dev),
                curve=[dict(tau=t, acc=run(t, qs)[0], skip=run(t, qs)[1]) for t in taus])


for bname in ["vstar", "hrbench4k", "hrbench8k", "mmerw", "treebenchhf"]:     # TreeBench: official form only (prep_treebench.py)
    for m in models:
        f = (f"{HERE}/results/{m}_conf.jsonl" if bname == "vstar" else f"{HERE}/results/{m}_treebenchhf.jsonl" if bname == "treebenchhf"
             else f"{HERE}/results/{m}_{bname}_loc.jsonl")
        if bname == "vstar" and not os.path.exists(f):
            f = f"{HERE}/results/{m}_loc.jsonl"
        if not os.path.exists(f):
            continue
        Rb = {}
        for ff in (f, f.replace("_loc.jsonl", "_loc2.jsonl"), f.replace("_loc.jsonl", "_loc16.jsonl")):   # extra arms / 16 MP boxes
            if os.path.exists(ff):
                for line in open(ff):
                    r = json.loads(line)
                    Rb.setdefault((r["src"], r["arm"]), {})[r["qid"]] = r
        if bname == "vstar":                      # V*: greedy arms missing from this run come from the main run (never overwrite)
            have = set(Rb)
            for line in open(f"{HERE}/results/{m}.jsonl"):
                r = json.loads(line)
                if r["src"] == "none" and (r["src"], r["arm"]) not in have:
                    Rb.setdefault((r["src"], r["arm"]), {})[r["qid"]] = r
        qs = sorted(Rb.get(("none", "img"), {}), key=lambda q: int(q))
        if not qs:
            continue
        row = dict(bench=bname, name=BNAMES[bname], model=m, n=len(qs), acc={}, tok={})
        for label, src, arm in BCOLS:
            d = Rb.get((src, arm))
            if d and len(d) == len(qs):
                row["acc"][label] = 100 * np.mean([d[q]["correct"] for q in qs])
                row["tok"][label] = float(np.mean([d[q]["ptok"] for q in qs]))
        # zoom-select: the most confident answer among native and the zoom arms; gated: native kept when conf >= tau (chosen on dev)
        dev = [q for q in qs if int(q) % 2 == 0]
        held = [q for q in qs if int(q) % 2 == 1]
        for zlab, ks in ZSEL:
            if not all(Rb.get(k) and len(Rb[k]) == len(qs) and all(Rb[k][q].get("conf") is not None for q in qs) for k in ks):
                continue
            pick = lambda q, ks=ks: Rb[max(ks, key=lambda k: Rb[k][q]["conf"])][q]
            row["acc"][zlab] = 100 * np.mean([pick(q)["correct"] for q in qs])
            def gacc(t, sub, ks=ks, pick=pick):
                return 100 * np.mean([(Rb[ks[0]][q] if Rb[ks[0]][q]["conf"] >= t else pick(q))["correct"] for q in sub])
            taus = [0.7, 0.9, 0.95, 0.98, 0.99, 0.995, 1.01]
            tb = max(taus, key=lambda t: (gacc(t, dev), -t))
            row["acc"][zlab + " + gate (τ from dev)"] = gacc(tb, qs)
            row.setdefault("gate", {})[zlab + " + gate (τ from dev)"] = dict(tau=tb, searched=100 * np.mean([Rb[ks[0]][q]["conf"] < tb for q in qs]),
                                                                           held=gacc(tb, held))
        bf = f"{HERE}/results/{m}_baselines.jsonl" if bname == "vstar" else f"{HERE}/results/{m}_{bname}_baselines.jsonl"
        for ff in (bf, bf.replace("_baselines", "_baselines2")):
            if os.path.exists(ff):
                Bl = {}
                for line in open(ff):
                    r = json.loads(line)
                    Bl.setdefault(r["method"], {})[r["qid"]] = r
                for meth, d in Bl.items():
                    if len(d) == len(qs):
                        row["acc"][BASEL.get(meth, meth)] = 100 * np.mean([d[q]["correct"] for q in qs])
        benches["rows"].append(row)
        base, alt = Rb.get(("none", "img4")), Rb.get(("tiles", "img+vid"))
        if base and alt and len(alt) == len(qs) and all(base[q].get("conf") is not None for q in qs):
            g = gate(base, alt, qs)
            benches["gates"].append(dict(bench=bname, name=BNAMES[bname], model=m, **g))

# ---------------- the plan's tools: count (CountBenchQA), director and loupe (V*) ----------------
def loadall(f):
    out = {}
    if os.path.exists(f):
        for line in open(f):
            r = json.loads(line)
            out.setdefault((r["src"], r["arm"]), {})[r["qid"]] = r
    return out


tools = dict(count=[], director=[], loupe=[])
CNTARMS = [("Plain image (native, tiny)", "none", "img4"), ("Plain image upsampled to 1 MP", "none", "imgup"),
           ("Numbered image only", "inst", "crop"), ("Image + numbered image", "inst", "img+crop"),
           ("Count video only", "inst", "vid"), ("Image + count video", "inst", "img+vid")]
for m in models:
    C = loadall(f"{HERE}/results/{m}_countbench_count.jsonl")
    if C:
        qs = sorted(C[("none", "img4")], key=str)          # CountBench ids are strings
        row = dict(model=m, n=len(qs), acc={}, pm1={})
        for label, src, arm in CNTARMS:
            d = C.get((src, arm))
            if d and len(d) == len(qs):
                row["acc"][label] = 100 * np.mean([d[q]["correct"] for q in qs])
                row["pm1"][label] = 100 * np.mean([abs(int(d[q]["pred"] or -99) - int(d[q]["label"])) <= 1 for q in qs])
        d = C[("inst", "vid")]
        row["acc"]["Detector only: number of boxes the model drew"] = 100 * np.mean([len(d[q]["boxes"]) == int(d[q]["label"]) for q in qs])
        row["pm1"]["Detector only: number of boxes the model drew"] = 100 * np.mean([abs(len(d[q]["boxes"]) - int(d[q]["label"])) <= 1 for q in qs])
        tools["count"].append(row)
    for dsuf, dsrc, dlab in (("_dir", "director", "grid cells or words"), ("_dirw", "directorw", "word targets only")):
      Dd = loadall(f"{HERE}/results/{m}{dsuf}.jsonl")
      if Dd and (dsrc, "img+dir") in Dd:
        qs = sorted(Dd[("none", "img")], key=int)
        d = Dd[(dsrc, "img+dir")]
        verbs = {}
        for q in qs:
            v = (d[q].get("loc") or "none").split("(")[0].strip()
            verbs.setdefault(v, []).append(d[q]["correct"])
        tools["director"].append(dict(model=m, kind=dlab, n=len(qs), img=100 * np.mean([Dd[("none", "img")][q]["correct"] for q in qs]),
                                      img4=100 * np.mean([Dd[("none", "img4")][q]["correct"] for q in qs]),
                                      dir=100 * np.mean([d[q]["correct"] for q in qs]),
                                      dironly=100 * np.mean([Dd[(dsrc, "dir")][q]["correct"] for q in qs]) if (dsrc, "dir") in Dd else None,
                                      verbs={v: dict(n=len(x), acc=100 * np.mean(x)) for v, x in sorted(verbs.items(), key=lambda kv: -len(kv[1]))},
                                      calls=[d[q].get("loc") for q in qs[:12]]))
    L = loadall(f"{HERE}/results/{m}_loupe.jsonl")
    if L and ("gt", "img+loupe") in L:
        qs = sorted(L[("none", "img")], key=int)
        acc_ = lambda k: 100 * np.mean([L[k][q]["correct"] for q in qs])
        tok_ = lambda k: float(np.mean([L[k][q]["ptok"] for q in qs]))
        tools["loupe"].append(dict(model=m, rows=[(lab, acc_(k), tok_(k)) for lab, k in (
            ("Plain image 1 MP", ("none", "img")), ("Full image + zoom video (16 frames)", ("gt", "img+vid")), ("Zoom video only", ("gt", "vid")),
            ("Full image + loupe video (16 frames)", ("gt", "img+loupe")), ("Loupe video only", ("gt", "loupe"))) if k in L]))

# ---------------- robustness to wrong boxes: oracle box shifted by a share of the image diagonal ----------------
noise = []
for m in models:
    Nz = loadall(f"{HERE}/results/{m}_noise.jsonl")
    if not Nz:
        continue
    qs = sorted(Nz[("none", "img")], key=int)
    for src, shift in (("gt", 0), ("n05", 5), ("n10", 10), ("n20", 20), ("n40", 40)):
        row = dict(model=m, shift=shift, acc={})
        for arm in ("crop", "vid", "img+crop", "img+vid"):
            d = Nz.get((src, arm))
            if d and len(d) == len(qs):
                row["acc"][arm] = 100 * np.mean([d[q]["correct"] for q in qs])
        d = Nz.get((src, "crop"))
        row["hit"] = 100.0 if src == "gt" else (100 * np.mean([v for q in qs for v in (d[q].get("hit") or [])]) if d else None)
        noise.append(row)

# ---------------- trajectory: path shape and dwell at 16 frames (results/<model>_traj16.jsonl) ----------------
traj = dict(models=[], cells=[])
for m in models:
    f = f"{HERE}/results/{m}_traj16.jsonl"
    if not os.path.exists(f):
        continue
    Tr = {}
    for line in open(f):
        r = json.loads(line)
        Tr.setdefault(r["arm"], {})[r["qid"]] = r
    two = [d["question_id"] for d in items if len(json.load(open(f"{RAW}/{d['image'].replace('.jpg', '.json')}"))["bbox"]) > 1]
    one_ = [q for q in qids if q not in set(two)]
    if not all(len(Tr.get(k, {})) == len(qids) for k in Tr):
        continue
    traj["models"].append(m)
    ref = Tr.get("img+tvid@tour:2")
    for arm, d in Tr.items():
        if "@" not in arm:
            continue
        c = dict(model=m, arm=arm, all=100 * np.mean([d[q]["correct"] for q in qids]),
                 two=100 * np.mean([d[q]["correct"] for q in two]), one=100 * np.mean([d[q]["correct"] for q in one_]), ntwo=len(two))
        if ref and arm != "img+tvid@tour:2" and arm.startswith("img+"):
            p_, w, l = mcnemar([d[q]["correct"] for q in qids], [ref[q]["correct"] for q in qids])
            c["vs_ref"] = dict(p=p_, win=w, loss=l)
        traj["cells"].append(c)

# ---------------- shuffle examples: 8-frame zoom videos in order / shuffled frames / shuffled pairs ----------------
def ordstrip(fr, ranks, path):
    """Frames boxed in the pairs Qwen3-VL merges into one token group; each labelled with its rank along the zoom (1 = full view)."""
    tw, th, gin, gout, pad = 192, 125, 4, 22, 6
    W_ = pad * 2 + 8 * tw + 4 * gin + 3 * gout + 8 * 0
    S_ = Image.new("RGB", (W_, th + 2 * pad), (11, 20, 51))
    d_ = ImageDraw.Draw(S_)
    font = ImageFont.load_default(size=18)
    x = pad
    for k, (f, rk) in enumerate(zip(fr, ranks)):
        S_.paste(f.resize((tw, th), Image.LANCZOS), (x, pad))
        d_.rectangle((x, pad, x + 30, pad + 24), fill=(11, 20, 51))
        d_.text((x + 5, pad + 2), str(rk), fill=(247, 228, 99) if rk == 8 else (238, 241, 255), font=font)
        if k % 2 == 1:
            d_.rectangle((x - tw - gin - 3, pad - 3, x + tw + 2, pad + th + 2), outline=(79, 193, 198), width=3)
        x += tw + (gin if k % 2 == 0 else gout)
    S_.save(f"{OUT}/media/{path}", quality=85)
    return f"media/{path}"


shuf = []
FR = {}
for m in models:
    f = f"{HERE}/results/{m}_frames.jsonl"
    if os.path.exists(f):
        for line in open(f):
            r = json.loads(line)
            if r["arm"] in ("img+vid@8", "img+vid@8s", "img+vid@8p"):
                FR.setdefault(m, {}).setdefault(r["arm"], {})[r["qid"]] = r
SEL = "Qwen3-VL-4B-Instruct"
if SEL in FR and all(len(FR[SEL].get(k, {})) == len(qids) for k in ("img+vid@8", "img+vid@8s", "img+vid@8p")):
    S8 = FR[SEL]
    score = lambda q, arm: sum(FR[m][arm][q]["correct"] for m in FR)        # how many models get it right
    typ = [d for d in items if S8["img+vid@8"][d["question_id"]]["correct"] and not S8["img+vid@8s"][d["question_id"]]["correct"]
           and S8["img+vid@8p"][d["question_id"]]["correct"]]
    typ.sort(key=lambda d: -(score(d["question_id"], "img+vid@8") - score(d["question_id"], "img+vid@8s")))
    pick = [d for d in typ if d["category"] == "direct_attributes"][:3] + [d for d in typ if d["category"] == "relative_position"][:1]
    counter = [d for d in items if not S8["img+vid@8"][d["question_id"]]["correct"] and S8["img+vid@8s"][d["question_id"]]["correct"]]
    counter += [d for d in items if S8["img+vid@8"][d["question_id"]]["correct"] and not S8["img+vid@8p"][d["question_id"]]["correct"]]
    for d in pick + counter[:2]:
        q = d["question_id"]
        im = Image.open(f"{RAW}/{d['image']}").convert("RGB")
        ann = json.load(open(f"{RAW}/{d['image'].replace('.jpg', '.json')}"))
        gt = [[x, y, x + w, y + h] for x, y, w, h in ann["bbox"]]
        dense = R.render(im, R.zoom_script(gt), a.frame_px, max_frames=0, ratio=1.03, pan_step=0.05)
        base = R.nframes_video(list(range(len(dense))), "8", q)
        rows = []
        for name, spec in (("In order", "8"), ("Shuffled frames", "8s"), ("Shuffled pairs", "8p")):
            idx = R.nframes_video(list(range(len(dense))), spec, q)
            ranks = [base.index(i) + 1 for i in idx]
            pos = ranks.index(8)
            partner = ranks[pos + 1] if pos % 2 == 0 else ranks[pos - 1]
            arm = f"img+vid@{spec}"
            rows.append(dict(name=name, img=ordstrip([dense[i] for i in idx], ranks, f"q{q}_ord{spec}.jpg"), partner=partner,
                             ans={m: dict(p=FR[m][arm][q]["pred"], ok=FR[m][arm][q]["correct"]) for m in FR if arm in FR[m]}))
        o8, s8, p8 = (S8[k][q]["correct"] for k in ("img+vid@8", "img+vid@8s", "img+vid@8p"))
        kind = ("typical: in order right, shuffled frames wrong, shuffled pairs right" if (o8, s8, p8) == (1, 0, 1) else
                "counter-example: shuffled frames right, in order wrong" if (o8, s8) == (0, 1) else "counter-example: shuffled pairs wrong")
        shuf.append(dict(qid=q, cat=d["category"], kind=kind, question=d["text"].split("\n")[0], options=opts(d["text"]), label=d["label"],
                         nframes=len(dense), rows=rows))
        print("shuffle example", q, kind)

allq = [dict(qid=d["question_id"], cat=d["category"], q=d["text"].split("\n")[0], label=d["label"],
             a={m: "".join(res[m][arm][d["question_id"]]["pred"] or "-" for arm in ARMS if arm in res[m]) for m in models})
        for d in items]
data = dict(models=models, main=a.main, arms=ARMS, names=NAMES, acc=acc, tests=tests, accp=accp, testsp=testsp, boxq=boxq, scan=scan, gap=gap, frames=fdata, shuf=shuf, still=still, benches=benches, traj=traj, tools=tools, noise=noise,
            attnhit={m: {k: json.load(open(f"{HERE}/attn/{m}_px1048576_k16.json"))[k] for k in ("hit1", "hit3")} for m in models
                     if os.path.exists(f"{HERE}/attn/{m}_px1048576_k16.json")}, ex=ex, allq=allq,
            frame_px=a.frame_px, max_frames=a.max_frames)
json.dump(data, open(f"{OUT}/data.json", "w"))
import report_controls  # noqa: E402
import report_examples  # noqa: E402
import report_ideas  # noqa: E402
import report_new  # noqa: E402
import report_plan  # noqa: E402
ctl, data["hero"] = report_controls.build()
tpl = open(f"{HERE}/report_template.html").read().replace("<!--CONTROLS-->", ctl).replace("<!--TRIED-->", report_controls.TRIED[0]).replace("<!--IDEAS-->", report_ideas.build()).replace("<!--PLAN-->", report_plan.build()).replace("<!--NEWPLAN-->", report_new.new("plan")).replace("<!--NEWEX-->", report_examples.build()).replace("<!--NEWEXB-->", report_new.new("examples")).replace(
    "<!--NEWNOTE-->", f'<span class="new" style="margin-left:0">New</span> marks results added since {report_new.SINCE[8:10]} December, {report_new.SINCE[11:]}.')
open(f"{OUT}/index.html", "w").write(tpl.replace("/*DATA*/null", json.dumps(data).replace("</", "<\\/")))
print("wrote", OUT, "examples", len(ex), "size MB", sum(os.path.getsize(f"{OUT}/media/{f}") for f in os.listdir(f"{OUT}/media")) / 1e6)
