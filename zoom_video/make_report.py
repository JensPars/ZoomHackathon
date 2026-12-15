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
from PIL import Image, ImageDraw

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

allq = [dict(qid=d["question_id"], cat=d["category"], q=d["text"].split("\n")[0], label=d["label"],
             a={m: "".join(res[m][arm][d["question_id"]]["pred"] or "-" for arm in ARMS if arm in res[m]) for m in models})
        for d in items]
data = dict(models=models, main=a.main, arms=ARMS, names=NAMES, acc=acc, tests=tests, accp=accp, testsp=testsp, boxq=boxq, scan=scan, ex=ex, allq=allq,
            frame_px=a.frame_px, max_frames=a.max_frames)
json.dump(data, open(f"{OUT}/data.json", "w"))
tpl = open(f"{HERE}/report_template.html").read()
open(f"{OUT}/index.html", "w").write(tpl.replace("/*DATA*/null", json.dumps(data).replace("</", "<\\/")))
print("wrote", OUT, "examples", len(ex), "size MB", sum(os.path.getsize(f"{OUT}/media/{f}") for f in os.listdir(f"{OUT}/media")) / 1e6)
