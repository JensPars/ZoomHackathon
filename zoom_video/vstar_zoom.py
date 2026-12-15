"""V*Bench: zoom video vs zoomed-in images vs greedy on the plain image (Qwen3-VL, vLLM, greedy decoding).

Arms (all greedy, one pass; the box comes from the V* annotation (gt) or from the model's own grounding call (pred)):
  img         full image at 1 MP (1024 visual tokens)                       = greedy baseline
  img4        full image at native resolution, capped at 4 MP              = spend tokens on pixels instead
  crop        the zoomed-in view(s) only (= the zoom's final frame)
  img+crop    full image + zoomed-in view(s)                                = one-shot crop approach (ViCrop / READ-3 style)
  vid         zoom video only (push-in to the target; tour A -> both -> B for two targets)
  img+vid     full image + zoom video
  img+vid8    full image + the zoom video subsampled to 8 frames
  img+keys    full image + every other video frame as separate images       = same tokens as img+vid, image pathway
  img+shuf    full image + zoom video with frames shuffled                  = does frame order matter
usage: CUDA_VISIBLE_DEVICES=1 python vstar_zoom.py --model Qwen/Qwen3-VL-4B-Instruct
"""
import argparse
import json
import math
import os
import random
import re
import time

os.environ.setdefault("HF_HOME", "/work3/monka/.CACHE")
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

import bench  # noqa: E402
import render as R  # noqa: E402

RAW = "/work3/monka/TTAugV2/data/vstar_raw"
ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen3-VL-4B-Instruct")
ap.add_argument("--bench", default="vstar", help="vstar, or a benchdata/<bench> folder from prep_bench.py")
ap.add_argument("--n", type=int, default=0, help="first n questions (0 = all 191)")
ap.add_argument("--full_px", type=int, default=1024 * 32 * 32)
ap.add_argument("--native_px", type=int, default=4 * 1024 * 32 * 32)
ap.add_argument("--full16_px", type=int, default=16 * 1024 * 32 * 32, help="image budget of the imgfull arm (the model's default maximum)")
ap.add_argument("--frame_px", type=int, default=512 * 512)
ap.add_argument("--max_frames", type=int, default=16)
ap.add_argument("--src", default="gt,pred")
ap.add_argument("--arms", default="img,img4,crop,img+crop,vid,img+vid,img+vid8,img+keys,img+shuf")
ap.add_argument("--snake_mag", type=float, default=1.0, help="frame px per source px of the snake views (1.0 = native pixels)")
ap.add_argument("--snake_overlap", type=float, default=0.2)
ap.add_argument("--snake_max_pos", type=int, default=30, help="views per image; larger images get slightly wider views")
ap.add_argument("--suffix", default="", help="appended to the output file name")
ap.add_argument("--boxes_file", default="", help="name=path,... of boxes JSONs from refine_loc.py; each name is usable as a --src")
ap.add_argument("--chunk", type=int, default=16)
ap.add_argument("--gpu_util", type=float, default=0.85)
ap.add_argument("--max_num_seqs", type=int, default=0, help="cap on requests in flight (0 = vLLM default); lowers activation peaks")
ap.add_argument("--dump", type=int, default=3, help="contact sheets of the first k videos")
ap.add_argument("--out", default="/work3/monka/Hackt/results")
a = ap.parse_args()
ARMS = a.arms.split(",")
SRCS = a.src.split(",")
os.makedirs(f"{a.out}/sheets", exist_ok=True)
tag = a.model.split("/")[-1] + (f"_{a.bench}" if a.bench != "vstar" else "") + (f"_n{a.n}" if a.n else "") + a.suffix

DESC = {
    "img": "",
    "img4": "",
    "crop": "The image(s) show enlarged views of the part(s) of a photo that matter for the question.\n",
    "img+crop": "The first image is the full photo. The next image(s) show enlarged views of the part(s) of the photo that "
                "matter for the question.\n",
    "vid": "The video was made from one still photo: the camera starts on the whole photo and zooms in on the part(s) that "
           "matter for the question.\n",
    "img+vid": "The image is the full photo. The video was made from the same photo: the camera starts on the whole photo and "
               "zooms in on the part(s) that matter for the question.\n",
    "img+keys": "The first image is the full photo. The next images are frames, in order, of a camera that starts on the whole "
                "photo and zooms in on the part(s) that matter for the question.\n",
}
DESC["img+vid8"] = DESC["img+shuf"] = DESC["img+vid"]
DESC["img+traj"] = ("The image is the full photo. The video was made from the same photo: the camera searches the photo and zooms in "
                    "on the part(s) that matter for the question.\n")
SNAKE = ("the camera zooms in and scans the whole photo in a snake pattern: along the top row from left to right, then the next "
         "row from right to left, and so on")
ORDER = "in snake order (top row left to right, next row right to left, and so on)"
DESC_SCAN = dict(DESC, **{
    "crop": f"The images are overlapping close-up views that together cover a whole photo, {ORDER}.\n",
    "img+crop": f"The first image is the full photo. The next images are overlapping close-up views that together cover it, {ORDER}.\n",
    "vid": f"The video was made from one still photo: {SNAKE}.\n",
    "img+vid": f"The image is the full photo. The video was made from the same photo: {SNAKE}.\n",
    "img+keys": f"The first image is the full photo. The next images are frames, in order, of a camera that {SNAKE.split('the camera ')[1]}.\n"})
LOC = ("{q}\n\nDo not answer the question. Locate each object named in the question. "
       "Output one bounding box per object in JSON: [{{\"bbox_2d\": [x1, y1, x2, y2], \"label\": \"...\"}}]")


def load():
    return bench.load(a.bench, a.n)


def fit(img, px):
    return img.resize(R.frame_size(*img.size, min(px, img.size[0] * img.size[1])), Image.LANCZOS)


def letter(t):
    m = re.match(r"\s*\(?([A-D])\b", t) or re.search(r"\b([A-D])\b", t)
    return m.group(1) if m else ""


def pred_boxes(text, W, H):
    q = [[float(v) for v in m] for m in re.findall(r"(-?\d+\.?\d*)\s*,\s*(-?\d+\.?\d*)\s*,\s*(-?\d+\.?\d*)\s*,\s*(-?\d+\.?\d*)", text)]
    out = []
    for x1, y1, x2, y2 in q:  # Qwen3-VL grounding: 0-1000 normalised
        b = [max(0, min(x1, x2) / 1000 * W), max(0, min(y1, y2) / 1000 * H), min(W, max(x1, x2) / 1000 * W), min(H, max(y1, y2) / 1000 * H)]
        if b[2] - b[0] >= 2 and b[3] - b[1] >= 2 and b not in out:
            out.append(b)
    return out[:2] or [[W * 0.25, H * 0.25, W * 0.75, H * 0.75]], bool(out)


def hit(gt, boxes):  # GT centre inside some predicted box, per GT box
    return [any(b[0] <= (g[0] + g[2]) / 2 <= b[2] and b[1] <= (g[1] + g[3]) / 2 <= b[3] for b in boxes) for g in gt]


def vmeta(T):
    return {"fps": 2.0, "duration": T / 2.0, "total_num_frames": T, "frames_indices": list(range(T)),
            "video_backend": "opencv", "do_sample_frames": False}


def sheet(frames, crops, path):
    w, h = frames[0].size
    cols = 8
    rows = math.ceil(len(frames) / cols) + 1
    s = Image.new("RGB", (cols * w // 2, rows * h // 2), (40, 40, 40))
    for i, f in enumerate(frames):
        s.paste(f.resize((w // 2, h // 2)), ((i % cols) * w // 2, (i // cols) * h // 2))
    for i, c in enumerate(crops):
        s.paste(c.resize((w // 2, h // 2)), (i * w // 2, (rows - 1) * h // 2))
    s.save(path)


from transformers import AutoProcessor  # noqa: E402
from vllm import LLM, SamplingParams  # noqa: E402
from vllm.sampling_params import StructuredOutputsParams  # noqa: E402

proc = AutoProcessor.from_pretrained(a.model)
llm = LLM(model=a.model, max_model_len=32768, limit_mm_per_prompt={"image": 48, "video": 1},
          gpu_memory_utilization=a.gpu_util, seed=0, **({"max_num_seqs": a.max_num_seqs} if a.max_num_seqs else {}))
_SP = {}


def sp_for(it):
    """Answer = one option letter, or a number for counting benchmarks (constrained decoding), so no arm loses points to
    replies that start explaining and get cut off (seen with several images in the prompt, 2B most)."""
    L = tuple(it.get("choices") or re.findall(r"^\(([A-G])\)", it["text"], re.M))
    if L not in _SP:
        _SP[L] = (SamplingParams(temperature=0.0, max_tokens=2, logprobs=1, structured_outputs=StructuredOutputsParams(choice=list(L))) if L else
                  SamplingParams(temperature=0.0, max_tokens=6, logprobs=1, structured_outputs=StructuredOutputsParams(regex=r"[0-9]{1,3}")))
    return _SP[L]


def prompt(n_img, n_vid, text):
    content = [{"type": "image"}] * n_img + [{"type": "video"}] * n_vid + [{"type": "text", "text": text}]
    return proc.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True)


STILL = ("still@", "stilln@", "imgx", "imgfull")   # box-free still-image arms: the picture repeated as a video, or as several images


def req(arm, it, full, views, frames, desc=DESC, traj=None, dense=None):
    if arm.startswith(("still@", "stilln@")):           # the full image repeated T times as a video (no motion)
        T = int(arm.split("@")[1])
        return dict(prompt=prompt(0, 1, it["text"]), multi_modal_data={"video": [(np.stack([np.asarray(full)] * T), vmeta(T))]}), T
    if arm == "imgfull":                                 # the plain image at up to 16 MP (the model's own default budget)
        return dict(prompt=prompt(1, 0, it["text"]), multi_modal_data={"image": [full]}), 0
    if arm.startswith("imgx"):                           # the full image given k times as separate images (token control)
        k = int(arm[4:])
        return dict(prompt=prompt(k, 0, it["text"]), multi_modal_data={"image": [full] * k}), 0
    if arm.startswith("cstill@"):                        # each oracle crop repeated T times as a video
        T = int(arm.split("@")[1])
        fr = [v for v in views for _ in range(T)]
        return dict(prompt=prompt(0, 1, "The video shows enlarged views of the part(s) of a photo that matter for the question.\n" + it["text"]),
                    multi_modal_data={"video": [(np.stack([np.asarray(f) for f in fr]), vmeta(len(fr)))]}), len(fr)
    if arm.split("@")[0] in ("tvid", "img+tvid"):
        base, spec = arm.split("@")
        style, dwell = spec.split(":")
        if style == "cut":
            n_t = (16 - 2) // max(1, len(views))
            fr = [frames[0]] * 2 + [v for v in views for _ in range(n_t)]
            fr = fr + [fr[-1]] * (16 - len(fr))
        else:
            fr = R.render(it["_im"], R.tour_script(it["_bx"], style, int(dwell)), a.frame_px, max_frames=16)
        vid = (np.stack([np.asarray(f) for f in fr]), vmeta(len(fr)))
        if base == "tvid":
            return dict(prompt=prompt(0, 1, desc["vid"] + it["text"]), multi_modal_data={"video": [vid]}), len(fr)
        return dict(prompt=prompt(1, 1, desc["img+vid"] + it["text"]), multi_modal_data={"image": [full], "video": [vid]}), len(fr)
    if "@" in arm:
        base, spec = arm.split("@")
        fr = R.nframes_video(dense, spec, it["qid"])
        vid = (np.stack([np.asarray(f) for f in fr]), vmeta(len(fr)))
        if base == "vid":
            return dict(prompt=prompt(0, 1, desc["vid"] + it["text"]), multi_modal_data={"video": [vid]}), len(fr)
        return dict(prompt=prompt(1, 1, desc["img+vid"] + it["text"]), multi_modal_data={"image": [full], "video": [vid]}), len(fr)
    t = desc[arm] + it["text"]
    if arm in ("img", "img4"):
        return dict(prompt=prompt(1, 0, t), multi_modal_data={"image": [full]}), 0
    if arm == "crop":
        return dict(prompt=prompt(len(views), 0, t), multi_modal_data={"image": views}), 0
    if arm == "img+crop":
        return dict(prompt=prompt(1 + len(views), 0, t), multi_modal_data={"image": [full] + views}), 0
    if arm == "img+keys":
        keys = frames[1::2]
        return dict(prompt=prompt(1 + len(keys), 0, t), multi_modal_data={"image": [full] + keys}), len(keys)
    fr = frames
    if arm == "img+vid8":
        fr = [frames[round(i * (len(frames) - 1) / 7)] for i in range(8)] if len(frames) > 8 else frames
    if arm == "img+traj":
        fr = traj
    if arm == "img+shuf":
        fr = frames[:]
        random.Random(int(it["qid"])).shuffle(fr)
    vid = (np.stack([np.asarray(f) for f in fr]), vmeta(len(fr)))
    if arm == "vid":
        return dict(prompt=prompt(0, 1, t), multi_modal_data={"video": [vid]}), len(fr)
    return dict(prompt=prompt(1, 1, t), multi_modal_data={"image": [full], "video": [vid]}), len(fr)


items = load()
BF = {kv.split("=")[0]: json.load(open(kv.split("=")[1]))["res"] for kv in a.boxes_file.split(",") if kv}
rows, t0, dumped = [], time.time(), 0
for c0 in range(0, len(items), a.chunk):
    chunk = items[c0:c0 + a.chunk]
    imgs = [Image.open(it["path"]).convert("RGB") for it in chunk]
    fulls = [fit(im, a.full_px) for im in imgs]
    boxes, locs = {}, {}
    if "gt" in SRCS:
        for it in chunk:
            boxes[(it["qid"], "gt")] = (it["gt"], True)
    for name, bf in BF.items():
        for it in chunk:
            boxes[(it["qid"], name)] = (bf[it["qid"]]["boxes"][:2], True)
    if "pred" in SRCS:
        lr = [dict(prompt=prompt(1, 0, LOC.format(q=it["q"])), multi_modal_data={"image": [f]}) for it, f in zip(chunk, fulls)]
        for it, im, o in zip(chunk, imgs, llm.generate(lr, SPL, use_tqdm=False)):
            boxes[(it["qid"], "pred")] = pred_boxes(o.outputs[0].text, *im.size)
            locs[it["qid"]] = o.outputs[0].text
    reqs, meta, sps = [], [], []
    for it, im, full in zip(chunk, imgs, fulls):
        s0 = len(meta)
        for arm in [x for x in ARMS if x in ("img", "img4") or x.startswith(STILL)]:
            if True:
                src_im = fit(im, a.full16_px) if arm == "imgfull" else fit(im, a.native_px) if arm == "img4" or arm.startswith("stilln@") else full
                r, nf = req(arm, it, src_im, [], [])
                reqs.append(r)
                sps.append(sp_for(it))
                meta.append(dict(arm=arm, src="none", nf=nf))
        for src in SRCS:
            mag = None
            if src.startswith("snake"):   # box-free snake scan; arms reuse their names (img+crop = the scan views as images)
                frames, pos, mag = R.snake(im, a.frame_px, a.snake_mag, a.snake_overlap, a.snake_max_pos, hold=int(src[-1]))
                views = [R.cam_crop(im, c, frames[0].size) for c in pos]
                bx, ok = [[cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2] for cx, cy, w, h in pos], True
            else:
                bx, ok = boxes[(it["qid"], src)]
                views = [R.final_view(im, b, a.frame_px) for b in bx]
                frames = R.render(im, R.zoom_script(bx), a.frame_px, max_frames=a.max_frames)
            if dumped < a.dump and (src == "gt" or src.startswith("snake")):
                sheet(frames, views, f"{a.out}/sheets/{tag}_q{it['qid']}.png")
                dumped += 1
            it["_im"], it["_bx"] = im, bx      # for the trajectory arms
            dense = None
            if any("@" in arm for arm in ARMS):   # fine camera path (about 1.03x zoom per frame) to sample N frames from
                dense = R.render(im, R.zoom_script(bx), a.frame_px, max_frames=0, ratio=1.03, pan_step=0.05)
            traj = None
            if "img+traj" in ARMS and src in BF:
                tr = BF[src][it["qid"]]["trace"][:2]
                traj = R.render(im, R.traj_script(tr, bx[:len(tr)], *im.size), a.frame_px, max_frames=a.max_frames, margin=1.0) if tr else frames
            for arm in ARMS:
                if arm in ("img", "img4") or arm.startswith(STILL) or (src == "snake2" and arm in ("img+crop", "crop")) or (arm == "img+traj" and traj is None):
                    continue
                if arm.startswith("img4+"):            # same arm with the full image at native resolution (<= 4 MP) instead of 1 MP
                    r, nf = req(arm.replace("img4+", "img+"), it, fit(im, a.native_px), views, frames, DESC, traj, dense)
                else:
                    r, nf = req(arm, it, full, views, frames, DESC_SCAN if src.startswith("snake") else DESC, traj, dense)
                reqs.append(r)
                sps.append(sp_for(it))
                meta.append(dict(arm=arm, src=src, nf=nf, box_ok=ok, hit=hit(it["gt"], bx) if src == "pred" or src in BF else None, loc=locs.get(it["qid"]),
                                 mag=None if mag is None else round(mag, 3), nviews=len(bx),
                                 boxes=[[round(v) for v in b] for b in bx]))
        it.pop("_im", None)                     # do not keep this question's image past its requests
        it.pop("_bx", None)
        for m in meta[s0:]:
            m.update(qid=it["qid"], cat=it["cat"], label=it["label"])
    for m, o in zip(meta, llm.generate(reqs, sps, use_tqdm=False)):
        p = o.outputs[0].text.strip() or letter(o.outputs[0].text)
        lps = o.outputs[0].logprobs or []         # probability of the chosen answer's first token (raw model distribution)
        conf = math.exp(next(iter(lps[0].values())).logprob) if lps and lps[0] else None
        if lps and lps[0] and o.outputs[0].token_ids:
            t0_ = o.outputs[0].token_ids[0]
            conf = math.exp(lps[0][t0_].logprob) if t0_ in lps[0] else conf
        m.update(out=o.outputs[0].text, pred=p, correct=int(p == m["label"]), ptok=len(o.prompt_token_ids), conf=conf)
        rows.append(m)
    print(f"[{time.time() - t0:.0f}s] {c0 + len(chunk)}/{len(items)} questions, {len(rows)} answers", flush=True)

with open(f"{a.out}/{tag}.jsonl", "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")


def mcnemar(x, y):  # exact two-sided p on discordant pairs
    b = sum(1 for i, j in zip(x, y) if i and not j)
    c = sum(1 for i, j in zip(x, y) if j and not i)
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n)


by = {}
for r in rows:
    by.setdefault((r["arm"], r["src"]), {})[r["qid"]] = r
qids = [it["qid"] for it in items]
base = by[("img", "none")]
lines = [f"# {a.model}  V*Bench n={len(items)}  frame_px={a.frame_px} full_px={a.full_px} max_frames={a.max_frames}",
         f"{'arm':10s} {'box':5s} {'all':>6s} {'attr':>6s} {'pos':>6s} {'tokens':>7s} {'frames':>6s} {'d_img':>6s} {'p_img':>6s} {'d_crop':>6s} {'p_crop':>6s}"]
for (arm, src), d in sorted(by.items(), key=lambda kv: (kv[0][1] != "none", kv[0][1], ARMS.index(kv[0][0]))):
    x = [d[q]["correct"] for q in qids]
    acc = 100 * np.mean(x)
    att = 100 * np.mean([d[q]["correct"] for q in qids if d[q]["cat"] == "direct_attributes"])
    pos = 100 * np.mean([d[q]["correct"] for q in qids if d[q]["cat"] == "relative_position"])
    xb = [base[q]["correct"] for q in qids]
    cr = by.get(("img+crop", src))
    dc = pc = float("nan")
    if cr and arm != "img+crop":
        xc = [cr[q]["correct"] for q in qids]
        dc, pc = acc - 100 * np.mean(xc), mcnemar(x, xc)
    lines.append(f"{arm:10s} {src:5s} {acc:6.1f} {att:6.1f} {pos:6.1f} {np.mean([d[q]['ptok'] for q in qids]):7.0f} "
                 f"{np.mean([d[q]['nf'] for q in qids]):6.1f} {acc - 100 * np.mean(xb):+6.1f} {mcnemar(x, xb):6.3f} {dc:+6.1f} {pc:6.3f}")
pr = by.get(("img+crop", "pred"))
if pr:
    h = [v for q in qids for v in pr[q]["hit"]]
    lines.append(f"pred boxes: parsed {np.mean([pr[q]['box_ok'] for q in qids]):.2%}, GT centre inside a predicted box {np.mean(h):.2%}")
lines.append(f"wall time {time.time() - t0:.0f}s")
open(f"{a.out}/{tag}_summary.txt", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
