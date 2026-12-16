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
  img+keyst   img+keys plus the video pathway's timestamp text                = are timestamps what helps
  img+hold    full image + the video's last frame held for the whole video   = same tokens, no motion
  img+list    full image + the boxes as text (count tool)                    = is drawing them needed
  img+tell    full image + the regions' coordinates as text                  = telling where to look
  img+mark    full image with the regions outlined                           = showing where to look, no close-up
  img+erase   full image with the regions blurred away                       = what the model says without the evidence
  img+erand   the same, with equally large regions elsewhere                 = does erasing anything hurt
  hold        img+hold without the full image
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
import ckpt  # noqa: E402
import render as R  # noqa: E402

RAW = "/work3/monka/TTAugV2/data/vstar_raw"
ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen3-VL-4B-Instruct")
ap.add_argument("--bench", default="vstar", help="vstar, or a benchdata/<bench> folder from prep_bench.py")
ap.add_argument("--data", default="", help="a benchmark folder in V* layout (e.g. prep_treebench.py output); overrides --bench")
ap.add_argument("--n", type=int, default=0, help="first n questions (0 = all 191)")
ap.add_argument("--full_px", type=int, default=1024 * 32 * 32)
ap.add_argument("--native_px", type=int, default=4 * 1024 * 32 * 32)
ap.add_argument("--full16_px", type=int, default=16 * 1024 * 32 * 32, help="image budget of the imgfull arm (the model's default maximum)")
ap.add_argument("--frame_px", type=int, default=512 * 512)
ap.add_argument("--max_frames", type=int, default=16)
ap.add_argument("--max_up", type=float, default=2.0, help="largest enlargement of source pixels in a zoomed view")
ap.add_argument("--max_boxes", type=int, default=2, help="regions toured per question")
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
ap.add_argument("--orders", type=int, default=1, help="ask with the options in this many orders and add up the probabilities (orders.py)")
ap.add_argument("--cot", type=int, default=0, help="every arm (baselines too) first writes up to this many tokens of reasoning, then the constrained answer")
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
DESC["img+hold"] = DESC["img+vid"]
CNT = ("each object that may need counting is outlined one at a time with a running number")
DESC_CNT = dict(DESC, **{
    "crop": "The image is the photo with each object that may need counting outlined and numbered.\n",
    "img+crop": "The first image is the photo. The second image is the same photo with each object that may need counting outlined and numbered.\n",
    "vid": f"The video was made from one photo: {CNT}.\n",
    "img+vid": f"The image is the photo. The video was made from the same photo: {CNT}.\n",
    "img+keys": f"The first image is the photo. The next images are frames, in order, of a video made from the same photo: {CNT}.\n",
    "img+hold": "The image is the photo. The video shows the same photo with each object that may need counting outlined and numbered.\n"})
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
INST = ("{q}\n\nDo not answer the question. Locate every object instance that has to be counted to answer it. "
        "Output one bounding box per instance in JSON: [{{\"bbox_2d\": [x1, y1, x2, y2], \"label\": \"...\"}}]")
MENU = """You can ask for a short video of this image before you answer.
Write ONE line.
zoom(X)            look closely at X
tour(X, Y)         go from X to Y (where things are)
count(X)           number every X one by one
focus(X)           look closely at X, keeping the rest in view
scan(rows)         pass over the whole image (rows, columns or grid)
none               the image is enough
X is a cell number 1-9 from the grid (6.2 = cell 2 inside cell 6), or a few words like "red car"."""
_T = r'([1-9](\.[1-9])?|"[^"\n]{1,40}")'
DGRAMMAR = rf'none|(zoom|focus|count)\({_T}\)|tour\({_T}, ?{_T}\)|scan\((rows|columns|grid)\)'
_W = r'("[^"\n]{1,40}")'                   # word targets only: the model names the object, then grounds it itself
DGRAMMAR_W = rf'none|(zoom|count)\({_W}\)|tour\({_W}, ?{_W}\)|scan\((rows|columns|grid)\)'
MENU_W = MENU.replace("focus(X)           look closely at X, keeping the rest in view\n", "").replace(
    'X is a cell number 1-9 from the grid (6.2 = cell 2 inside cell 6), or a few words like "red car".', 'X is a few words naming the object, like "red car".')
LOC = ("{q}\n\nDo not answer the question. Locate each object named in the question. "
       "Output one bounding box per object in JSON: [{{\"bbox_2d\": [x1, y1, x2, y2], \"label\": \"...\"}}]")


def load():
    return bench.load_dir(a.data, a.n) if a.data else bench.load(a.bench, a.n)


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


def nms(bs, thr=0.6):
    keep = []
    for b in sorted(bs, key=lambda b: (b[2] - b[0]) * (b[3] - b[1])):
        if all(not ((ix := max(0, min(b[2], k[2]) - max(b[0], k[0]))) * (iy := max(0, min(b[3], k[3]) - max(b[1], k[1]))) >
                    thr * min((b[2] - b[0]) * (b[3] - b[1]), (k[2] - k[0]) * (k[3] - k[1]))) for k in keep):
            keep.append(b)
    return keep


def inst_boxes(text, W, H):
    """Every instance box of a grounding reply (0-1000 coordinates), overlapping duplicates merged, at most 60."""
    out = []
    for x1, y1, x2, y2 in [[float(v) for v in m] for m in
                           re.findall(r"(-?\d+\.?\d*)\s*,\s*(-?\d+\.?\d*)\s*,\s*(-?\d+\.?\d*)\s*,\s*(-?\d+\.?\d*)", text)]:
        b = [max(0, min(x1, x2) / 1000 * W), max(0, min(y1, y2) / 1000 * H), min(W, max(x1, x2) / 1000 * W), min(H, max(y1, y2) / 1000 * H)]
        if b[2] - b[0] >= 2 and b[3] - b[1] >= 2:
            out.append(b)
    return nms(out)[:60]


def grid_view(img, g=3):
    """The director's view: a numbered 3 x 3 grid on top (never shown in the answer video)."""
    from PIL import ImageDraw, ImageFont
    f = img.copy()
    d, (W, H) = ImageDraw.Draw(f), f.size
    font = ImageFont.load_default(size=max(18, W // 18))
    for i in range(1, g):
        d.line((W * i / g, 0, W * i / g, H), fill=(255, 255, 0), width=max(2, W // 300))
        d.line((0, H * i / g, W, H * i / g), fill=(255, 255, 0), width=max(2, W // 300))
    for k in range(g * g):
        d.text((W * (k % g) / g + W // 60, H * (k // g) / g + H // 80), str(k + 1), fill=(255, 255, 0), font=font, stroke_width=3, stroke_fill=(0, 0, 0))
    return f


def cell_box(cell, W, H, g=3):
    x1, y1, x2, y2 = 0.0, 0.0, float(W), float(H)
    for c in cell.split("."):
        k = int(c) - 1
        w, h = (x2 - x1) / g, (y2 - y1) / g
        x1, y1 = x1 + w * (k % g), y1 + h * (k // g)
        x2, y2 = x1 + w, y1 + h
    return [x1, y1, x2, y2]


def parse_call(text):
    m = re.match(r'\s*(none|zoom|focus|count|tour|scan)\s*(?:\((.*)\))?', text)
    if not m:
        return "none", []
    return m.group(1), [x.strip().strip('"') for x in re.findall(r'"[^"]*"|[^,]+', m.group(2) or "") if x.strip()]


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


import fam  # noqa: E402
from vllm import LLM, SamplingParams  # noqa: E402
from vllm.sampling_params import StructuredOutputsParams  # noqa: E402

proc, LLM_KW, _, _ = fam.load(a.model)
llm = LLM(model=a.model, max_model_len=32768, limit_mm_per_prompt={"image": 48, "video": 1},
          gpu_memory_utilization=a.gpu_util, seed=0, **LLM_KW, **({"max_num_seqs": a.max_num_seqs} if a.max_num_seqs else {}))
_SP = {}


def sp_for(it):
    """Answer = one option letter, or a number for counting benchmarks (constrained decoding), so no arm loses points to
    replies that start explaining and get cut off (seen with several images in the prompt, 2B most)."""
    L = tuple(it.get("choices") or re.findall(r"^\(([A-K])\)", it["text"], re.M))
    if L not in _SP:
        _SP[L] = (SamplingParams(temperature=0.0, max_tokens=2, logprobs=20, structured_outputs=StructuredOutputsParams(choice=list(L))) if L else
                  SamplingParams(temperature=0.0, max_tokens=6, logprobs=1, structured_outputs=StructuredOutputsParams(regex=r"[0-9]{1,3}")))
    return _SP[L]


def prompt(n_img, n_vid, text):
    content = [{"type": "image"}] * n_img + [{"type": "video"}] * n_vid + [{"type": "text", "text": text}]
    return proc.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True)


STILL = ("still@", "stilln@", "imgx", "imgfull", "imgup")   # box-free still-image arms: the picture repeated as a video, or as several images


def req(arm, it, full, views, frames, desc=DESC, traj=None, dense=None):
    if arm in ("img+loupe", "loupe"):                    # the plan's loupe: a magnifier glides to each target (native pixels in the lens)
        fr = R.loupe_frames(it["_im"], it["_bx"], a.frame_px)
        vid = (np.stack([np.asarray(f) for f in fr]), vmeta(len(fr)))
        t = ("The video was made from one still photo: a round magnifier moves over the photo to the part(s) that matter for the "
             "question and shows them enlarged.\n")
        if arm == "loupe":
            return dict(prompt=prompt(0, 1, t + it["text"]), multi_modal_data={"video": [vid]}), len(fr)
        return dict(prompt=prompt(1, 1, "The image is the full photo. " + t + it["text"]), multi_modal_data={"image": [full], "video": [vid]}), len(fr)
    if arm in ("img+dir", "dir"):                        # director: the video its call asked for; no video -> the plain native image
        verb = it.get("_verb", "none")
        if not frames:
            return dict(prompt=prompt(1, 0, it["text"]), multi_modal_data={"image": [fit(it["_im"], a.native_px)]}), 0
        d_ = DESC_CNT if verb == "count" else DESC_SCAN if verb == "scan" else DESC
        vid = (np.stack([np.asarray(f) for f in frames]), vmeta(len(frames)))
        if arm == "dir":
            return dict(prompt=prompt(0, 1, d_["vid"] + it["text"]), multi_modal_data={"video": [vid]}), len(frames)
        return dict(prompt=prompt(1, 1, d_["img+vid"] + it["text"]), multi_modal_data={"image": [full], "video": [vid]}), len(frames)
    if arm.startswith(("still@", "stilln@")):           # the full image repeated T times as a video (no motion)
        T = int(arm.split("@")[1])
        return dict(prompt=prompt(0, 1, it["text"]), multi_modal_data={"video": [(np.stack([np.asarray(full)] * T), vmeta(T))]}), T
    if arm.startswith("imgup"):                          # the plain image resized to about 1 MP (imgupK: K MP), upsampled if smaller
        return dict(prompt=prompt(1, 0, it["text"]), multi_modal_data={"image": [full]}), 0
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
    if arm == "img+list":                                # the same detections as text instead of drawn marks: is rendering needed?
        W_, H_ = it["_im"].size
        bl = "\n".join(f"{i + 1}: [{', '.join(str(round(v / s_ * 1000)) for v, s_ in zip(b, (W_, H_, W_, H_)))}]" for i, b in enumerate(it["_bx"]))
        return dict(prompt=prompt(1, 0, f"Objects that may need counting, found by a detector (x1, y1, x2, y2; 0-1000):\n{bl or 'none'}\n" + it["text"]), multi_modal_data={"image": [full]}), 0
    if arm in ("img+erase", "img+erand"):                # counterfactual: the photo with the regions blurred away, plain question
        from PIL import ImageFilter                      # (erand: equally large regions elsewhere, not touching the real ones, as control)
        er, (W_, H_), (fw_, fh_) = full.copy(), it["_im"].size, full.size
        bx_ = it["_bx"]
        if arm == "img+erand":
            rg_, bx_ = random.Random("er" + str(it["qid"])), []
            for b in it["_bx"]:
                w_, h_ = b[2] - b[0], b[3] - b[1]
                best_ = None
                for _ in range(200):                     # the try with the least overlap (none, unless the regions fill the photo)
                    x_, y_ = rg_.uniform(0, max(0, W_ - w_)), rg_.uniform(0, max(0, H_ - h_))
                    ov_ = sum(max(0, min(x_ + w_ * 1.1, c[2] * 1.0) - max(x_ - w_ * .1, c[0])) * max(0, min(y_ + h_ * 1.1, c[3]) - max(y_ - h_ * .1, c[1])) for c in it["_bx"])
                    if best_ is None or ov_ < best_[0]:
                        best_ = (ov_, [x_, y_, x_ + w_, y_ + h_])
                    if ov_ == 0:
                        break
                bx_.append(best_[1])
        for b in bx_:
            mx_, my_ = 0.1 * (b[2] - b[0]), 0.1 * (b[3] - b[1])
            r_ = [int(max(0, (b[0] - mx_) / W_ * fw_)), int(max(0, (b[1] - my_) / H_ * fh_)), int(min(fw_, (b[2] + mx_) / W_ * fw_ + 1)), int(min(fh_, (b[3] + my_) / H_ * fh_ + 1))]
            pt_ = er.crop(r_)                             # shrink to a few pixels and back: nothing readable is left, the average colour stays
            er.paste(pt_.resize((2, 2), Image.BOX).resize(pt_.size, Image.BICUBIC).filter(ImageFilter.GaussianBlur(3)), r_[:2])
        return dict(prompt=prompt(1, 0, it["text"]), multi_modal_data={"image": [er]}), 0
    if arm in ("img+tell", "img+mark"):                  # the same regions written as text, or outlined in the photo: no close-up in either
        W_, H_ = it["_im"].size
        if arm == "img+tell":
            bl = ", ".join(f"[{', '.join(str(round(v / s_ * 1000)) for v, s_ in zip(b, (W_, H_, W_, H_)))}]" for b in it["_bx"])
            return dict(prompt=prompt(1, 0, f"The part(s) of the photo that matter for the question are at {bl} (x1, y1, x2, y2; 0-1000). Look there.\n" + it["text"]), multi_modal_data={"image": [full]}), 0
        from PIL import ImageDraw
        mk, (fw_, fh_) = full.copy(), full.size
        d_, lw_ = ImageDraw.Draw(mk), max(2, fw_ // 350)
        for b in it["_bx"]:                              # a little outside the region, so that the line hides nothing
            d_.rectangle([max(0, b[0] / W_ * fw_ - 2 * lw_), max(0, b[1] / H_ * fh_ - 2 * lw_), min(fw_ - 1, b[2] / W_ * fw_ + 2 * lw_), min(fh_ - 1, b[3] / H_ * fh_ + 2 * lw_)], outline=(255, 230, 0), width=lw_)
        return dict(prompt=prompt(1, 0, "The part(s) of the photo that matter for the question are outlined in yellow. Look there.\n" + it["text"]), multi_modal_data={"image": [mk]}), 0
    if arm == "hold":                                    # img+hold without the photo
        fr = [frames[-1]] * len(frames)
        return dict(prompt=prompt(0, 1, desc["img+hold"].split("The image is the photo. ")[-1] + it["text"]), multi_modal_data={"video": [(np.stack([np.asarray(f) for f in fr]), vmeta(len(fr)))]}), len(fr)
    if arm == "img+keyst":                               # img+keys with the timestamp text the video pathway writes before each frame pair
        keys = frames[1::2]
        body = [x for i in range(len(keys)) for x in ({"type": "text", "text": f"<{(4 * i + 1) / 4:.1f} seconds>"}, {"type": "image"})]
        pr = proc.apply_chat_template([{"role": "user", "content": [{"type": "image"}] + body + [{"type": "text", "text": desc["img+keys"] + it["text"]}]}],
                                      tokenize=False, add_generation_prompt=True)
        return dict(prompt=pr, multi_modal_data={"image": [full] + keys}), len(keys)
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
    if arm == "img+hold":                                # the last frame only, held for the whole video (same tokens, no motion)
        fr = [frames[-1]] * len(frames)
    if arm == "img+shuf":
        fr = frames[:]
        random.Random(int(it["qid"])).shuffle(fr)
    vid = (np.stack([np.asarray(f) for f in fr]), vmeta(len(fr)))
    if arm == "vid":
        return dict(prompt=prompt(0, 1, t), multi_modal_data={"video": [vid]}), len(fr)
    return dict(prompt=prompt(1, 1, t), multi_modal_data={"image": [full], "video": [vid]}), len(fr)


items = load()
BF = {kv.split("=")[0]: json.load(open(kv.split("=")[1]))["res"] for kv in a.boxes_file.split(",") if kv}
CK = ckpt.Ckpt(f"{a.out}/{tag}", {k: v for k, v in vars(a).items() if k not in ("gpu_util", "max_num_seqs", "chunk", "dump") and (k, v) not in (("max_up", 2.0), ("max_boxes", 2), ("orders", 1))})
rows, t0, dumped = CK.rows, time.time(), 0
todo = [it for it in items if it["qid"] not in CK.done]
for c0 in range(0, len(todo), a.chunk):
    chunk = todo[c0:c0 + a.chunk]
    new = []
    imgs = [Image.open(it["path"]).convert("RGB") for it in chunk]
    fulls = [fit(im, a.full_px) for im in imgs]
    boxes, locs = {}, {}
    if "gt" in SRCS:
        for it in chunk:
            boxes[(it["qid"], "gt")] = (it["gt"], True)
    for name, bf in BF.items():
        for it in chunk:
            cnt_ = name.startswith("cnt") or bf[it["qid"]].get("mode") == "count"
            boxes[(it["qid"], name)] = (bf[it["qid"]]["boxes"][:None if cnt_ else a.max_boxes], True)
    for dsrc in [x for x in ("director", "directorw") if x in SRCS]:   # one tool call on a gridded view (directorw: word targets only)
        menu, gram = (MENU, DGRAMMAR) if dsrc == "director" else (MENU_W, DGRAMMAR_W)
        dr = [dict(prompt=prompt(1, 0, menu + "\n\nQuestion: " + it["text"].split("\n")[0]),
                   multi_modal_data={"image": [grid_view(f) if dsrc == "director" else f]}) for it, f in zip(chunk, fulls)]
        calls = [o.outputs[0].text.strip() for o in llm.generate(
            dr, SamplingParams(temperature=0.0, max_tokens=40, structured_outputs=StructuredOutputsParams(regex=gram)), use_tqdm=False)]
        gjobs = []
        for it, im, c in zip(chunk, imgs, calls):
            verb, args = parse_call(c)
            for t in args:
                if verb != "scan" and not re.fullmatch(r"[1-9](\.[1-9])?", t):
                    gjobs.append((it, im, t, verb))
        gl = [dict(prompt=prompt(1, 0, f'Locate {"every" if v == "count" else "the"} {t} in the image. Output {"one bounding box per instance" if v == "count" else "its bounding box"} in JSON: [{{"bbox_2d": [x1, y1, x2, y2], "label": "{t}"}}]'),
                   multi_modal_data={"image": [fit(im, a.native_px)]}) for it, im, t, v in gjobs]
        got = {}
        for (it, im, t, v), o in zip(gjobs, llm.generate(gl, SamplingParams(temperature=0.0, max_tokens=1500), use_tqdm=False)):
            got[(it["qid"], t)] = inst_boxes(o.outputs[0].text, *im.size)
        for it, im, c in zip(chunk, imgs, calls):
            verb, args = parse_call(c)
            W, H = im.size
            res_ = []
            for t in args:
                if verb == "scan":
                    continue
                if re.fullmatch(r"[1-9](\.[1-9])?", t):
                    res_.append([cell_box(t, W, H)])
                else:
                    bs = got.get((it["qid"], t), [])
                    res_.append(bs if verb == "count" else bs[:1])
            boxes[(it["qid"], dsrc)] = (dict(call=c, verb=verb, args=args, boxes=res_), True)
            locs[it["qid"]] = c
    if "inst" in SRCS:                       # every instance to count, from the native-resolution image
        lr = [dict(prompt=prompt(1, 0, INST.format(q=it["q"])),          # small images upsampled to about 1 MP, large ones capped at 4 MP
                   multi_modal_data={"image": [im.resize(R.frame_size(*im.size, min(max(im.size[0] * im.size[1], a.full_px), a.native_px)), Image.LANCZOS)]})
              for it, im in zip(chunk, imgs)]
        for it, im, o in zip(chunk, imgs, llm.generate(lr, SamplingParams(temperature=0.0, max_tokens=1500), use_tqdm=False)):
            bx = inst_boxes(o.outputs[0].text, *im.size)
            boxes[(it["qid"], "inst")] = (bx, bool(bx))
            locs[it["qid"]] = o.outputs[0].text
    if "pred" in SRCS:
        lr = [dict(prompt=prompt(1, 0, LOC.format(q=it["q"])), multi_modal_data={"image": [f]}) for it, f in zip(chunk, fulls)]
        for it, im, o in zip(chunk, imgs, llm.generate(lr, SPL, use_tqdm=False)):
            boxes[(it["qid"], "pred")] = pred_boxes(o.outputs[0].text, *im.size)
            locs[it["qid"]] = o.outputs[0].text
    it_letters = {it["qid"]: list(it.get("choices") or re.findall(r"^\(([A-K])\)", it["text"], re.M)) for it in chunk}
    reqs, meta, sps = [], [], []
    for it, im, full in zip(chunk, imgs, fulls):
        s0 = len(meta)
        for arm in [x for x in ARMS if x in ("img", "img4") or x.startswith(STILL)]:
            if True:
                src_im = im.resize(R.frame_size(*im.size, int(arm[5:] or 1) * 1024 * 1024), Image.LANCZOS) if arm.startswith("imgup") else fit(im, a.full16_px) if arm == "imgfull" else fit(im, a.native_px) if arm == "img4" or arm.startswith("stilln@") else full
                r, nf = req(arm, it, src_im, [], [])
                reqs.append(r)
                sps.append(sp_for(it))
                meta.append(dict(arm=arm, src="none", nf=nf))
        for src in SRCS if any(not (x in ("img", "img4") or x.startswith(STILL)) for x in ARMS) else []:   # no box arms: skip rendering
            mag = None
            if src.startswith("snake"):   # box-free snake scan; arms reuse their names (img+crop = the scan views as images)
                frames, pos, mag = R.snake(im, a.frame_px, a.snake_mag, a.snake_overlap, a.snake_max_pos, hold=int(src[-1]))
                views = [R.cam_crop(im, c, frames[0].size) for c in pos]
                bx, ok = [[cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2] for cx, cy, w, h in pos], True
            elif src in ("director", "directorw"):
                D_, ok = boxes[(it["qid"], src)]
                verb, tb = D_["verb"], [b for bs in D_["boxes"] for b in bs]
                it["_verb"] = verb
                bx = tb if tb else []
                if verb == "none" or (verb != "scan" and not tb):
                    frames, views = [], []
                elif verb == "count":
                    frames = R.count_frames(im, tb)
                    views = [frames[-1]]
                elif verb == "scan":
                    frames = R.snake(im, a.frame_px, 1.0, 0.2, 30, hold=2)[0]
                    views = [frames[-1]]
                else:
                    tgt = [bs[0] for bs in D_["boxes"] if bs][:2]
                    frames = R.render(im, R.zoom_script(tgt), a.frame_px, max_frames=a.max_frames)
                    views = [R.final_view(im, b, a.frame_px) for b in tgt]
            elif src == "inst" or src.startswith("cnt") or (src in BF and BF[src][it["qid"]].get("mode") == "count"):   # cnt*: instances from a --boxes_file (merge_count.py)
                bx, ok = boxes[(it["qid"], src)]
                frames = R.count_frames(im, bx)
                views = [frames[-1]]                  # the numbered image (the video's last frame)
            else:
                bx, ok = boxes[(it["qid"], src)]
                views = [R.final_view(im, b, a.frame_px, max_up=a.max_up) for b in bx]
                frames = R.render(im, R.zoom_script(bx), a.frame_px, max_frames=a.max_frames, max_up=a.max_up)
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
                if arm.startswith("img16+"):           # same arm with the full image enlarged to 16 MP
                    big = im.resize(R.frame_size(*im.size, 16 * 1024 * 1024), Image.LANCZOS)
                    r, nf = req(arm.replace("img16+", "img+"), it, big, views, frames, DESC, traj, dense)
                elif arm.startswith("img4+"):            # same arm with the full image at native resolution (<= 4 MP) instead of 1 MP
                    r, nf = req(arm.replace("img4+", "img+"), it, fit(im, a.native_px), views, frames, DESC_CNT if src in BF and BF[src][it["qid"]].get("mode") == "count" else DESC, traj, dense)
                else:
                    r, nf = req(arm, it, full, views, frames, DESC_SCAN if src.startswith("snake") else DESC_CNT if src == "inst" or src.startswith("cnt") or (src in BF and BF[src][it["qid"]].get("mode") == "count") else DESC, traj, dense)
                reqs.append(r)
                sps.append(sp_for(it))
                meta.append(dict(arm=arm, src=src, nf=nf, box_ok=ok, hit=hit(it["gt"], bx) if src == "pred" or src in BF else None, loc=locs.get(it["qid"]),
                                 mag=None if mag is None else round(mag, 3), nviews=len(bx),
                                 boxes=[[round(v) for v in b] for b in bx]))
        it.pop("_im", None)                     # do not keep this question's image past its requests
        it.pop("_verb", None)
        it.pop("_bx", None)
        for m in meta[s0:]:
            m.update(qid=it["qid"], cat=it["cat"], label=it["label"])
    if a.cot:
        for r in reqs:
            r["prompt"], k = re.subn(r"Answer with (the option's letter from the given choices directly|a single number)\.", "Think step by step, then give the answer.", r["prompt"])
            assert k == 1, r["prompt"][-300:]
        th = llm.generate(reqs, SamplingParams(temperature=0.0, max_tokens=a.cot), use_tqdm=False)
        for r, m, o in zip(reqs, meta, th):
            m["think"] = o.outputs[0].text
            r["prompt"] += o.outputs[0].text.rstrip() + "\n\nFinal answer: "
    for m, o in zip(meta, llm.generate(reqs, sps, use_tqdm=False)):
        p = o.outputs[0].text.strip() or letter(o.outputs[0].text)
        lps = o.outputs[0].logprobs or []         # probability of the chosen answer's first token (raw model distribution)
        conf = math.exp(next(iter(lps[0].values())).logprob) if lps and lps[0] else None
        if lps and lps[0] and o.outputs[0].token_ids:
            t0_ = o.outputs[0].token_ids[0]
            conf = math.exp(lps[0][t0_].logprob) if t0_ in lps[0] else conf
        Ls = it_letters[m["qid"]]
        if Ls and lps:                            # probability of every option letter (raw distribution, top 20 tokens), for fusing answers
            m["dist"] = {x: round(sum(math.exp(v.logprob) for v in lps[0].values() if (v.decoded_token or "").strip() == x), 5) for x in Ls}
        m.update(out=o.outputs[0].text, pred=p, correct=int(p == m["label"]), ptok=len(o.prompt_token_ids), conf=conf)
        new.append(m)
    if a.orders > 1:                                     # every arm again with the options in other orders; the first order is kept as "pred1"
        import orders
        ex = [orders.expand(r["prompt"], a.orders) for r in reqs]
        fl = [(j, p, mp) for j, e in enumerate(ex) for p, mp in e if mp]
        oo = llm.generate([dict(reqs[j], prompt=p) for j, p, _ in fl], [orders.sp(mp) for _, _, mp in fl], use_tqdm=False)
        by_ = {}
        for (j, _, mp), o in zip(fl, oo):
            by_.setdefault(j, []).append((o, mp))
        for j, v in by_.items():
            m = new[j]
            p, c, ds = orders.combine([o for o, _ in v], [mp for _, mp in v])
            m.update(pred1=m["pred"], correct1=m["correct"], conf1=m["conf"], pred=p, conf=c, dist=ds, correct=int(p == m["label"]), norders=len(v))
    CK.add(new, [it["qid"] for it in chunk])
    print(f"[{time.time() - t0:.0f}s] {len(CK.done)}/{len(items)} questions, {len(rows)} answers", flush=True)

with open(f"{a.out}/{tag}.jsonl", "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
CK.finish()


def mcnemar(x, y):  # exact two-sided p on discordant pairs
    b = sum(1 for i, j in zip(x, y) if i and not j)
    c = sum(1 for i, j in zip(x, y) if j and not i)
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n)


by = {}
for r in rows:
    by.setdefault((r["arm"], r["src"]), {})[r["qid"]] = r
qids = [it["qid"] for it in items]
base = by.get(("img", "none"))
lines = [f"# {a.model}  V*Bench n={len(items)}  frame_px={a.frame_px} full_px={a.full_px} max_frames={a.max_frames}",
         f"{'arm':10s} {'box':5s} {'all':>6s} {'attr':>6s} {'pos':>6s} {'tokens':>7s} {'frames':>6s} {'d_img':>6s} {'p_img':>6s} {'d_crop':>6s} {'p_crop':>6s}"]
for (arm, src), d in sorted(by.items(), key=lambda kv: (kv[0][1] != "none", kv[0][1], ARMS.index(kv[0][0]))):
    x = [d[q]["correct"] for q in qids]
    acc = 100 * np.mean(x)
    att = 100 * np.mean([d[q]["correct"] for q in qids if d[q]["cat"] == "direct_attributes"])
    pos = 100 * np.mean([d[q]["correct"] for q in qids if d[q]["cat"] == "relative_position"])
    xb = [base[q]["correct"] for q in qids] if base else x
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
