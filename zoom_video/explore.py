"""Closed-loop camera exploration of a still image, answered through the video pathway (V* layout benchmarks).

A camera view is (cx, cy, w, h) in original-image pixels with the frame's aspect ratio. The camera starts on the whole
photo; every move appends --transit interpolated frames + --hold frames on the new view to one growing video. The answer
readout is always the same call: full image (1 MP) + the video so far -> probability of each option letter.

Modes (comma list, run in one process on the same questions):
  opt   confidence optimiser. Each step proposes candidate next views (zoom into the centre / a quadrant, pan, zoom out,
        and boxes the model grounded for the question), scores every candidate by the readout of the video extended with
        it, and moves to the best  score = confidence + beta * novelty.  confidence = 1 - entropy / log(n options);
        novelty = share of the candidate not yet seen at that zoom. Stops when max P >= --stop (after --min_steps) or
        after --steps moves.
  vla   the model is the controller. Each step it sees the full image, the video so far and the current view, and
        replies with JSON {notes, todo, action: move | zoom_out | answer, frame: full | current, x1, y1, x2, y2};
        the harness moves the camera and repeats. notes and todo are fed back as its memory and agenda.

Output: <out>/<model>_<bench>[_nN]_explore.jsonl, one row per (question, mode) with the full trace, plus rows in
vstar_zoom.py format (<...>_explore_rows.jsonl) for score_treebench.py.
usage: CUDA_VISIBLE_DEVICES=0 python explore.py --model Qwen/Qwen3-VL-8B-Instruct --data <bench> --out <dir> --modes opt,vla
"""
import argparse
import json
import math
import os
import re
import time

os.environ.setdefault("HF_HOME", "/work3/monka/.CACHE")
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

import render as R  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
ap.add_argument("--data", required=True, help="benchmark folder in V* layout (V* itself, or prep_treebench.py output)")
ap.add_argument("--out", required=True)
ap.add_argument("--modes", default="opt,vla")
ap.add_argument("--n", type=int, default=0, help="first n questions (0 = all)")
ap.add_argument("--steps", type=int, default=4, help="camera moves per question, at most")
ap.add_argument("--min_steps", type=int, default=1, help="opt: moves made before the confidence stop applies")
ap.add_argument("--stop", type=float, default=0.95, help="opt: stop when the top option's probability reaches this")
ap.add_argument("--beta", type=float, default=0.2, help="opt: weight of the novelty bonus")
ap.add_argument("--conf", default="ent", choices=["ent", "margin"], help="opt: 1 - normalised entropy, or top-1 minus top-2")
ap.add_argument("--zoom", type=float, default=2.0, help="opt: zoom factor of a zoom-in / zoom-out candidate")
ap.add_argument("--seeds", type=int, default=3, help="opt: model-grounded boxes offered as candidates")
ap.add_argument("--margin", type=float, default=1.6, help="context around a box the camera is pointed at")
ap.add_argument("--max_up", type=float, default=2.0, help="largest upsampling of a view")
ap.add_argument("--transit", type=int, default=2, help="frames between two views")
ap.add_argument("--hold", type=int, default=2, help="frames on each view (2 = one token group of its own)")
ap.add_argument("--full_px", type=int, default=1024 * 32 * 32)
ap.add_argument("--frame_px", type=int, default=512 * 512)
ap.add_argument("--chunk", type=int, default=32, help="questions explored together")
ap.add_argument("--req_chunk", type=int, default=96, help="requests built and sent per vLLM call (bounds CPU memory)")
ap.add_argument("--gpu_util", type=float, default=0.85)
ap.add_argument("--suffix", default="")
a = ap.parse_args()
MODES = a.modes.split(",")
os.makedirs(a.out, exist_ok=True)
tag = (f"{a.model.rstrip('/').split('/')[-1]}_{os.path.basename(a.data.rstrip('/'))}" + (f"_n{a.n}" if a.n else "") + a.suffix)
G = 16   # coverage grid
DESC = ("The image is the full photo. The video was made from the same photo: the camera starts on the whole photo, then "
        "moves and zooms to look at parts of it more closely.\n")
LOC = ("{q}\n\nDo not answer the question. Locate each object named in the question. "
       "Output one bounding box per object in JSON: [{{\"bbox_2d\": [x1, y1, x2, y2], \"label\": \"...\"}}]")
SCHEMA = {"type": "object",
          "properties": {"notes": {"type": "string"}, "todo": {"type": "string"},
                         "action": {"type": "string", "enum": ["move", "zoom_out", "answer"]},
                         "frame": {"type": "string", "enum": ["full", "current"]},
                         "x1": {"type": "integer"}, "y1": {"type": "integer"}, "x2": {"type": "integer"}, "y2": {"type": "integer"}},
          "required": ["notes", "todo", "action", "frame", "x1", "y1", "x2", "y2"]}


def load():
    out = []
    for line in open(f"{a.data}/test_questions.jsonl"):
        d = json.loads(line)
        ann = json.load(open(f"{a.data}/{d['image'].replace('.jpg', '.json')}"))
        out.append(dict(qid=d["question_id"], path=f"{a.data}/{d['image']}", text=d["text"],
                        q=d.get("question", d["text"].split("\n")[0]), label=d["label"], cat=d["category"],
                        gt=[[x, y, x + w, y + h] for x, y, w, h in ann["bbox"]],
                        letters=d.get("letters") or re.findall(r"^\(([A-K])\)", d["text"], re.M)))
    return out[:a.n] if a.n else out


# ---------------------------------------------------------------- camera
def xyxy(c):
    return [c[0] - c[2] / 2, c[1] - c[3] / 2, c[0] + c[2] / 2, c[1] + c[3] / 2]


def iou(b, g):
    ix, iy = max(0, min(b[2], g[2]) - max(b[0], g[0])), max(0, min(b[3], g[3]) - max(b[1], g[1]))
    inter = ix * iy
    return inter / max(1e-9, (b[2] - b[0]) * (b[3] - b[1]) + (g[2] - g[0]) * (g[3] - g[1]) - inter)


class Cam:
    """One question's camera: the stops visited, the video so far and what has been seen at which zoom."""

    def __init__(self, img):
        self.img, (self.W, self.H) = img, img.size
        self.fs = R.frame_size(self.W, self.H, a.frame_px)
        self.ar = self.fs[0] / self.fs[1]
        self.wmin = min(self.fs[0] / a.max_up, self.W, self.H * self.ar)
        self.full = R.to_cam((0, 0, self.W, self.H), self.W, self.H, self.ar, 1.0, 0)
        self.stops = [self.full]
        self.frames = [np.asarray(R.cam_crop(img, self.full, self.fs))] * a.hold
        self.seen = np.full((G, G), self.full[2])           # finest view width each grid cell has been shown at

    @property
    def cur(self):
        return self.stops[-1]

    def at(self, cx, cy, w):
        w = min(max(w, self.wmin), self.full[2])
        return R.clamp((cx, cy, w, w / self.ar), self.W, self.H)

    def to(self, box):
        return R.to_cam(box, self.W, self.H, self.ar, a.margin, self.wmin)

    def segment(self, c):
        """Frames of the move from the current view to c."""
        path = [R.clamp(R.interp(self.cur, c, R.ease(i / (a.transit + 1))), self.W, self.H) for i in range(1, a.transit + 1)]
        return [np.asarray(R.cam_crop(self.img, p, self.fs)) for p in path + [c] * a.hold]

    def cells(self, c):
        x1, y1, x2, y2 = xyxy(c)
        gx, gy = (np.arange(G) + 0.5) * self.W / G, (np.arange(G) + 0.5) * self.H / G
        return np.outer((gy >= y1) & (gy <= y2), (gx >= x1) & (gx <= x2))

    def novelty(self, c):
        m = self.cells(c)
        return float((self.seen[m] > 1.4 * c[2]).mean()) if m.any() else 0.0

    def move(self, c, seg=None):
        self.frames = self.frames + (seg or self.segment(c))
        self.seen[self.cells(c)] = np.minimum(self.seen[self.cells(c)], c[2])
        self.stops.append(c)

    def candidates(self, seeds):
        """[(kind, view)] reachable from the current view, without near-duplicates of views already visited."""
        cx, cy, w, h = self.cur
        out = [("seed", self.to(b)) for b in seeds]
        if w / a.zoom >= self.wmin * 0.999 or w > self.wmin * 1.2:
            w2 = w / a.zoom
            out += [("in", self.at(cx, cy, w2))] + [("in", self.at(cx + sx * w / 4, cy + sy * h / 4, w2)) for sy in (-1, 1) for sx in (-1, 1)]
        if w < self.full[2] * 0.99:
            out += [("pan", self.at(cx + sx * w / 2, cy + sy * h / 2, w)) for sx, sy in ((-1, 0), (1, 0), (0, -1), (0, 1))]
            out += [("out", self.at(cx, cy, w * a.zoom))]
        keep = []
        for k, c in out:
            if all(iou(xyxy(c), xyxy(o)) < 0.7 for o in self.stops + [x for _, x in keep]):
                keep.append((k, c))
        return keep

    def video(self, extra=None):
        fr = self.frames + (extra or [])
        fr = fr + fr[-1:] * (len(fr) % 2)                     # Qwen-VL fuses frame pairs
        return np.stack(fr), {"fps": 2.0, "duration": len(fr) / 2.0, "total_num_frames": len(fr), "frames_indices": list(range(len(fr))),
                              "video_backend": "opencv", "do_sample_frames": False}

    def view(self, c, px=1024 * 1024):
        """A view as a still image (for grounding in it): about px pixels, upsampling <= max_up."""
        s = min(math.sqrt(px / (c[2] * c[3])), a.max_up)
        return R.cam_crop(self.img, c, (max(64, round(c[2] * s / 32) * 32), max(64, round(c[3] * s / 32) * 32)))


# ---------------------------------------------------------------- model
from transformers import AutoProcessor  # noqa: E402
from vllm import LLM, SamplingParams  # noqa: E402
from vllm.sampling_params import StructuredOutputsParams  # noqa: E402

proc = AutoProcessor.from_pretrained(a.model)
ABS_COORDS = any(k in a.model for k in ("Qwen2.5-VL", "Qwen2-VL"))   # these ground in resized-image pixels, not 0-1000
if ABS_COORDS:
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize  # noqa: E402
    IP = proc.image_processor
    IP_MIN = getattr(IP, "min_pixels", None) or IP.size["shortest_edge"]
    IP_MAX = getattr(IP, "max_pixels", None) or IP.size["longest_edge"]
llm = LLM(model=a.model, max_model_len=32768, limit_mm_per_prompt={"image": 2, "video": 1}, gpu_memory_utilization=a.gpu_util, seed=0)
SP_READ = SamplingParams(temperature=0.0, max_tokens=1, logprobs=20)
SP_LOC = SamplingParams(temperature=0.0, max_tokens=160)
SP_ACT = SamplingParams(temperature=0.0, max_tokens=256, structured_outputs=StructuredOutputsParams(json=SCHEMA))
CALLS, TOK = {}, {}


def box_scale(im):
    """What box coordinates on image im are relative to: 0-1000 (Qwen3-VL) or the smart_resized pixels (Qwen2.5-VL)."""
    if not ABS_COORDS:
        return 1000.0, 1000.0
    Hr, Wr = smart_resize(im.size[1], im.size[0], factor=IP.patch_size * IP.merge_size, min_pixels=IP_MIN, max_pixels=IP_MAX)
    return float(Wr), float(Hr)


def prompt(kinds, text):
    return proc.apply_chat_template([{"role": "user", "content": [{"type": k} for k in kinds] + [{"type": "text", "text": text}]}],
                                    tokenize=False, add_generation_prompt=True)


def gen(jobs, make, sp, key):
    """Build and run requests a.req_chunk at a time (the videos never all sit in memory at once); outputs in job order."""
    for c in range(0, len(jobs), a.req_chunk):
        reqs = [make(*j) if isinstance(j, tuple) else make(j) for j in jobs[c:c + a.req_chunk]]
        outs = llm.generate(reqs, sp, use_tqdm=False)
        CALLS[key] = CALLS.get(key, 0) + len(reqs)
        TOK[key] = TOK.get(key, 0) + sum(len(o.prompt_token_ids) for o in outs)
        yield from outs


def read_req(it, full, cam, extra=None):
    """The answer readout: full image alone before any move (= the plain `img` arm), else full image + video so far."""
    if cam is None or (len(cam.stops) == 1 and not extra):
        return dict(prompt=prompt(["image"], it["text"]), multi_modal_data={"image": [full]})
    return dict(prompt=prompt(["image", "video"], DESC + it["text"]), multi_modal_data={"image": [full], "video": [cam.video(extra)]})


def probs(out, letters):
    """P(letter) from the first token's top-20 logprobs, renormalised over the options (uniform if none is in the top 20)."""
    p = dict.fromkeys(letters, 0.0)
    for lp in (out.outputs[0].logprobs or [{}])[0].values():
        t = (lp.decoded_token or "").strip().strip("(")
        if t in p:
            p[t] += math.exp(lp.logprob)
    s = sum(p.values())
    return {k: (v / s if s > 0 else 1 / len(p)) for k, v in p.items()}, s


def conf(p):
    v = sorted(p.values(), reverse=True)
    if a.conf == "margin" or len(v) < 2:
        return v[0] - (v[1] if len(v) > 1 else 0.0)
    return 1 + sum(x * math.log(x) for x in v if x > 0) / math.log(len(v))


def step_rec(c, p, mass, **kw):
    return dict(view=[round(v) for v in xyxy(c)], probs={k: round(v, 4) for k, v in p.items()}, mass=round(mass, 3),
                conf=round(conf(p), 4), pred=max(p, key=p.get), **kw)


def quads(text):
    return [[float(v) for v in m] for m in re.findall(r"(-?\d+\.?\d*)\s*,\s*(-?\d+\.?\d*)\s*,\s*(-?\d+\.?\d*)\s*,\s*(-?\d+\.?\d*)", text)]


def to_image(box, scale, region):
    """Box in a model's coordinates of an image showing region (xyxy, original pixels) -> original pixels, or None."""
    (sx, sy), (rx1, ry1, rx2, ry2) = scale, region
    x1, y1, x2, y2 = box
    b = [rx1 + min(x1, x2) / sx * (rx2 - rx1), ry1 + min(y1, y2) / sy * (ry2 - ry1), rx1 + max(x1, x2) / sx * (rx2 - rx1), ry1 + max(y1, y2) / sy * (ry2 - ry1)]
    b = [max(rx1, b[0]), max(ry1, b[1]), min(rx2, b[2]), min(ry2, b[3])]
    return b if b[2] - b[0] >= 2 and b[3] - b[1] >= 2 else None


# ---------------------------------------------------------------- mode 1: confidence optimiser
def run_opt(chunk, imgs, fulls, base):
    cams = [Cam(im) for im in imgs]
    seeds = []
    for it, im, f, o in zip(chunk, imgs, fulls, gen(list(zip(chunk, fulls)), lambda it, f: dict(prompt=prompt(["image"], LOC.format(q=it["q"])), multi_modal_data={"image": [f]}), SP_LOC, "opt_seed")):
        bs = [to_image(q, box_scale(f), (0, 0, *im.size)) for q in quads(o.outputs[0].text)]
        seeds.append([b for b in bs if b][:a.seeds])
    traces = [[step_rec(c.cur, p, m, kind="start")] for c, (p, m) in zip(cams, base)]
    state = [base[i][0] for i in range(len(chunk))]
    active = list(range(len(chunk)))
    for s in range(1, a.steps + 1):
        active = [i for i in active if s <= a.min_steps or max(state[i].values()) < a.stop]
        cands = {i: [(k, c, cams[i].segment(c)) for k, c in cams[i].candidates(seeds[i])] for i in active}
        active = [i for i in active if cands[i]]
        jobs = [(i, j) for i in active for j in range(len(cands[i]))]
        if not jobs:
            break
        best = {}
        for (i, j), o in zip(jobs, gen(jobs, lambda i, j: read_req(chunk[i], fulls[i], cams[i], cands[i][j][2]), SP_READ, "opt_read")):
            p, m = probs(o, chunk[i]["letters"])
            k, c, seg = cands[i][j]
            nov = cams[i].novelty(c)
            sc = conf(p) + a.beta * nov
            if i not in best or sc > best[i][0]:
                best[i] = (sc, j, p, m, nov)
        for i in active:
            sc, j, p, m, nov = best[i]
            k, c, seg = cands[i][j]
            cams[i].move(c, seg)
            state[i] = p
            traces[i].append(step_rec(c, p, m, kind=k, score=round(sc, 4), novelty=round(nov, 3), ncand=len(cands[i])))
    return cams, traces, [dict(seeds=[[round(v) for v in b] for b in sd]) for sd in seeds]


# ---------------------------------------------------------------- mode 2: the model moves the camera
def act_req(it, full, cam, s, notes, todo):
    question = it["text"].split("\nAnswer with")[0]
    unit = "pixels of that image" if ABS_COORDS else "0-1000 on each axis of that image"
    sx, sy = box_scale(full)
    seen = "; ".join("[" + ", ".join(str(round(v)) for v in (b[0] / cam.W * sx, b[1] / cam.H * sy, b[2] / cam.W * sx, b[3] / cam.H * sy)) + "]"
                     for b in map(xyxy, cam.stops[1:]))
    moved = len(cam.stops) > 1
    t = ("You control a camera over a high-resolution photo and must gather the visual evidence needed to answer a question about it.\n"
         "Image 1 is the full photo (small details are not readable in it)."
         + (" The video shows the camera's path so far. Image 2 is the camera's current view, a close-up of part of the photo.\n" if moved else "\n")
         + f"\nQuestion: {question}\n\nStep {s} of {a.steps}."
         + (f" Regions of image 1 already visited: {seen}." if seen else "")
         + (f"\nYour notes so far: {notes}" if notes else "") + (f"\nYour to-do list: {todo}" if todo else "")
         + "\n\nChoose the next camera action. Reply in JSON with these keys:\n"
           "notes: what you have learned so far that matters for the question, at most 30 words\n"
           "todo: what you still need to look at, including anything new you just noticed, at most 20 words (empty if nothing)\n"
           'action: "move" to point the camera at a region and see it enlarged, "zoom_out" to return to the whole photo, '
           '"answer" once you have seen enough to answer\n'
           f'frame: the image the box refers to, "full" (image 1){" or " + chr(34) + "current" + chr(34) + " (image 2)" if moved else ""}\n'
           f"x1, y1, x2, y2: for move, the box of the region to look at next ({unit}); 0 otherwise")
    if not moved:
        return dict(prompt=prompt(["image"], t), multi_modal_data={"image": [full]})
    return dict(prompt=prompt(["image", "video", "image"], t), multi_modal_data={"image": [full, cam.view(cam.cur)], "video": [cam.video()]})


def run_vla(chunk, imgs, fulls, base):
    cams = [Cam(im) for im in imgs]
    traces = [[step_rec(c.cur, p, m, kind="start")] for c, (p, m) in zip(cams, base)]
    notes, todo = [""] * len(chunk), [""] * len(chunk)
    active = list(range(len(chunk)))
    for s in range(1, a.steps + 1):
        nxt = []
        for i, o in zip(active, gen(active, lambda i: act_req(chunk[i], fulls[i], cams[i], s, notes[i], todo[i]), SP_ACT, "vla_act")):
            raw, c, cam = o.outputs[0].text, None, cams[i]
            try:
                d = json.loads(raw)
            except Exception:   # cut off by max_tokens: keep what can be read, default to answering
                m = re.search(r'"action"\s*:\s*"(\w+)"', raw)
                d = dict(action=m.group(1) if m else "answer", frame="full", **dict(zip(("x1", "y1", "x2", "y2"), (quads(raw) or [[0, 0, 0, 0]])[-1])))
            act = d.get("action", "answer")
            if act == "move":
                cur = d.get("frame") == "current" and len(cam.stops) > 1
                b = to_image([d.get(k, 0) for k in ("x1", "y1", "x2", "y2")], box_scale(cam.view(cam.cur) if cur else fulls[i]),
                             xyxy(cam.cur) if cur else (0, 0, cam.W, cam.H))
                c = cam.to(b) if b else None
                act = "move" if c else "answer"          # a box that cannot be parsed ends the search
            elif act == "zoom_out":
                c = cam.full
            notes[i], todo[i] = str(d.get("notes", ""))[:400] or notes[i], str(d.get("todo", ""))[:300]
            rec = dict(kind=act, frame=d.get("frame"), notes=notes[i], todo=todo[i], raw=raw if len(raw) < 1200 else raw[:1200])
            if c is None:
                traces[i].append(dict(rec, view=traces[i][-1]["view"]))
                continue
            cam.move(c)
            traces[i].append(dict(rec, view=[round(v) for v in xyxy(c)]))
            nxt.append(i)
        active = nxt
        if not active:
            break
    return cams, traces, [dict() for _ in chunk]


# ---------------------------------------------------------------- run
items = load()
RUN = dict(opt=run_opt, vla=run_vla)
rows, t0 = [], time.time()
for c0 in range(0, len(items), a.chunk):
    chunk = items[c0:c0 + a.chunk]
    imgs = [Image.open(it["path"]).convert("RGB") for it in chunk]
    fulls = [im.resize(R.frame_size(*im.size, min(a.full_px, im.size[0] * im.size[1])), Image.LANCZOS) for im in imgs]
    idx = list(range(len(chunk)))
    base = [probs(o, chunk[i]["letters"]) for i, o in zip(idx, gen(idx, lambda i: read_req(chunk[i], fulls[i], None), SP_READ, "base"))]
    for mode in MODES:
        cams, traces, extra = RUN[mode](chunk, imgs, fulls, base)
        final = [probs(o, chunk[i]["letters"]) for i, o in zip(idx, gen(idx, lambda i: read_req(chunk[i], fulls[i], cams[i]), SP_READ, mode + "_final"))]
        for i, it in enumerate(chunk):
            p, m = final[i] if len(cams[i].stops) > 1 else base[i]
            pred, bp = max(p, key=p.get), max(base[i][0], key=base[i][0].get)
            views = [xyxy(c) for c in cams[i].stops[1:]]
            hit = [any(v[0] <= (g[0] + g[2]) / 2 <= v[2] and v[1] <= (g[1] + g[3]) / 2 <= v[3] for v in views) for g in it["gt"]]
            rows.append(dict(qid=it["qid"], cat=it["cat"], label=it["label"], mode=mode, pred=pred, correct=int(pred == it["label"]),
                             base_pred=bp, base_correct=int(bp == it["label"]), probs={k: round(v, 4) for k, v in p.items()},
                             conf=round(conf(p), 4), base_conf=round(conf(base[i][0]), 4), mass=round(m, 3), moves=len(views),
                             frames=len(cams[i].frames), hit=hit, min_w=round(min(c[2] for c in cams[i].stops)), full_w=round(cams[i].full[2]),
                             trace=traces[i], **extra[i]))
    print(f"[{time.time() - t0:.0f}s] {c0 + len(chunk)}/{len(items)} questions  calls {dict(CALLS)}", flush=True)

with open(f"{a.out}/{tag}_explore.jsonl", "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
nq = len(items)
with open(f"{a.out}/{tag}_explore_rows.jsonl", "w") as f:   # vstar_zoom.py row format, for score_treebench.py
    for r in [r for r in rows if r["mode"] == MODES[0]]:
        f.write(json.dumps(dict(arm="img", src="none", qid=r["qid"], cat=r["cat"], label=r["label"], pred=r["base_pred"],
                                correct=r["base_correct"], ptok=TOK.get("base", 0) / nq)) + "\n")
    for r in rows:
        tk = sum(v for k, v in TOK.items() if k.startswith(r["mode"])) / nq
        f.write(json.dumps(dict(arm=r["mode"], src="none", qid=r["qid"], cat=r["cat"], label=r["label"], pred=r["pred"],
                                correct=r["correct"], ptok=tk)) + "\n")


def mcnemar(x, y):  # exact two-sided p on discordant pairs
    b = sum(1 for i, j in zip(x, y) if i and not j)
    c = sum(1 for i, j in zip(x, y) if j and not i)
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n)


lines = [f"# {a.model}  {os.path.basename(a.data.rstrip('/'))} n={nq}  steps<={a.steps} beta={a.beta} stop={a.stop} conf={a.conf} frame_px={a.frame_px}",
         f"{'mode':5s} {'acc':>6s} {'img':>6s} {'d_img':>6s} {'p':>6s} {'fixed':>5s} {'broke':>5s} {'conf':>5s} {'conf0':>5s} {'moves':>5s} {'gt_hit':>6s} {'calls/q':>7s} {'ptok/q':>7s}"]
for mode in MODES:
    rs = [r for r in rows if r["mode"] == mode]
    x, b = [r["correct"] for r in rs], [r["base_correct"] for r in rs]
    hit = [h for r in rs for h in r["hit"]]
    calls = sum(v for k, v in CALLS.items() if k.startswith(mode)) / nq
    tok = sum(v for k, v in TOK.items() if k.startswith(mode)) / nq
    lines.append(f"{mode:5s} {100 * np.mean(x):6.1f} {100 * np.mean(b):6.1f} {100 * (np.mean(x) - np.mean(b)):+6.1f} {mcnemar(x, b):6.3f} "
                 f"{sum(1 for i, j in zip(x, b) if i and not j):5d} {sum(1 for i, j in zip(x, b) if j and not i):5d} "
                 f"{np.mean([r['conf'] for r in rs]):5.2f} {np.mean([r['base_conf'] for r in rs]):5.2f} {np.mean([r['moves'] for r in rs]):5.2f} "
                 f"{100 * np.mean(hit) if hit else float('nan'):6.1f} {calls:7.1f} {tok:7.0f}")
    if mode == "opt":   # accuracy if the search had been cut after k moves (the readout of each chosen view is in the trace)
        acc = []
        for k in range(a.steps + 1):
            acc.append(100 * np.mean([r["trace"][min(k, len(r["trace"]) - 1)]["pred"] == r["label"] for r in rs]))
        lines.append("      opt accuracy after k moves: " + "  ".join(f"k={k} {v:.1f}" for k, v in enumerate(acc)))
    for cat in sorted({r["cat"] for r in rs}):
        cr = [r for r in rs if r["cat"] == cat]
        lines.append(f"      {cat:34s} n={len(cr):3d}  {mode} {100 * np.mean([r['correct'] for r in cr]):5.1f}  img {100 * np.mean([r['base_correct'] for r in cr]):5.1f}")
lines.append("gt_hit: annotated target centre inside a view the camera stopped on. fixed / broke: questions the exploration turned right / wrong.")
lines.append(f"wall time {time.time() - t0:.0f}s")
open(f"{a.out}/{tag}_explore_summary.txt", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
