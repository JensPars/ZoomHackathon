"""Camera tools: zoom / tour videos cropped from the ORIGINAL image (port of render.py from the sprint plan,
token side = 32 px for Qwen3-VL: patch 16 x spatial merge 2)."""
import math
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import random

from PIL import Image

_POOL = ThreadPoolExecutor(4)                           # resizing releases the GIL: frames of one film are made in parallel


def frame_size(W, H, pixels=512 * 512, mult=32):
    # frame aspect = image aspect, area ~ pixels, sides a multiple of mult
    s = math.sqrt(pixels / (W * H))
    return max(mult, round(W * s / mult) * mult), max(mult, round(H * s / mult) * mult)


def clamp(c, W, H):
    cx, cy, w, h = c
    return min(max(cx, w / 2), W - w / 2), min(max(cy, h / 2), H - h / 2), w, h


def to_cam(box, W, H, ar, margin, floor):
    # xyxy -> camera (cx, cy, w, h): frame aspect, context margin, upsampling floor, inside image
    x1, y1, x2, y2 = box
    w = max((x2 - x1) * margin, (y2 - y1) * margin * ar, floor)
    w = min(w, W, H * ar)
    return clamp(((x1 + x2) / 2, (y1 + y2) / 2, w, w / ar), W, H)


def interp(a, b, s):
    r = b[2] / a[2]
    k = r ** s                                        # geometric zoom: same ratio every frame
    t = s if abs(r - 1) < 1e-6 else (1 - k) / (1 - r)  # pan progress tied to zoom progress
    return a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]), a[2] * k, a[3] * k


def ease(t):
    return t * t * (3 - 2 * t)


def cam_crop(img, cam, size):
    cx, cy, w, h = cam
    x1, y1 = cx - w / 2, cy - h / 2
    return img.crop((round(x1), round(y1), round(x1 + w), round(y1 + h))).resize(size, Image.LANCZOS)


def final_view(img, box, pixels=512 * 512, max_up=2.0, margin=1.6):
    """The crop a zoom ends on (= the zoomed-in image arm), same size as the video frames."""
    W, H = img.size
    fw, fh = frame_size(W, H, pixels)
    return cam_crop(img, to_cam(box, W, H, fw / fh, margin, fw / max_up), (fw, fh))


def render(img, script, pixels=512 * 512, max_frames=16, **kw):
    """script: [{"box": None or [x1, y1, x2, y2] in pixels, "hold": int}, ...]
    push-in = [full, target]; tour = [full, A, union, B]. Returns equal-size PIL frames (even count)."""
    fw, fh = frame_size(*img.size, pixels)
    img.load()
    return list(_POOL.map(lambda c: cam_crop(img, c, (fw, fh)), cam_path(img, script, pixels, max_frames=max_frames, **kw)))


@lru_cache(4)
def _open(key):
    im = Image.open(_FILE[key]).convert("RGB")
    im.path = key
    return im


_FILE = {}


def photo(path):
    """The photo at `path`. Copies with the same contents (HR-Bench stores one per question) give the same object."""
    with open(path, "rb") as f:
        key = hashlib.md5(f.read()).hexdigest()
    _FILE.setdefault(key, path)
    return _open(key)


@lru_cache(64)
def _film(path, script, pixels, max_frames, kw):
    return render(_open(path), json.loads(script), pixels, max_frames, **dict(kw))


def render_cached(img, script, pixels, max_frames, **kw):
    """render() for an image from photo(): the same film is made once. Do not draw on the returned frames."""
    return list(_film(img.path, json.dumps(script), pixels, max_frames, tuple(sorted(kw.items()))))


@lru_cache(16)
def _resized(path, size):
    return _open(path).resize(size, Image.LANCZOS)


def resized(img, size):
    return _resized(img.path, size) if hasattr(img, "path") else img.resize(size, Image.LANCZOS)


def cam_path(img, script, pixels=512 * 512, ratio=1.25, pan_step=0.25, max_up=2.0, margin=1.6, max_frames=16):
    """Per-frame camera views (cx, cy, w, h) in original-image pixels."""
    W, H = img.size
    fw, fh = frame_size(W, H, pixels)
    ar, floor = fw / fh, fw / max_up
    cams = [to_cam(k["box"], W, H, ar, margin, floor) if k["box"]
            else to_cam((0, 0, W, H), W, H, ar, 1.0, floor) for k in script]
    path = [cams[0]] * max(1, script[0].get("hold", 1))
    for a, b, key in zip(cams, cams[1:], script[1:]):
        zoom = abs(math.log(b[2] / a[2])) / math.log(ratio)
        pan = math.hypot(b[0] - a[0], b[1] - a[1]) / (pan_step * min(a[2], b[2]))
        n = max(2, math.ceil(max(zoom, pan)))
        path += [clamp(interp(a, b, ease(i / n)), W, H) for i in range(1, n + 1)]
        path += [b] * key.get("hold", 0)
    if max_frames and len(path) > max_frames:
        path = [path[round(i * (len(path) - 1) / (max_frames - 1))] for i in range(max_frames)]
    if len(path) % 2:
        path.append(path[-1])                         # Qwen-VL fuses frame pairs
    return path


def zoom_script(boxes):
    """1 box: push-in. 2 boxes: tour full -> A -> both -> B."""
    if len(boxes) == 1:
        return [{"box": None, "hold": 1}, {"box": boxes[0], "hold": 3}]
    a, b = boxes[:2]
    u = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
    return [{"box": None, "hold": 1}, {"box": a, "hold": 2}, {"box": u, "hold": 1}, {"box": b, "hold": 2}]


def snake_views(W, H, ar, vw, overlap=0.2):
    """Views (cx, cy, w, h) of width vw and aspect ar that cover the whole image with >= overlap between neighbours,
    in snake order: top row left -> right, next row right -> left, and so on."""
    vw = min(vw, W, H * ar)
    vh = vw / ar

    def centers(L, v):
        if L - v < 1:
            return [L / 2]
        n = math.ceil((L - v) / (v * (1 - overlap))) + 1
        return [v / 2 + (L - v) * i / (n - 1) for i in range(n)]
    xs, ys = centers(W, vw), centers(H, vh)
    return [(x, y, vw, vh) for r, y in enumerate(ys) for x in (xs if r % 2 == 0 else xs[::-1])]


def snake(img, pixels=512 * 512, mag=1.0, overlap=0.2, max_pos=30, hold=1, zoom_steps=3):
    """Snake scan at magnification mag (frame px per source px; 1.0 = native pixels). The view widens only when the image
    would need more than max_pos views. Starts on the full view and zooms into the first view in zoom_steps frames.
    hold=1: one frame per view (Qwen3-VL fuses each frame pair into one token group, so neighbours share tokens);
    hold=2: every view fills a whole frame pair. Returns frames, views, magnification used."""
    W, H = img.size
    fw, fh = frame_size(W, H, pixels)
    ar = fw / fh
    vw = fw / mag
    views = snake_views(W, H, ar, vw, overlap)
    while len(views) > max_pos:
        vw *= 1.05
        views = snake_views(W, H, ar, vw, overlap)
    full = to_cam((0, 0, W, H), W, H, ar, 1.0, 0)
    zoom = [clamp(interp(full, views[0], ease((i + 1) / (zoom_steps + 1))), W, H) for i in range(zoom_steps)]
    cams = [c for c in [full] + zoom + views for _ in range(hold)]
    if len(cams) % 2:
        cams.append(cams[-1])
    return [cam_crop(img, c, (fw, fh)) for c in cams], views, fw / views[0][2]


def traj_script(trace, final_boxes, W, H):
    """Camera keyframes along the search: full view, then for each object its search views (tile, refinement views) and
    its final box x 1.6 (the same final view as the zoom arms)."""
    keys = [{"box": None, "hold": 1}]
    for tr, b in zip(trace, final_boxes):
        for st in tr["steps"][1:]:
            keys.append({"box": st["view"], "hold": 0})
        cx, cy, w, h = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2, (b[2] - b[0]) * 1.6, (b[3] - b[1]) * 1.6
        keys.append({"box": [max(0, cx - w / 2), max(0, cy - h / 2), min(W, cx + w / 2), min(H, cy + h / 2)], "hold": 3})
    return keys


def nframes_video(dense, spec, qid):
    """spec = '<N>' (N frames evenly spaced along the fine path, in order), '<N>s' (same frames shuffled), '<N>p' (same frames,
    order of the fused frame pairs shuffled: order destroyed, each fused pair intact)."""
    n = int(spec.rstrip("sp"))
    fr = [dense[round(i * (len(dense) - 1) / (n - 1))] for i in range(n)]
    rng = random.Random(int(qid) * 1000 + n)
    if spec.endswith("s"):
        rng.shuffle(fr)
    elif spec.endswith("p"):
        pairs = [fr[i:i + 2] for i in range(0, n, 2)]
        rng.shuffle(pairs)
        fr = [f for pr in pairs for f in pr]
    return fr


def tour_script(boxes, style="tour", dwell=2):
    """Camera keyframes from the full view to the target(s). One target: push-in, holding `dwell` frames on it.
    Two targets: tour (A, both, B), direct (pan A to B), viafull (A, whole image, B); each target held `dwell` frames."""
    keys = [{"box": None, "hold": 1}]
    if len(boxes) == 1:
        return keys + [{"box": boxes[0], "hold": dwell}]
    a, b = boxes[:2]
    u = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
    mid = {"tour": [{"box": u, "hold": 0}], "direct": [], "viafull": [{"box": None, "hold": 0}]}[style]
    return keys + [{"box": a, "hold": dwell}] + mid + [{"box": b, "hold": dwell}]


def count_frames(img, boxes, pixels=512 * 512, max_frames=32, color=(247, 228, 99)):
    """The plan's count tool: the image, then each box outlined with a running number, one instance at a time (cumulative).
    Holds 2 frames per instance, fewer (several instances per frame) when that would exceed max_frames; even count."""
    from PIL import ImageDraw, ImageFont
    W, H = img.size
    fw, fh = frame_size(W, H, max(pixels, min(W * H, 1024 * 1024)))   # small images are upsampled so marks stay legible
    base = img.resize((fw, fh), Image.LANCZOS)
    sx, sy = fw / W, fh / H
    font = ImageFont.load_default(size=max(14, fw // 40))
    lw = max(2, fw // 300)
    n = len(boxes)
    per = max(1, -(-n * 2 // (max_frames - 4))) if n else 1   # instances revealed per step
    hold = 2 if n * 2 <= max_frames - 4 else 1
    frames, cur = [base, base], base.copy()
    d = ImageDraw.Draw(cur)
    for i, b in enumerate(boxes):
        r = (b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy)
        d.rectangle(r, outline=color, width=lw)
        d.text((r[0] + lw, max(0, r[1] - font.size - 2)), str(i + 1), fill=color, font=font, stroke_width=2, stroke_fill=(0, 0, 0))
        if (i + 1) % per == 0 or i == n - 1:
            frames += [cur.copy()] * hold
    frames += [cur.copy()] * 2
    frames = frames[:max_frames] if len(frames) > max_frames else frames
    if len(frames) % 2:
        frames.append(frames[-1])
    return frames


def loupe_frames(img, boxes, pixels=512 * 512, n=16, hold=3, r_frac=0.16, color=(247, 228, 99)):
    """The plan's loupe: a round magnifier moves over the downscaled image from its centre to each target and holds there.
    Inside the lens the original pixels are shown at native resolution (lens radius r_frac of the frame width)."""
    from PIL import ImageDraw
    W, H = img.size
    fw, fh = frame_size(W, H, pixels)
    s = fw / W
    base = img.resize((fw, fh), Image.LANCZOS)
    r = max(24, int(r_frac * fw))
    half = r                                      # half the lens covers r original pixels: native resolution inside the lens
    lens = Image.new("L", (2 * r, 2 * r))
    ImageDraw.Draw(lens).ellipse((0, 0, 2 * r - 1, 2 * r - 1), fill=255)
    pts = [(W / 2, H / 2)] + [((b[0] + b[2]) / 2, (b[1] + b[3]) / 2) for b in boxes[:2]]
    move = max(2, (n - hold * len(boxes[:2])) // max(1, len(boxes[:2])))
    path = []
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        path += [(x0 + (x1 - x0) * ease((i + 1) / move), y0 + (y1 - y0) * ease((i + 1) / move)) for i in range(move)]
        path += [(x1, y1)] * hold
    path = path[:n] if len(path) > n else path + [path[-1]] * (n - len(path))
    frames = []
    for x, y in path:
        crop = img.crop((round(x - half), round(y - half), round(x + half), round(y + half))).resize((2 * r, 2 * r), Image.LANCZOS)
        f = base.copy()
        cx, cy = int(x * s), int(y * s)
        f.paste(crop, (cx - r, cy - r), lens)
        ImageDraw.Draw(f).ellipse((cx - r, cy - r, cx + r, cy + r), outline=color, width=3)
        frames.append(f)
    if len(frames) % 2:
        frames.append(frames[-1])
    return frames
