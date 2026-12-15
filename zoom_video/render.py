"""Camera tools: zoom / tour videos cropped from the ORIGINAL image (port of render.py from the sprint plan,
token side = 32 px for Qwen3-VL: patch 16 x spatial merge 2)."""
import math
import random

from PIL import Image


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
    return [cam_crop(img, c, (fw, fh)) for c in cam_path(img, script, pixels, max_frames=max_frames, **kw)]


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
