"""Counting benchmarks -> benchdata/<name>/items.jsonl.
pixmocount  PixMo-Count val + test: labels from allenai/pixmo-count, images from kcz358/pixmo-count, joined on the published image sha256.
            The mirror re-encoded its JPEGs, so no file matches its sha256 byte for byte; 20 random images were checked by eye against
            their labels (all correct). 11 of 1080 questions have no image in the mirror.
countqa     CountQA test (Jayant-Sravan/CountQA): every (image, question) pair; answers are integers."""
import hashlib
import io
import json
import os

from datasets import Image as HImage
from datasets import load_dataset
from PIL import Image, ImageOps

B = "/work3/monka/Hackt/benchdata"
Image.MAX_IMAGE_PIXELS = None


def save(raw, path):
    """Stored upright: EXIF rotation is applied once here so boxes and pixels always agree."""
    im = Image.open(io.BytesIO(raw))
    up = ImageOps.exif_transpose(im).convert("RGB")
    if up.size != im.size or im.format != "JPEG" or im.getexif().get(274, 1) != 1:
        up.save(path, quality=95)
    else:
        open(path, "wb").write(raw)
    return list(up.size)


os.makedirs(f"{B}/pixmocount/img", exist_ok=True)
src, bad = {}, 0
for sp in ("validation", "test"):
    for r in load_dataset("kcz358/pixmo-count", split=sp).cast_column("image", HImage(decode=False)):
        raw = r["image"]["bytes"]
        src[r["id"]] = raw
        bad += hashlib.sha256(raw).hexdigest() != r["id"]
n = miss = 0
with open(f"{B}/pixmocount/items.jsonl", "w") as f:
    for sp in ("validation", "test"):
        for i, r in enumerate(load_dataset("allenai/pixmo-count", split=sp)):
            if r["image_sha256"] not in src:
                miss += 1
                continue
            p = f"{B}/pixmocount/img/{sp}_{i}.jpg"
            q = f"How many {r['label']} are there in the image?"
            f.write(json.dumps(dict(qid=f"{sp}_{i}", path=p, size=save(src[r["image_sha256"]], p), q=q, text=q + "\nAnswer with a single number.",
                                    label=str(int(r["count"])), cat=sp, gt=[], choices=None)) + "\n")
            n += 1
print("pixmocount", n, "items; missing", miss, "; bytes not matching their sha256", bad)

os.makedirs(f"{B}/countqa/img", exist_ok=True)
n = skip = 0
with open(f"{B}/countqa/items.jsonl", "w") as f:
    for i, r in enumerate(load_dataset("Jayant-Sravan/CountQA", split="test").cast_column("image", HImage(decode=False))):
        p = f"{B}/countqa/img/{i}.jpg"
        size = save(r["image"]["bytes"], p)
        for j, (q, ans) in enumerate(zip(r["questions"], r["answers"])):
            if not str(ans).strip().isdigit():
                skip += 1
                continue
            f.write(json.dumps(dict(qid=f"{i}_{j}", path=p, size=size, q=q, text=q + "\nAnswer with a single number.", label=str(int(ans)),
                                    cat=str(r["categories"][0] if r["categories"] else ""), gt=[], choices=None)) + "\n")
            n += 1
print("countqa", n, "items; non-integer answers skipped", skip)
