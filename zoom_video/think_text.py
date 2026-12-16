"""Literal reasoning of the model for a few questions (same prompts and settings as pf.py --think 256), for the page."""
import json
import os
import re
import sys

os.environ.setdefault("HF_HOME", "/work3/monka/.CACHE")
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

import numpy as np  # noqa: E402
from vllm import LLM, SamplingParams  # noqa: E402

import bench  # noqa: E402
import fam  # noqa: E402
import render as R  # noqa: E402
import route  # noqa: E402

M = "Qwen/Qwen3-VL-8B-Instruct"
proc, KW, _, _ = fam.load(M)
llm = LLM(model=M, max_model_len=20480, limit_mm_per_prompt={"image": 1, "video": 1}, gpu_memory_utilization=.42, max_num_seqs=4, seed=0, **KW)
chat = lambda p: proc.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)  # noqa: E731
BOTH = "The image is the full photo. The video was made from the same photo: the camera starts on the whole photo and zooms in on the part(s) that matter for the question.\n"
END = re.compile(r"Answer with the option's letter from the given choices directly\.")
out = {}
for key in sys.argv[1:]:
    b, q = key.split("/")
    D, box, _, _ = route.load(b)
    it = {i["qid"]: i for i in bench.load(b, 0)}[q]
    im = R.photo(it["path"])
    W, H = im.size
    ph = R.resized(im, R.frame_size(W, H, 4 * 1024 * 1024)) if W * H > 4 * 1024 * 1024 else im
    fr = R.render(im, R.zoom_script(box[q][:2]), 1024 * 1024, max_frames=8, max_up=4.0)
    n = len(fr)
    v = (np.stack([np.asarray(f) for f in fr]), {"fps": 2.0, "duration": n / 2.0, "total_num_frames": n, "frames_indices": list(range(n)), "video_backend": "opencv", "do_sample_frames": False})
    t = END.sub("Think step by step in a few sentences, then give the answer.", it["text"])
    r = [dict(prompt=chat([{"type": "image"}, {"type": "text", "text": t}]), multi_modal_data={"image": [ph]}), dict(prompt=chat([{"type": "image"}, {"type": "video"}, {"type": "text", "text": BOTH + t}]), multi_modal_data={"image": [ph], "video": [v]})]
    o = llm.generate(r, SamplingParams(temperature=0.0, max_tokens=256), use_tqdm=False)
    row = next(json.loads(x) for x in open(f"results/Qwen3-VL-8B-Instruct_pf_{b}_think.jsonl") if f'"qid": "{q}"' in x and '"reply"' in x)
    out[key] = dict(photo=o[0].outputs[0].text, film=o[1].outputs[0].text, reply=row["reply"], box=box[q], pred={k: D[k][q]["pred"] for k in D}, dist={k: D[k][q]["dist"] for k in D})
json.dump(out, open("results/think_text.json", "w"), indent=1)
print("done")
