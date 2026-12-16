"""Replay a few questions to keep the model's literal replies for the report (same prompts and settings as refine_loc.py: ask@4m, object names, locate)."""
import json
import math
import os
import re

os.environ.setdefault("HF_HOME", "/work3/monka/.CACHE")
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

from vllm import LLM, SamplingParams  # noqa: E402
from vllm.sampling_params import StructuredOutputsParams  # noqa: E402

import bench  # noqa: E402
import fam  # noqa: E402
import render as R  # noqa: E402

PICK = {"hrbench4k": ["180", "335", "140", "786", "563"], "vstar": ["118", "165", "116", "120", "156", "188", "146"], "zoombench": ["308", "65"]}
M = "Qwen/Qwen3-VL-8B-Instruct"
proc, KW, _, _ = fam.load(M)
llm = LLM(model=M, max_model_len=20480, limit_mm_per_prompt={"image": 1, "video": 0}, gpu_memory_utilization=float(os.environ.get("U", .45)), max_num_seqs=8, seed=0, **KW)
chat = lambda parts: proc.apply_chat_template([{"role": "user", "content": parts}], tokenize=False, add_generation_prompt=True)  # noqa: E731
out = {}
for b, ids in PICK.items():
    its = {i["qid"]: i for i in bench.load(b, 0)}
    old = {f: json.load(open("boxes/Qwen3-VL-8B-Instruct/" + (f"{b}/" if b != "vstar" else "") + f + ".json"))["res"] for f in ("ask_4m", "one_4m")}
    for q in ids:
        it, im = its[q], R.photo(its[q]["path"])
        ph = R.resized(im, R.frame_size(*im.size, 4 * 1024 * 1024))
        gen = lambda t, n, pic=True: llm.generate([dict(prompt=chat(([{"type": "image"}] if pic else []) + [{"type": "text", "text": t}]), **({"multi_modal_data": {"image": [ph]}} if pic else {}))], SamplingParams(temperature=0.0, max_tokens=n), use_tqdm=False)[0].outputs[0].text  # noqa: E731
        p1 = it["text"].rsplit("\n", 1)[0] + '\nAnswer the question, and give the bounding box of every image region you need to look at to be sure (one per object, at most 3), in JSON: {"answer": "<option letter or number>", "regions": [{"bbox_2d": [x1, y1, x2, y2], "label": "..."}]}'
        p2 = f"Question about an image: {it['q']}\nWhich objects must be found in the image to answer this question? Reply only with a JSON list of short object names, e.g. [\"red car\"] or [\"cup\", \"table\"]."
        e = dict(ask_prompt=p1, ask=gen(p1, 220), names_prompt=p2, names=gen(p2, 60, False), locate=[])
        for o in old["one_4m"][q]["objs"]:
            p3 = f'Locate the {o} in the image. Output its bounding box in JSON format: [{{"bbox_2d": [x1, y1, x2, y2], "label": "{o}"}}]. If there are several, output all of them.'
            e["locate"].append(dict(obj=o, prompt=p3, reply=gen(p3, 200)))
        L = list(it.get("choices") or re.findall(r"^\(([A-K])\)", it["text"], re.M))
        for nm, mp in (("photo4", 4), ("photo16", 16)):
            o = llm.generate([dict(prompt=chat([{"type": "image"}, {"type": "text", "text": it["text"]}]), multi_modal_data={"image": [R.resized(im, R.frame_size(*im.size, mp * 1024 * 1024))]})],
                             SamplingParams(temperature=0.0, max_tokens=2, logprobs=20, structured_outputs=StructuredOutputsParams(choice=L)), use_tqdm=False)[0]
            d = {}
            for v in o.outputs[0].logprobs[0].values():
                t = (v.decoded_token or "").strip()
                d[t] = d.get(t, 0) + math.exp(v.logprob)
            e[nm] = {x: round(d.get(x, 0), 5) for x in L}
        e["old"] = {f: dict(boxes=old[f][q]["boxes"], objs=old[f][q]["objs"], first=old[f][q].get("first"), size=im.size) for f in old}
        out[f"{b}/{q}"] = e
json.dump(out, open("results/raw_replies.json", "w"), indent=1)
print("done")
