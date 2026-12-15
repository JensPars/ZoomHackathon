"""Evaluate a vision-language model on V* Bench via an OpenAI-compatible API (e.g. vLLM).

Uses the official prompts from data/vstar_bench/test_questions.jsonl verbatim:
the question, the lettered options, and "Answer with the option's letter from
the given choices directly." Greedy decoding (temperature 0).

Every response is written to a JSONL file as it arrives; rerunning the same
command skips questions already answered, so an interrupted run resumes.

  python evals/run_vstar.py --model models/Qwen3-VL-8B-Instruct-8bit
  python evals/run_vstar.py --model ... --limit 5        # quick smoke test
  python evals/run_vstar.py --model ... --score-only     # re-score saved answers
"""

import argparse
import base64
import json
import re
import sys
import time
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VSTAR = ROOT / "data" / "vstar_bench"


def load_questions():
    with open(VSTAR / "test_questions.jsonl") as f:
        return [json.loads(line) for line in f]


def ask(base_url, model, q, max_tokens):
    img_b64 = base64.b64encode((VSTAR / q["image"]).read_bytes()).decode()
    body = {
        "model": model,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
                {"type": "text", "text": q["text"]},
            ],
        }],
        "temperature": 0,
        "max_tokens": max_tokens,
    }
    req = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=600) as r:
        resp = json.load(r)
    return {
        "response": resp["choices"][0]["message"]["content"],
        "prompt_tokens": resp.get("usage", {}).get("prompt_tokens"),
        "seconds": round(time.time() - t0, 2),
    }


def extract_letter(text, valid):
    """First standalone option letter in the response, e.g. 'A', '(B)', 'C.'."""
    m = re.search(r"\b([A-K])\b", text.strip())
    return m.group(1) if m and m.group(1) in valid else None


def score(questions, answers):
    by_cat = defaultdict(lambda: [0, 0])
    unparsed = 0
    for q in questions:
        a = answers.get(q["question_id"])
        if a is None:
            continue
        valid = set(re.findall(r"\(([A-K])\)", q["text"]))
        pred = extract_letter(a["response"], valid)
        unparsed += pred is None
        by_cat[q["category"]][0] += pred == q["label"]
        by_cat[q["category"]][1] += 1
    correct = sum(c for c, _ in by_cat.values())
    total = sum(n for _, n in by_cat.values())
    print(f"\n{'category':<20} {'acc':>6}  n")
    for cat, (c, n) in sorted(by_cat.items()):
        print(f"{cat:<20} {100 * c / n:6.1f}  {c}/{n}")
    if total:
        print(f"{'overall':<20} {100 * correct / total:6.1f}  {correct}/{total}")
    if unparsed:
        print(f"({unparsed} responses had no option letter and count as wrong)")
    if total < len(questions):
        print(f"NOTE: only {total} of {len(questions)} questions answered so far")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="model name as served by the API")
    p.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    p.add_argument("--out", help="answers JSONL (default: results/vstar/<model>.jsonl)")
    p.add_argument("--workers", type=int, default=4, help="concurrent requests")
    p.add_argument("--max-tokens", type=int, default=32)
    p.add_argument("--limit", type=int, help="only the first N questions")
    p.add_argument("--score-only", action="store_true")
    args = p.parse_args()

    questions = load_questions()[: args.limit]
    out = Path(args.out or ROOT / "results" / "vstar" / f"{Path(args.model).name}.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)

    answers = {}
    if out.exists():
        for line in out.read_text().splitlines():
            a = json.loads(line)
            answers[a["question_id"]] = a

    todo = [q for q in questions if q["question_id"] not in answers]
    if not args.score_only and todo:
        print(f"{len(todo)} questions to run ({len(answers)} already saved) -> {out}")
        done, failed, t0 = 0, 0, time.time()
        with open(out, "a") as f, ThreadPoolExecutor(args.workers) as pool:
            futs = {pool.submit(ask, args.base_url, args.model, q, args.max_tokens): q for q in todo}
            for fut in as_completed(futs):
                q = futs[fut]
                try:
                    res = fut.result()
                except Exception as e:  # keep going; failed ones are retried on rerun
                    failed += 1
                    print(f"  q{q['question_id']} failed: {e}", file=sys.stderr)
                    continue
                rec = {"question_id": q["question_id"], "category": q["category"],
                       "label": q["label"], **res}
                f.write(json.dumps(rec) + "\n")
                f.flush()
                answers[q["question_id"]] = rec
                done += 1
                rate = (time.time() - t0) / done
                print(f"  [{done}/{len(todo)}] q{q['question_id']} -> {res['response']!r} "
                      f"(label {q['label']}, {res['seconds']}s, ~{rate * (len(todo) - done) / 60:.0f} min left)")
        if failed:
            print(f"{failed} requests failed; rerun the same command to retry them")

    score(questions, answers)


if __name__ == "__main__":
    main()
