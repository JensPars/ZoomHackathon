# Reproduce the results

Everything behind the two pages is in this folder: code, the boxes every search found, every saved answer, the plans written before the runs, and both pages.

| Page | Built by | Open locally |
|---|---|---|
| **Point and Film** (final method) | `onepage.py` + `onepage_template.html` | `onepage/index.html` |
| Long report (every experiment) | `make_report.py`, `report_*.py` | `report/index.html` |
| Original plan | | `plan/index.html` |

## A. Numbers and pages from the saved answers (no GPU, minutes)

```bash
bash setup.sh            # paths, Python 3.12 environment, benchmarks (about 20 GB)
. .venv/bin/activate
python final_numbers.py  # main table and all ranges
python route.py          # thinking step, all variants
python analyze_foi.py    # film against one image at equal tokens
python analyze_causal.py # erase the place / film only
python analyze_scale.py  # scaling
python analyze_ban.py    # stricter MME-RealWorld scoring
python onepage.py        # rebuilds onepage/ (needs the photos and ffmpeg with libopenh264)
```

## B. Run everything again (one H100 with 80 GB)

```bash
mv results results_published; mv boxes boxes_published; mkdir results boxes
cp jobs/reproduce.txt jobs/queue.txt
nohup jobs/worker.sh 0 > /dev/null 2>&1 &      # works through the list; logs in logs/<job>.log, finished jobs in jobs/done.txt
```

`jobs/reproduce.txt` lists the 46 jobs of the Point and Film page in order, with a comment for each part. The order matters: later jobs use the boxes of earlier ones, so use one worker. Every script saves after each batch and continues after a stop. A failed job is tried three times.
`jobs/history.txt` has the exact command of every other experiment that ran through the queue (counting, LLaVA-OneVision-2, VideoChat3, erased answers, ...).

## The method in one file

`pf.py` runs the final method on any Qwen3-VL model; `route.py` applies the last rule.

1. Point: the 4 MP photo and the question; the model answers and marks up to 4 regions.
2. Points nowhere: ask for the object names, then locate each one.
3. Film: 8 frames of 1 MP, from the whole photo into the first two places (`render.py`).
4. One place: answer from photo + film. Several places: average the log scores of that answer, a short reasoning on the photo, and a short reasoning on photo + film.

```bash
python pf.py --model Qwen/Qwen3-VL-8B-Instruct --bench vstar --lean 1 --think 256 --suffix _think && python route.py vstar
```

## Expected scores (Qwen3-VL 8B)

| | V* | ZoomBench | HR-Bench 4K | HR-Bench 8K | MME-RealWorld (stricter) |
|---|---|---|---|---|---|
| Sharpest photo | 92.7 | 55.8 | 77.5 | 74.4 | 53.0 (60.4) |
| Zoom-Refine | 86.9 | 63.9 | 77.8 | 73.5 | 49.8 (57.2) |
| Tile search + film | **98.4** | 62.6 | 77.1 | 77.4 | not run |
| **Point and Film** | 94.8 | **66.8** | **85.4** | **83.5** | 54.6 (58.6), without the thinking step |

Decoding is greedy except for extra sampled reasonings, but batching changes a few answers between runs; expect differences of about 1 point.

## Good to know

- **Benchmarks** are downloaded by `setup.sh` and are not in this repository. V*: `craigwu/vstar_bench`. ZoomBench: `inclusionAI/ZoomBench`. HR-Bench: `DreamMr/HR-Bench`. MME-RealWorld-Lite: `yifanzhang114/MME-RealWorld-Base64`. TreeBench: `HaochenWang/TreeBench`.
- **HR-Bench** asks each of its 200 questions 4 times with reordered options; `stats.groups` keeps the repeats together.
- **Rules fixed before looking:** `PREREG_*.md`.
- **Unfinished runs** are saved as `results/*.partial.jsonl`: the thinking step on MME-RealWorld (`pf_mmerw_think`) and the method with a 16 MP photo (`*_sharp`). `jobs/queue_postponed.txt` and `jobs/queue_sizes.txt` hold runs that were never started.
- **Reported, not re-run:** LazyMCoT (paper) and plan, score, loop (branch `marco-dev` and its page).
- `setup.sh paths` rewrites our cluster's absolute paths to this folder. Running it once is enough.
