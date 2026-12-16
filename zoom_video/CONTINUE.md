# Continue from here (state: 16 December 2026, 17:00)

Read in this order: `FINDINGS.md` (what we know), `REPRODUCE.md` (how to set up and run), then this file.

## Where things stand
- Final method: **Point and Film** (`pf.py` runs it, `route.py` applies the last rule, `final_numbers.py` prints the main table, `onepage.py` builds the page).
- Pages: `onepage/index.html` (present this one), `report/index.html` (long version), `plan/index.html` (original plan). On claude.ai: https://claude.ai/artifact/R6zN7WALeknVQsAhLAutS7 and https://claude.ai/artifact/ATZTFguS3wJPc6zpegcHWt. The first is private until its owner shares it.

## Pick up the unfinished runs
They continue from `results/*.partial.jsonl`; use exactly the same command, because a run only resumes with the same settings.

```bash
bash setup.sh                       # once, after cloning
nohup jobs/worker.sh 0 > /dev/null 2>&1 &     # works through jobs/queue.txt on GPU 0; "jobs/worker.sh 0 b" adds a second slot
```

`jobs/queue.txt` holds, in this order:

| Job | Done | What it answers | Read it with |
|---|---|---|---|
| `pft_mmerw` | 784 of 1,919 | does the thinking step help on MME-RealWorld? | `final_numbers.py` (uses it automatically once complete) |
| `sharp_hrbench4k` | 552 of 800 | does a 16 MP photo for pointing and answering help? | compare with `*_think` as in `route.py` |
| `sharp_vstar` | 72 of 191 | same | |
| `sharp_zoombench` | 60 of 620 | same | |

Never started or stopped early: `jobs/queue_postponed.txt` (4B and 2B versions, option orders, Qwen2.5-VL, InternVL, the 16 MP pointing test of `PREREG_point.md`, harder search of `PREREG_search.md`) and `jobs/queue_sizes.txt` (model sizes with the final method). Copy lines into `jobs/queue.txt` to run them.

## After a run finishes
1. `python final_numbers.py` and `python route.py` for the numbers.
2. `python onepage.py` rebuilds the page. Text lives in `onepage_template.html`, numbers fill in by themselves. When `pft_mmerw` is complete, remove the words "thinking step not run yet" by rebuilding, and check the section "Where it does not win": its text was written without that result.
3. Update `FINDINGS.md`.

## Traps we fell into
- Use `stats.groups` for HR-Bench (4 copies of each question). Never count it as 800 questions.
- Compare with the photo enlarged to 16 MP, not only with the normal photo.
- On MME-RealWorld always report the stricter scoring too (`analyze_ban.py`).
- Partial results mislead: 87.5 after 42 questions became 81.2. Write the rule down first (`PREREG_*.md`), then run.
- Before crediting the video, test the same frames as separate images.
- With several jobs on one machine, making the films (CPU) is the bottleneck; `render.py` uses 4 threads and reuses films.
- Two vLLM engines starting on one GPU at the same moment can fail with "No available memory for the cache blocks"; the worker tries again.
- VideoChat3 needs transformers 4.57.1 (`.overlay_tf`, see `setup.sh`).

## Which file does what
`pf.py` final method; `refine_loc.py` all search methods; `vstar_zoom.py` all ways of showing the places; `render.py` films; `baselines.py` Zoom-Refine and ZoomEye; `frames_or_image.py` same-token test; `scale.py` scaling; `multi.py` merged films; `analyze_*.py` one analysis each; `detect_count.py`, `merge_count.py` counting; `spacetime.py`, `phases.py`, `blink.py`, `fov.py`, `codec_canvas.py` video encoders; `bench.py`, `prep_*.py` data; `ckpt.py` saving and resuming; `jobs/` queue, exact commands, finished jobs.
