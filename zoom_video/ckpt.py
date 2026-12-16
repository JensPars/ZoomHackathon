"""Per-chunk checkpoints: finished chunks are appended to <path>.partial.jsonl, so a killed run continues where it stopped.
First line = the run's configuration (a partial file from other settings is ignored); every chunk ends with a marker line that
lists the finished keys, so a chunk cut off mid-write is dropped."""
import json
import os


class Ckpt:
    def __init__(self, path, cfg):
        self.path, self.rows, self.done, self.extra = f"{path}.partial.jsonl", [], set(), {}
        cfg = json.loads(json.dumps(cfg))
        good = []
        if os.path.exists(self.path):
            lines = open(self.path).read().split("\n")
            try:
                ok = json.loads(lines[0]).get("_cfg") == cfg
            except (json.JSONDecodeError, AttributeError):
                ok = False
            buf = []
            for line in lines[1:] if ok else []:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    break
                if "_done" in r:
                    self.rows += buf
                    self.done |= set(r["_done"])
                    self.extra = r.get("extra", {})
                    good += buf + [r]
                    buf = []
                else:
                    buf.append(r)
            if self.done:
                print(f"resuming {self.path}: {len(self.done)} already done", flush=True)
        with open(self.path, "w") as f:                 # rewritten clean: config + complete chunks only
            for r in [{"_cfg": cfg}] + good:
                f.write(json.dumps(r) + "\n")

    def add(self, rows, keys, extra=None):
        rows = list(rows)
        with open(self.path, "a") as f:
            for r in rows + [{"_done": list(keys), "extra": extra or {}}]:
                f.write(json.dumps(r) + "\n")
        self.rows += rows
        self.done |= set(keys)

    def finish(self):
        os.remove(self.path)
