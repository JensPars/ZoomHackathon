"""Accuracy vs number of frames (in order / shuffled frames / shuffled pairs), small multiples per model and input.
Reads report/data.json (built by make_report.py); writes report/frames.png. usage: python plot_frames.py"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

D = json.load(open("/work3/monka/Hackt/report/data.json"))["frames"]
NS, M = D["ns"], D["models"]
INK, MUTE, GRID = "#191919", "#666666", "#e6e6e6"
SER = [("in order", "#257de0", "-", "o"), ("shuffled frames", "#f47230", (0, (6, 4)), "s"), ("shuffled pairs", "#00b894", (0, (2, 3)), "^")]
BASES = [("vid", "video only", "crop"), ("img+vid", "full image + video", "image + crop")]

vals = [p["acc"] for m in M for b, _, _ in BASES for o, *_ in SER for p in D["series"][m][b][o]] + [D["refs"][m][b] for m in M for b, _, _ in BASES]
lo, hi = (min(vals) // 10) * 10, min(100, -(-max(vals) // 10) * 10)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": MUTE,
                     "xtick.color": MUTE, "ytick.color": MUTE, "text.color": INK})
fig, axes = plt.subplots(2, len(M), figsize=(4.3 * len(M) + 1.4, 7.6), sharey=True, squeeze=False)
for r, (b, bname, rname) in enumerate(BASES):
    for c, m in enumerate(M):
        ax = axes[r][c]
        ax.set_xscale("log", base=2)
        ax.set_xticks(NS, [str(n) for n in NS])
        ax.minorticks_off()
        ax.set_ylim(lo, hi)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ref = D["refs"][m][b]
        ax.axhline(ref, color=MUTE, linewidth=1.5, linestyle=(0, (6, 4)), zorder=1)
        ends = []
        for o, col, ls, mk in SER:
            pts = D["series"][m][b][o]
            ax.plot([p["n"] for p in pts], [p["acc"] for p in pts], color=col, linestyle=ls, linewidth=2, marker=mk, markersize=7,
                    markeredgecolor="white", markeredgewidth=1.2, zorder=3, solid_capstyle="round")
            ends.append([pts[-1]["acc"], o, INK])
        ends.sort(key=lambda e: e[0])
        gap = 0.075 * (hi - lo)                          # keep end labels apart, centred on their values
        for _ in range(50):
            moved = False
            for i in range(1, len(ends)):
                if ends[i][0] - ends[i - 1][0] < gap:
                    mid = (ends[i][0] + ends[i - 1][0]) / 2
                    ends[i - 1][0], ends[i][0], moved = mid - gap / 2, mid + gap / 2, True
            if not moved:
                break
        if c == len(M) - 1:                              # direct labels on the right-hand column only
            for y, o, col in ends:
                ax.annotate(o, (NS[-1], y), xytext=(10, 0), textcoords="offset points", va="center", fontsize=9, color=col,
                            annotation_clip=False)
        ax.set_xlim(NS[0] / 1.15, NS[-1] * 1.15)
        ax.set_title(f"{m.replace('Qwen3-VL-', '').replace('-Instruct', '')}, {bname}", fontsize=11, color=INK, loc="left", pad=16)
        ax.text(0.0, 1.005, f"dashed: {rname} (oracle) {ref:.1f}", transform=ax.transAxes, fontsize=8.5, color=MUTE, va="bottom", ha="left")
        if c == 0:
            ax.set_ylabel("accuracy (%)")
        if r == 1:
            ax.set_xlabel("frames in the zoom video (log scale)")
from matplotlib.lines import Line2D  # noqa: E402
handles = [Line2D([], [], color=col, linestyle=ls, linewidth=2, marker=mk, markersize=7, markeredgecolor="white") for o, col, ls, mk in SER]
handles.append(Line2D([], [], color=MUTE, linestyle=(0, (6, 4)), linewidth=1.5))
fig.legend(handles, [o for o, *_ in SER] + ["zoomed-in image (oracle box)"], loc="upper left", bbox_to_anchor=(0.01, 0.955), ncol=4,
           frameon=False, fontsize=10, handlelength=3)
fig.suptitle("V*Bench, oracle box: accuracy vs frames in the zoom video", x=0.01, ha="left", fontsize=12, color=INK)
fig.tight_layout(rect=(0, 0, 0.93, 0.92), h_pad=2.5)
fig.savefig("/work3/monka/Hackt/report/frames.png", dpi=160, facecolor="white")
print("wrote report/frames.png")
