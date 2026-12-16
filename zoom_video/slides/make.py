import html, os, re
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "project", "slides")
INK, MUTE, BLUE, AMB, GREEN, RED, SOFT, BAR = "#14171f", "#596274", "#0a5cff", "#ffb400", "#007f48", "#d1301a", "#f2f4f9", "#b3bccb"
F = "font-family:Helvetica, sans-serif"
N = [0]


def p(x, y, w, t, size=40, weight=400, color=INK, align="left", tag="p", lh=1.3):
    return f'  <{tag} style="position:absolute; left:{x}px; top:{y}px; width:{w}px; {F}; font-size:{size}px; font-weight:{weight}; line-height:{lh}; color:{color}; text-align:{align}">{t}</{tag}>\n'


def head(t, sub):
    return (f'  <h2 style="position:absolute; top:112px; left:128px; width:1664px; {F}; font-size:85px; line-height:1.1">{t}</h2>\n' + p(128, 222, 1664, sub, 40, 400, "#3d3d3a"))


def scene(i):
    return (f'<defs><g id="s{i}"><rect width="160" height="120" fill="#a9d3f5"/><circle cx="132" cy="24" r="11" fill="#fff3c4"/><path d="M0 82Q42 58 84 78T160 70V120H0z" fill="#7cb87a"/><path d="M0 98Q80 84 160 96V120H0z" fill="#5f9f62"/>'
            '<rect x="52" y="48" width="58" height="46" fill="#d8674a"/><path d="M110 48V94H96V48z" fill="#bd5238"/><path d="M46 50L81 24L116 50z" fill="#7a3a2b"/><rect x="60" y="58" width="14" height="13" fill="#eaf5ff"/><rect x="86" y="62" width="17" height="32" fill="#55271c"/><rect x="98.6" y="75" width="1.5" height="7" rx="0.7" fill="#ffd54a"/>'
            '<path d="M22 94V70" stroke="#6a4a30" stroke-width="4"/><circle cx="22" cy="62" r="15" fill="#4c8a52"/></g>'
            f'<marker id="a{i}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10z" fill="{INK}"/></marker></defs>')


def svg(x, y, w, h, body, label):
    N[0] += 1
    i = N[0]
    return f'  <svg style="position:absolute; left:{x}px; top:{y}px" width="{w}" height="{h}" viewBox="0 0 {w} {h}" aria-label="{html.escape(label)}">{scene(i)}{body.replace("#SCN", f"#s{i}").replace("#ARR", f"#a{i}")}</svg>\n'


def view(x, y, w, h, crop="0 0 160 120", extra="", sw=3):
    return f'<svg x="{x}" y="{y}" width="{w}" height="{h}" viewBox="{crop}" preserveAspectRatio="xMidYMid slice"><use href="#SCN"/>{extra}</svg><rect x="{x}" y="{y}" width="{w}" height="{h}" fill="none" stroke="{INK}" stroke-width="{sw}"/>'


STOPS = ("0 0 160 120", "38 25 94 70", "62 43 66 50", "76 52 44 33")
BLOB = '<rect x="{0}" y="{1}" width="{2}" height="{3}" rx="3" fill="#9c9aa5"/><rect x="{0}" y="{1}" width="{2}" height="{3}" rx="3" fill="none" stroke="#e23c1e" stroke-width="1.8" stroke-dasharray="4 3"/>'
BOX = '<rect x="80" y="57" width="29" height="40" fill="none" stroke="#e23c1e" stroke-width="3"/>'
BOX2 = BOX + '<rect x="6" y="46" width="32" height="50" fill="none" stroke="#e23c1e" stroke-width="3"/>'


def strip(x, y, w, n=4, stops=STOPS):
    fw = (w - 20 - 10 * (n - 1)) / n
    fh = fw * .75
    o = f'<rect x="{x}" y="{y}" width="{w}" height="{fh + 64:.0f}" rx="10" fill="{INK}"/>'
    k = int((w - 12) // 28)
    for j in range(k):
        for yy in (y + 9, y + fh + 43):
            o += f'<rect x="{x + 10 + j * 28}" y="{yy:.0f}" width="14" height="12" rx="3" fill="#ffffff" opacity="0.85"/>'
    return o + "".join(view(round(x + 10 + j * (fw + 10), 1), y + 32, round(fw, 1), round(fh, 1), stops[j], sw=0) for j in range(n)), fh + 64


arrow = lambda d: f'<path d="{d}" fill="none" stroke="{INK}" stroke-width="5" marker-end="url(#ARR)"/>'  # noqa: E731
S = {}

# two distilled slides: three columns each
X = (128, 699, 1270)
W = 522


def col(k, n, title, drawing, label, l1, v1, c1, l2, v2, c2, txt):
    x = X[k]
    return (p(x, 306, W, f"{n}. {title}", 38, 700, INK, tag="h3", lh=1.15) + svg(x, 408, W, 232, drawing, label) +
            p(x, 652, 252, l1, 28, 700, MUTE, "center") + p(x + 270, 652, 252, l2, 28, 700, MUTE, "center") +
            p(x, 686, 252, v1, 84, 700, c1, "center", lh=1.1) + p(x + 270, 686, 252, v2, 84, 700, c2, "center", lh=1.1) + p(x, 792, W, txt, 28, 400, "#3d3d3a", lh=1.32))


H = lambda a: (a - 50) * 4.4  # noqa: E731
one = view(2, 22, 248, 186, "0 0 160 120", BLOB.format(83, 61, 25, 34)) + view(272, 22, 248, 186, "76 52 44 33")
two = "".join(view(x, y, 124, 93, STOPS[j], sw=2) for j, (x, y) in enumerate(((2, 22), (126, 22), (2, 115), (126, 115)))) + strip(272, 63, 248, 4)[0]
three = "".join(f'<rect x="{6 + j * 62}" y="{210 - H(v):.0f}" width="52" height="{H(v):.0f}" rx="5" fill="{BLUE}"/>' for j, v in enumerate((74, 76, 85, 93))) + "".join(f'<rect x="{296 + j * 76}" y="{210 - H(v):.0f}" width="60" height="{H(v):.0f}" rx="5" fill="{BAR}"/>' for j, v in enumerate((92, 93, 95))) + f'<path d="M2 212H252M286 212H516" stroke="{INK}" stroke-width="4"/>'
s = head("What is true about the models", "Three fundamental findings")
s += col(0, 1, "It knows where to look, but it cannot see", one, "Left: the photo with the spot the model points at erased. Right: a close-up of only that spot", "Its spot erased", "39%", RED, "Only its spot", "94%", GREEN, "The whole photo gives 84%. So the problem is seeing, not knowing.")
s += col(1, 2, "Separate close views beat one big image", two, "Left: four views tiled in one image. Right: the same views as a film", "In one image", "83%", INK, "As a film", "93%", GREEN, "Same views, same tokens. Sent as separate pictures: 92%. So the frames help, not the video.")
s += col(2, 3, "Finding the place is hard, looking is cheap", three, "Left: accuracy rises with a sharper photo for finding the place. Right: it hardly changes with bigger film frames", "Sharper search", "+19", BLUE, "Bigger frames", "+3", MUTE, "Points gained. Spend the budget on finding the place, not on a bigger film.")
S["pf-1-true"] = s + p(128, 920, 1664, "Right answers on V*, 191 questions, Qwen3-VL 8B. Findings 1 and 2 also hold on ZoomBench and HR-Bench 4K.", 24, 400, MUTE), "1: erase a random spot and nothing changes, 83. Erase the spot the model points at and it fails. 2: the test was fixed in advance, about 1,000 tokens each, +5.8 points over three benchmarks. 3: photo for pointing from 0.5 to 4 megapixels, 74 to 93. Film frames from 0.06 to 1 megapixel, 92 to 95."

four = view(2, 46, 184, 138, "0 0 160 120", BOX) + arrow("M196 115H232") + strip(244, 63, 276, 2, (STOPS[0], STOPS[3]))[0]
five = view(2, 46, 184, 138) + f'<path d="M222 24H500Q516 24 516 40V84Q516 100 500 100H250L222 124L228 100H222Q206 100 206 84V40Q206 24 222 24z" fill="{SOFT}" stroke="{RED}" stroke-width="3"/><path d="M222 138H500Q516 138 516 154V192Q516 208 500 208H222Q206 208 206 192V154Q206 138 222 138z" fill="{BLUE}"/>'
six = view(40, 76, 150, 112) + view(262, 8, 258, 194)
s = head("What works in practice", "Three practical findings")
s += col(0, 4, "Point, film, then answer", four, "The model points at a place and code turns it into a film", "Zoom-Refine", "78%", INK, "Ours", "85%", GREEN, "HR-Bench 4K. Best score on three of four benchmarks. Several places? Let it think first.")
s += col(1, 5, "If it gives up, ask something simpler", five, "The model says it cannot answer, so we ask it only to find the object", "Before", "22%", INK, "After", "32%", GREEN, "On the 531 questions where it pointed nowhere. Finding is easier than answering.")
s += p(X[1] + 216, 444, 290, "&#8220;Cannot be read.&#8221;", 28, 700, RED, "center") + p(X[1] + 216, 561, 290, "&#8220;Find the boat.&#8221;", 28, 700, "#ffffff", "center")
s += col(2, 6, "Enlarge the photo before you celebrate", six, "A small photo and the same photo enlarged", "Normal", "84%", INK, "Enlarged", "93%", "#a86f00", "V*, no method at all. On MME-RealWorld it even beats us, 60% to 59%. Always compare with it.")
S["pf-2-works"] = s + p(128, 920, 1664, "Right answers, Qwen3-VL 8B. 5: MME-RealWorld. 6: enlarged to 16 megapixels; the 60% to 59% uses stricter scoring, without our thinking step.", 24, 400, MUTE), "4: V* 94.8, ZoomBench 66.8, HR-Bench 4K 85.4, HR-Bench 8K 83.5. On V* a slower full search is better, 98.4. 5: over all 1,919 MME-RealWorld questions this moves 51.8 to 54.6. 6: our first gains looked bigger than they were because we compared with the normal photo. Stricter scoring forbids the answer not in the image for every method."

# 7 directions
ic = [f'<g>{view(0, 0, 200, 150)}' + "".join(f'<path d="M{x} 0V150" stroke="{BLUE}" stroke-width="3"/>' for x in (50, 100, 150)) + "".join(f'<path d="M0 {y}H200" stroke="{BLUE}" stroke-width="3"/>' for y in (50, 100)) + f'<rect x="100" y="50" width="50" height="50" fill="none" stroke="#e23c1e" stroke-width="7"/></g>']
ic.append(view(0, 0, 200, 150, "0 0 160 120", BOX2 + '<rect x="56" y="54" width="21" height="21" fill="none" stroke="#e23c1e" stroke-width="3"/><rect x="118" y="10" width="28" height="28" fill="none" stroke="#e23c1e" stroke-width="3"/>'))
ic.append("".join(view(j * 70, 48, 58, 54, STOPS[j], sw=3) for j in range(4)) + "".join(f'<path d="M{29 + j * 70} 40Q{64 + j * 70} 2 {99 + j * 70} 40" fill="none" stroke="{BLUE}" stroke-width="5"/>' for j in range(3)))
ic.append("".join(f'<circle cx="{32 + (j % 3) * 68}" cy="{38 + (j // 3) * 74}" r="27" fill="{AMB}" stroke="{INK}" stroke-width="3"/>' for j in range(6)))
s = head("Where to go next", "Four promising directions, the most promising first.")
T = (("Search only when pointing fails", "A full search gets 98% on V*, we get 95%. It is slow, so use it only when needed."), ("Film every place", "Our film stops after two places. With more objects, the rest is missing."), ("Models that link frames", "Smooth motion gave VideoChat3 +4 points. It does not beat pictures yet."), ("Number the objects", "Counting went from 67% to 79%. It breaks above about 20 objects."))
for j, (t, d) in enumerate(T):
    x = 128 + j * 424
    s += f'  <div style="position:absolute; left:{x}px; top:320px; width:392px; height:560px; background:{SOFT}; border-radius:24px"></div>\n'
for j, (t, d) in enumerate(T):
    x = 128 + j * 424
    w = 276 if j == 2 else 204
    s += svg(x + 32, 352, w, 154, f'<g transform="translate(2 2)">{ic[j]}</g>', ("A photo under a search grid", "A photo with four marked places", "Four frames joined by arcs", "Six discs to count")[j])
    s += p(x + 32, 530, 336, t, 36, 700, INK, tag="h3", lh=1.15) + p(x + 32, 650, 336, d, 28, 400, "#3d3d3a", lh=1.35)
for k in range(6):
    s += p(128 + 3 * 424 + 34 + 5 + (k % 3) * 68, 354 + 18 + (k // 3) * 74, 54, str(k + 1), 30, 700, INK, "center", lh=1.3)
S["pf-3-next"] = s, "The order is our judgement. Search when pointing fails has the clearest room to grow: the slow search already reaches 98 on V*. Counting: PixMo-Count, best plain photo 66.8, numbered count video 79.2."

# 8 beginner
s = head("New to the project? Start here", "Five steps. You need Python basics, 20 GB of disk, and one big GPU from step 4 on.")
b = f'<path d="M50 50H1410" stroke="{BAR}" stroke-width="8"/>' + "".join(f'<circle cx="{50 + j * 340}" cy="50" r="46" fill="{BLUE if j < 4 else GREEN}"/>' for j in range(5))
s += svg(128, 330, 1664, 100, b, "Five numbered steps on a line")
G = (("See it", "Open the page <b>onepage/ index.html</b>"), ("Set it up", "Run <b>bash setup.sh</b> (installs and downloads)"), ("Check it", "Run <b>python final_ numbers.py</b> No GPU needed"), ("Run it", "Run <b>pf.py</b> on 4 questions. We used 80 GB GPUs"), ("Try one idea", "Pick a direction. Write your rule down first"))
G = (("See it", "Open the page onepage/index.html"), ("Set it up", "Run setup.sh. It installs everything."), ("Check it", "Get our numbers from saved answers, no GPU."), ("Run it", "Try pf.py on 4 questions. We used an 80 GB GPU."), ("Try one idea", "Pick a direction. Write your rule down first."))
for j, (t, d) in enumerate(G):
    x = 128 + j * 340
    s += p(x + 4, 350, 92, str(j + 1), 46, 700, "#ffffff", "center", lh=1.3) + p(x, 450, 304, t, 38, 700, INK, tag="h3", lh=1.15) + p(x, 504, 304, d, 28, 400, "#3d3d3a", lh=1.35)
s += f'  <div style="position:absolute; left:128px; top:656px; width:1664px; height:196px; background:{SOFT}; border-radius:24px"></div>\n'
s += p(168, 676, 1584, "Three rules that save you days", 34, 700, INK)
for j, t in enumerate(("Compare with the enlarged photo, not only the normal one.", "Test the same frames as separate pictures before you praise video.", "Never trust half a run: our 87.5 ended as 81.2.")):
    s += p(168 + j * 530, 730, 490, t, 28, 400, "#3d3d3a", lh=1.35)
s += p(128, 876, 1664, 'Code and all findings: <a href="https://github.com/JensPars/ZoomHackathon/tree/zoom-video-vstar/zoom_video">github.com/JensPars/ZoomHackathon</a>, branch zoom-video-vstar, folder zoom_video. Read FINDINGS.md first.', 28, 400, INK)
S["pf-4-start"] = s, "Step 3 command: python final_numbers.py. Step 4 command: python pf.py --model Qwen/Qwen3-VL-8B-Instruct --bench vstar --n 4 --lean 1 --think 256 --suffix _think. CONTINUE.md lists the unfinished runs and how to resume them."

for k, (body, note) in S.items():
    open(f"{OUT}/{k}.html", "w").write(f'<section id="{k}" style="background:#ffffff">\n{body}  <aside>{html.escape(note)}</aside>\n</section>\n')
    print(k, len(body), "bytes,", len(re.findall("position:absolute", body)), "pinned")
pv = "".join(open(f"{OUT}/{k}.html").read().replace("<section ", '<section class="s" ') for k in S)
open(os.path.join(OUT, "..", "..", "preview.html"), "w").write('<!doctype html><meta charset="utf-8"><style>*{margin:0;box-sizing:border-box}.s{position:relative;width:1920px;height:1080px;overflow:hidden;border-bottom:6px solid #888}aside{display:none}h2{font-weight:600}</style>' + pv)
