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

# the methods
def top(title, sub, n=0):
    c = pill(128, 116, 88, 88, str(n), BLUE, size=50).replace("border-radius:18px", "border-radius:44px") if n else ""
    return c + f'  <h2 style="position:absolute; top:112px; left:{240 if n else 128}px; width:{1552 if n else 1664}px; {F}; font-size:85px; line-height:1.1">{title}</h2>\n' + p(128, 224, 1664, sub, 38, 400, "#3d3d3a")


def pill(x, y, w, h, t, bg, fg="#ffffff", size=34):
    return f'  <p style="position:absolute; left:{x}px; top:{y}px; width:{w}px; height:{h}px; {F}; font-size:{size}px; font-weight:700; line-height:{h}px; color:{fg}; background:{bg}; border-radius:18px; text-align:center">{t}</p>\n'


def facts(v, h, t, c1=INK, c2=INK):
    x = 1440
    return (f'  <div style="position:absolute; left:{x - 24}px; top:318px; width:376px; height:420px; background:{SOFT}; border-radius:24px"></div>\n' +
            p(x, 334, 328, "Tiny objects (V*)", 28, 400, MUTE) + p(x, 366, 328, v, 68, 700, c1, lh=1.1) + p(x, 470, 328, "Huge photos (HR-Bench)", 28, 400, MUTE) + p(x, 502, 340, h, 68, 700, c2, lh=1.1) + p(x, 606, 328, "Cost per question", 28, 400, MUTE) + p(x, 640, 340, t, 46, 700, INK, lh=1.2))


def goodbad(g, b):
    return p(128, 770, 800, "Good", 34, 700, GREEN) + p(128, 816, 790, g, 32, 400, INK, lh=1.35) + p(992, 770, 800, "Weak", 34, 700, RED) + p(992, 816, 800, b, 32, 400, INK, lh=1.35)


GRID = "".join(f'<path d="M{x} 0V120" stroke="#0a5cff" stroke-width="1.4"/>' for x in (40, 80, 120)) + "".join(f'<path d="M0 {y}H160" stroke="#0a5cff" stroke-width="1.4"/>' for y in (40, 80))
RND = "".join(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="none" stroke="{AMB}" stroke-width="2.6" stroke-dasharray="5 3"/>' for x, y, w, h in ((118, 8, 30, 30), (6, 4, 38, 30), (124, 84, 32, 26), (40, 92, 34, 24)))
PLAN = "".join(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="none" stroke="{BLUE}" stroke-width="2.6"/>' for x, y, w, h in ((83, 58, 24, 38), (56, 54, 22, 21), (6, 46, 32, 40), (48, 22, 66, 28)))
src = lambda t: p(128, 922, 1664, t, 24, 400, MUTE)  # noqa: E731

# 1 the problem and the three ways
b = view(2, 2, 340, 255) + arrow("M362 130H450") + view(470, 2, 340, 255, "0 0 160 120", BOX) + arrow("M830 130H918") + view(938, 2, 340, 255, STOPS[3]) + arrow("M1298 130H1386")
s = top("How do you find a tiny detail?", "The model gets one big photo and a question. Every method we tried does the same three things.")
s += svg(128, 318, 1400, 262, b, "A photo, the same photo with the important place marked, a close-up of that place") + pill(1534, 404, 258, 90, "&#8220;Yellow&#8221;", GREEN)
for x, t in ((128, "What colour is the handle?"), (598, "Find the place"), (1066, "Zoom in")):
    s += p(x - 6, 588, 356, t, 27 if x == 128 else 30, 700, INK, "center")
s += p(1504, 586, 318, "Answer", 30, 700, INK, "center") + p(128, 660, 1664, "The hard part is finding the place. We tried three ways:", 38, 700, BLUE)
for k, (t, d) in enumerate((("Look everywhere", "Tile search"), ("Try many places", "Plan, score, loop (and random)"), ("Ask the model to point", "Point and Film"))):
    x = 128 + k * 571
    s += f'  <div style="position:absolute; left:{x}px; top:734px; width:522px; height:140px; background:{SOFT}; border-radius:24px"></div>\n' + pill(x + 24, 772, 64, 64, str(k + 1), BLUE).replace("border-radius:18px", "border-radius:32px") + p(x + 108, 752, 404, t, 34, 700, INK) + p(x + 108, 804, 404, d, 28, 400, MUTE)
S["pf-m1-problem"] = s, "No training in any of them. The model is always the same, Qwen3-VL 8B. Only the way of finding the place changes."

# 2 tile search
T3 = ("0 0 40 40", "40 80 40 40", "80 60 40 40")
b = view(2, 12, 420, 315, "0 0 160 120", GRID + '<rect x="80" y="40" width="40" height="40" fill="none" stroke="#007f48" stroke-width="4"/>') + arrow("M442 170H514") + "".join(f'<svg x="534" y="{4 + k * 114}" width="136" height="102" viewBox="{c}" preserveAspectRatio="xMidYMid slice"><use href="#SCN"/></svg><rect x="534" y="{4 + k * 114}" width="136" height="102" fill="none" stroke="{GREEN if k == 2 else RED}" stroke-width="6"/>' for k, c in enumerate(T3)) + arrow("M800 284C850 284 820 170 872 170") + view(892, 56, 300, 225, STOPS[3])
s = top("Tile search: look everywhere", "Cut the photo into tiles. Ask for every tile: is the object here? Then zoom in and answer.", 1)
s += svg(128, 330, 1220, 346, b, "A photo cut into tiles, three tiles checked one by one, the right one is enlarged")
for k, (t, c) in enumerate((("no", RED), ("no", RED), ("yes", GREEN))):
    s += p(812, 358 + k * 114, 110, t, 38, 700, c)
s += p(128, 680, 420, "Cut into tiles", 30, 700, MUTE, "center") + p(640, 680, 240, "Check each one", 30, 700, MUTE, "center") + p(1020, 680, 300, "Zoom in, answer", 30, 700, MUTE, "center")
S["pf-m2-tiles"] = s + facts("98%", "77%", "5 seconds", GREEN) + goodbad("Finds even tiny objects. Nothing beats it on V*.", "Slow: about 55 checks per photo. No gain when the question compares several objects.") + src("Percent of right answers, Qwen3-VL 8B. V* is the benchmark we built this method on."), "V* 98.4, ZoomBench 62.6, HR-Bench 4K 77.1, HR-Bench 8K 77.4. About 39,000 tokens per question. On HR-Bench 4K questions about several objects it scores the same as the plain photo, about 65."

# 3 plan score loop
b = view(2, 40, 380, 285, "0 0 160 120", PLAN + RND) + arrow("M402 182H472")
for k, (w, c) in enumerate(((150, BAR), (96, BAR), (214, GREEN), (120, BAR), (70, BAR))):
    b += f'<rect x="492" y="{52 + k * 54}" width="{w}" height="36" rx="6" fill="{c}"/>'
b += arrow("M730 182H800") + f'<path d="M915 92L1010 182L915 272L820 182z" fill="#ffffff" stroke="{INK}" stroke-width="4"/>' + arrow("M1014 182H1074") + arrow("M915 276V372H192V336")
s = top("Agentic loop: try many places", "Marco&#8217;s agent: the model plans 4 zooms, we add 4 random ones, and the surest answer wins.", 2)
s += svg(128, 326, 1270, 384, b, "Eight zooms on one photo, each gets a confidence score, the surest wins, otherwise plan again")
s += p(128, 322, 390, f'<span style="color:{BLUE}">planned</span> and <span style="color:#a86f00">random</span> zooms', 28, 700, INK, "center") + p(600, 322, 270, "How sure is it?", 28, 700, INK, "center") + p(958, 466, 170, "Sure<br>enough?", 30, 700, INK, "center", lh=1.15) + pill(1206, 470, 170, 76, "Answer", GREEN, size=30) + p(620, 654, 420, "no: plan again", 28, 700, RED, "center") + p(1138, 452, 70, "yes", 26, 700, GREEN, "center")
S["pf-m3-loop"] = s + facts("95%", "83%", "about 9 calls") + goodbad("Random looks help: one was picked in 31% of the questions about several objects.", "Often sure but wrong, so it rarely loops. When a zoom was 80 to 95% sure, only 46% were right.") + src("Percent of right answers, Qwen3-VL 8B, from Marco&#8217;s page (better of his two stopping rules). The 31% and 46% are on HR-Bench 4K."), "V* 95.3, ZoomBench 60.8, HR-Bench 4K 83.1. On HR-Bench 4K one of the eight zooms is right in 87 percent of the cases, so choosing better would give 4 more points. Random zooms alone are weak, 71.8, but adding them to the planned ones gives one more point."

# 4 point and film
b = view(2, 12, 380, 285, "0 0 160 120", BOX) + arrow("M402 154H478") + strip(498, 66, 430)[0] + arrow("M948 154H1024")
s = top("Point and Film: just ask it to point", "The model marks the place it needs. Code turns it into a short zoom film. Then it answers.", 3)
s += svg(128, 326, 1040, 304, b, "The model marks the door, code makes a film that zooms in on it") + pill(1168, 440, 200, 84, "Answer", GREEN)
s += p(128, 630, 380, "&#8220;I need to look here.&#8221;", 30, 700, BLUE, "center") + p(626, 630, 430, "Film: closer and closer", 30, 700, MUTE, "center")
s += p(128, 690, 620, "<b>Points nowhere?</b> Ask only where the object is.", 28, 400, INK) + p(800, 690, 600, "<b>Several places?</b> Let it think first.", 28, 400, INK)
S["pf-m4-film"] = s + facts("95%", "85%", "2 seconds", INK, GREEN) + goodbad("Simple and fast: two calls to the model. Best score on three of our four benchmarks.", "If it points at the wrong place, the film shows the wrong place. It visits at most two places.") + src("Percent of right answers, Qwen3-VL 8B. Time without the two extra steps. The film and the same frames as separate pictures work equally well."), "V* 94.8, ZoomBench 66.8, HR-Bench 4K 85.4, HR-Bench 8K 83.5. Asking only where the object is gives about 2 points on HR-Bench. Thinking first gives 3 to 4 points on HR-Bench. Zoom-Refine, the closest earlier method we ran, gets 86.9, 63.9, 77.8 and 73.5."

# 5 compare
R = (("Just enlarge the photo", "92.7", "55.8", "77.5", "74.4", "3.3 s"), ("Tile search", "98.4", "62.6", "77.1", "77.4", "5.0 s"), ("Plan, score, loop", "95.3", "60.8", "83.1", "not run", "9 calls"), ("Point and Film", "94.8", "66.8", "85.4", "83.5", "2.1 s"))
best = {(1, 1), (3, 2), (3, 3), (3, 4)}
cell = lambda t, r, c: f'<td style="text-align:{"left" if c == 0 else "center"}{"; background:#d8f0e2; font-weight:700; color:#00603a" if (r, c) in best else ""}{"; font-weight:700" if c == 0 else ""}">{t}</td>'  # noqa: E731
tb = "<tr>" + "".join(f'<th style="text-align:{"left" if c == 0 else "center"}; width:{w}%">{t}</th>' for c, (t, w) in enumerate((("Method", 30), ("V*", 14), ("ZoomBench", 15), ("HR-Bench 4K", 15), ("HR-Bench 8K", 15), ("Cost", 11)))) + "</tr>" + "".join("<tr>" + "".join(cell(t, r, c) for c, t in enumerate(row)) + "</tr>" for r, row in enumerate(R))
s = top("Which one is best?", "Percent of right answers. Green is the best in each column.")
s += f'  <table style="position:absolute; left:128px; top:320px; width:1664px; {F}; font-size:36px; color:{INK}">{tb}</table>\n'
s += f'  <div style="position:absolute; left:128px; top:756px; width:1664px; height:140px; background:{SOFT}; border-radius:24px"></div>\n' + p(168, 774, 1584, "<b>Short version:</b> for one tiny object, search every tile. For very large photos and questions about several objects, point and film. Always compare with just enlarging the photo.", 34, 400, INK, lh=1.4)
S["pf-m5-compare"] = s + src("Qwen3-VL 8B. Plan, score, loop: Marco&#8217;s page. On MME-RealWorld it is a tie: enlarged photo 60.4, Point and Film 59.7 (stricter scoring)."), "V* has 191 questions, ZoomBench 620, HR-Bench 200 each. On V*, Marco's method and Point and Film differ by one question. Point and Film time is without the thinking step."

# 6 combine
b = view(2, 2, 400, 300, "0 0 160 120", BOX) + arrow("M424 152H612") + view(634, 2, 400, 300, "0 0 160 120", RND) + arrow("M1056 152H1244") + view(1264, 2, 398, 300, "0 0 160 120", GRID)
s = top("Next: put them together", "Start fast. Only work harder when the answer is not certain.")
s += svg(128, 330, 1664, 306, b, "First point, then random looks, then search every tile")
for x, t, d in ((128, "1. Point", "fast, right most of the time"), (760, "2. Try random looks", "helps with several objects"), (1390, "3. Search every tile", "slow, finds tiny objects")):
    s += p(x, 644, 400, t, 36, 700, INK, "center") + p(x, 694, 400, d, 28, 400, MUTE, "center")
for x in (540, 1172):
    s += p(x, 424, 210, "not sure?", 30, 700, RED, "center")
s += f'  <div style="position:absolute; left:128px; top:760px; width:1664px; height:140px; background:{SOFT}; border-radius:24px"></div>\n' + p(168, 778, 1584, "<b>The open problem:</b> the model does not know when it is wrong. In 87% of cases one of Marco&#8217;s 8 zooms gives the right answer, but it gets picked in only 83%. Better choosing could win those 4 points.", 34, 400, INK, lh=1.4)
S["pf-m6-next"] = s + src("This combination is an idea, not tested yet. The 87% and 83% are on HR-Bench 4K."), "Why we believe in it: each method is best on different questions. Two other open directions: films for more than two places, and models that really connect video frames. VideoChat3 gained 4 points from smooth motion, but it does not beat separate pictures yet."

# two rules
s = top("Two rules before you celebrate", "Both cost us time. Check them first with every new idea.")
L1 = view(40, 92, 190, 142) + arrow("M262 163H342") + view(372, 22, 376, 282)
L2 = strip(2, 76, 360)[0] + f'<rect x="384" y="132" width="60" height="14" rx="5" fill="{INK}"/><rect x="384" y="162" width="60" height="14" rx="5" fill="{INK}"/>' + "".join(view(x, y, 136, 102, STOPS[j]) for j, (x, y) in enumerate(((474, 40), (626, 40), (474, 158), (626, 158))))
s += p(128, 312, 780, "1. Compare with the enlarged photo", 38, 700, INK) + p(1012, 312, 780, "2. Test the frames as separate pictures", 38, 700, INK)
s += svg(128, 374, 766, 310, L1, "A small photo and the same photo enlarged") + svg(1012, 374, 766, 310, L2, "A film strip equals the same four frames as separate pictures")
for x, w, t, v, c in ((128, 270, "Normal photo", "84%", INK), (500, 376, "Enlarged photo", "93%", "#a86f00"), (1012, 362, "As a video", "93%", BLUE), (1486, 290, "As pictures", "92%", BLUE)):
    s += p(x, 690, w, t, 30, 700, MUTE, "center") + p(x, 726, w, v, 76, 700, c, "center", lh=1.1)
s += p(128, 826, 766, "Just making the photo bigger already gives 9 points. Beat that one, not only the normal photo.", 30, 400, "#3d3d3a", lh=1.35) + p(1012, 826, 766, "Same score. The close views help, not the video itself. So do not praise video too early.", 30, 400, "#3d3d3a", lh=1.35)
S["pf-m7-rules"] = s + src("Percent of right answers on V*, Qwen3-VL 8B. Enlarged means 16 megapixels."), "Rule 1: our first gains on V* looked much bigger because we only compared with the normal photo. Rule 2: over three benchmarks the difference between video and separate pictures is 0.1 points."

# other tasks
DG = {1: "M-4 -6L1 -10V10", 2: "M-6 -5Q-5 -10 0 -10Q6 -10 6 -4Q6 0 -6 10H7", 3: "M-6 -10H6L-1 -2Q7 -2 6 4Q4 11 -7 8"}
fr = ""
for k in range(3):
    x = 14 + k * 180
    fr += f'<rect x="{x}" y="34" width="166" height="132" fill="#eaf5ff"/>'
    for n, (cx, cy) in enumerate(((36, 40), (126, 34), (58, 98), (134, 96)), 1):
        on = n <= k + 1
        fr += f'<circle cx="{x + cx}" cy="{34 + cy}" r="25" fill="{AMB if on else "#c9d1de"}" stroke="{INK}" stroke-width="3"/>' + (f'<path transform="translate({x + cx} {34 + cy})" d="{DG[n]}" fill="none" stroke="{INK}" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>' if on else "")
film3 = f'<rect x="0" y="0" width="554" height="200" rx="10" fill="{INK}"/>' + "".join(f'<rect x="{12 + q * 28}" y="{yy}" width="14" height="12" rx="3" fill="#ffffff" opacity="0.85"/>' for q in range(19) for yy in (11, 177)) + fr
cam = lambda x, y, w, h: f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="none" stroke="#e23c1e" stroke-width="5"/>'  # noqa: E731
chart = f'<path d="M14 6V134H176" fill="none" stroke="{INK}" stroke-width="4"/>' + "".join(f'<rect x="{26 + q * 37}" y="{132 - h}" width="26" height="{h}" fill="{BLUE}"/>' for q, h in enumerate((54, 96, 38, 78))) + cam(20, 70, 38, 66) + f'<path d="M64 44Q84 12 98 24" fill="none" stroke="#e23c1e" stroke-width="4" marker-end="url(#ARR)"/>'
wire = f'<path d="M10 116C50 116 40 30 80 34S104 112 138 96S158 30 174 22" fill="none" stroke="{BLUE}" stroke-width="7"/><path d="M10 40C60 60 90 130 174 118" fill="none" stroke="{BAR}" stroke-width="7"/>' + cam(8, 92, 40, 40) + cam(64, 14, 40, 40) + cam(136, 6, 40, 40)
diff = view(2, 4, 116, 87, "30 14 100 75") + view(62, 50, 116, 87, "30 14 100 75", '<rect x="60" y="58" width="14" height="13" fill="#ffd54a"/>') + f'<path d="M132 16Q166 14 166 40" fill="none" stroke="#e23c1e" stroke-width="5" marker-end="url(#ARR)"/>'
doc = f'<rect x="24" y="3" width="132" height="134" rx="6" fill="#ffffff" stroke="{INK}" stroke-width="4"/>' + "".join(f'<rect x="40" y="{20 + q * 18}" width="{w}" height="8" fill="{BAR}"/>' for q, w in enumerate((98, 86, 98, 72, 98, 60))) + cam(32, 48, 116, 28)
s = top("Next: try other tasks", "Counting worked. The same trick, code draws a short film, may help wherever looking is hard.")
s += f'  <div style="position:absolute; left:128px; top:316px; width:614px; height:582px; background:#e6f5ec; border-radius:24px"></div>\n'
dark = "".join(view(2 + q * 60, 22, 56, 98, "66 44 48 84", f'<rect width="160" height="130" fill="#0a0f1c" opacity="{op}"/>', sw=3) for q, op in enumerate((0.82, 0.5, 0))) + f'<path d="M10 134H166" stroke="#e23c1e" stroke-width="4" marker-end="url(#ARR)"/>'
smap = f'<rect x="2" y="4" width="178" height="132" rx="10" fill="#ffffff" stroke="{INK}" stroke-width="3"/><path d="M42 96L96 40L146 92" fill="none" stroke="{BAR}" stroke-width="6"/><circle cx="42" cy="96" r="17" fill="#4c8a52"/><circle cx="96" cy="40" r="17" fill="#d8674a"/><circle cx="146" cy="92" r="17" fill="{AMB}"/>' + cam(18, 72, 48, 48)
TK = ((774, 316, "Charts", "Move from bar to bar, then add up or compare.", chart, "A bar chart with a camera frame moving from bar to bar"), (1295, 316, "Spatial questions", "List the objects, draw them as a simple map, move through it.", smap, "Three dots on a simple map, joined by lines, with a camera frame on one"), (774, 619, "Dark or faint details", "Change the contrast from frame to frame until it shows.", dark, "The same view three times, from dark to bright"), (1295, 619, "Long documents", "Read line by line instead of the whole page.", doc, "A page with a camera frame on one line"))
for x, y, *_ in TK:
    s += f'  <div style="position:absolute; left:{x}px; top:{y}px; width:497px; height:279px; background:{SOFT}; border-radius:24px"></div>\n'
s += p(158, 336, 360, "Counting", 46, 700, INK) + pill(552, 342, 160, 52, "worked", GREEN, size=28) + svg(158, 420, 554, 200, film3, "Three film frames: the objects get the numbers 1, 2, 3 one after another")
s += p(158, 640, 554, "67% &#8594; 79%", 80, 700, GREEN, lh=1.1) + p(158, 744, 554, "Code puts 1, 2, 3 on the objects, one after another. The model reads the last number. It breaks above about 20 objects.", 29, 400, "#3d3d3a", lh=1.35)
for x, y, t, d, ic_, lb in TK:
    s += svg(x + 24, y + 26, 184, 142, ic_, lb) + p(x + 228, y + 26, 250, t, 34, 700, INK, lh=1.15) + p(x + 24, y + 186, 450, d, 28, 400, "#3d3d3a", lh=1.3) + (pill(x + 228, y + 116, 160, 46, "tried once", AMB, INK, 26) if t.startswith("Spot") else pill(x + 228, y + 116, 120, 46, "to try", BLUE, size=26))
S["pf-m8-tasks"] = s + src("Counting: PixMo-Count, Qwen3-VL 8B, best plain photo against numbered film. It will not help everywhere: we saw no gain on TreeBench (hard reasoning)."), "Counting in numbers: PixMo-Count 66.8 with the best plain photo, 79.2 with the numbered film. CountQA 28.9 to 44.8, but only 19 percent above 20 objects. The four ideas on the right are not tested. Spatial: compare the drawn map with the same list as plain text. In counting, drawing beat text by 8 points with the 8B model. Contrast: compare the changing film with one photo whose contrast is already improved. We also tried flicking between two pictures to spot differences, no clear win."

for k, (body, note) in S.items():
    open(f"{OUT}/{k}.html", "w").write(f'<section id="{k}" style="background:#ffffff">\n{body}  <aside>{html.escape(note)}</aside>\n</section>\n')
    print(k, len(body), "bytes,", len(re.findall("position:absolute", body)), "pinned")
pv = "".join(open(f"{OUT}/{k}.html").read().replace("<section ", '<section class="s" ') for k in S)
open(os.path.join(OUT, "..", "..", "preview.html"), "w").write('<!doctype html><meta charset="utf-8"><style>*{margin:0;box-sizing:border-box}.s{position:relative;width:1920px;height:1080px;overflow:hidden;border-bottom:6px solid #888}aside{display:none}h2{font-weight:600}</style>' + pv)
