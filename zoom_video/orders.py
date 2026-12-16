"""Ask a multiple-choice question with its options in several orders and add up the probabilities, so that no letter is favoured.
The pictures come first in the prompt, so the extra orders only add the question text (the rest is reused from the cache)."""
import math
import re

from vllm import SamplingParams
from vllm.sampling_params import StructuredOutputsParams

LINE = re.compile(r"^\(([A-K])\) (.*)$", re.M)


def expand(prompt, k):
    """[(prompt, {shown letter: original letter})] for k cyclic orders (the first is the original); only [(prompt, None)] if there are no listed options."""
    m = list(LINE.finditer(prompt))
    if len(m) < 2 or k < 2:
        return [(prompt, None)]
    L, T, out = [x.group(1) for x in m], [x.group(2) for x in m], []
    for s in sorted({round(i * len(L) / k) % len(L) for i in range(k)}):
        p = prompt
        for i in range(len(m) - 1, -1, -1):                 # from the back, so earlier positions stay valid
            p = p[:m[i].start()] + f"({L[i]}) {T[(i + s) % len(L)]}" + p[m[i].end():]
        out.append((p, {L[i]: L[(i + s) % len(L)] for i in range(len(L))}))
    return out


def sp(letters):
    return SamplingParams(temperature=0.0, max_tokens=2, logprobs=20, structured_outputs=StructuredOutputsParams(choice=list(letters)))


def dist(o):
    """Probability of every letter at the first answer token."""
    d = {}
    for v in o.outputs[0].logprobs[0].values():
        t = (v.decoded_token or "").strip()
        d[t] = d.get(t, 0) + math.exp(v.logprob)
    return d


def combine(outs, maps):
    """Summed probability of the original letters -> (letter, share, {letter: share})."""
    tot = {}
    for o, mp in zip(outs, maps):
        d = dist(o)
        for shown, orig in mp.items():
            tot[orig] = tot.get(orig, 0) + d.get(shown, 0) / len(maps)
    p = max(tot, key=tot.get)
    return p, tot[p], {a: round(b, 5) for a, b in tot.items()}
