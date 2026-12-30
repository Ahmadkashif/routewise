"""Two small linear models over the words of a prompt: how much better the strong model does, and how much more it costs."""

import json
import math
import random
import re
from collections import Counter

WORD = re.compile(r"[a-z]+|[0-9]|[^\x00-\x7f]")
LEAST_PROMPTS = 20
EPOCHS = 6
DECAY = 1e-3


def words(prompt):
    """The distinct words. Every digit counts as 0, and each non-English character stands alone."""
    return {"0" if w in "0123456789" else w for w in WORD.findall(prompt.lower())}


def size(prompt):
    return math.log(1 + len(prompt)) - 6


def encode(vocab, prompt):
    """Word numbers, then the weight each one carries, so long prompts don't count for more."""
    ids = [vocab[w] for w in words(prompt) if w in vocab]
    return sorted(ids), 1 / math.sqrt(len(ids) or 1)


def descend(rows, target, width, seed=9, rate=0.5):
    """Squared loss by stochastic steps whose rate falls to zero, so two fits on similar logs agree. Returns word weights, a size weight and a start."""
    mean = sum(target) / len(target)
    w, scale, slope, start = [0.0] * width, 1.0, 0.0, mean
    order, rng, step = list(range(len(rows))), random.Random(seed), 0
    for _ in range(EPOCHS):
        rng.shuffle(order)
        for i in order:
            ids, v, long = rows[i]
            lr = rate * (1 - step / (EPOCHS * len(rows)))
            step += 1
            miss = start + slope * long + scale * v * sum(map(w.__getitem__, ids)) - target[i]
            scale *= 1 - lr * DECAY
            start -= 0.02 * lr * miss
            slope -= 0.05 * lr * miss * long
            move = lr * miss * v / scale
            for j in ids:
                w[j] -= move
    return [x * scale for x in w], slope, start


def fit(logs):
    """The router: what each word says about the gain, and about the log of the extra cost."""
    count = Counter(w for r in logs for w in words(r["prompt"]))
    vocab = {w: i for i, w in enumerate(sorted(w for w, n in count.items() if n >= LEAST_PROMPTS))}
    rows = [(*encode(vocab, r["prompt"]), size(r["prompt"])) for r in logs]
    extra = [r["strong_cost"] - r["cheap_cost"] for r in logs]
    up = sorted(x for x in extra if x > 0)
    if not up:
        raise ValueError("the strong model never costs more than the cheap one, so there is nothing to save")
    floor = up[len(up) // 50]
    gain = descend(rows, [r["strong"] - r["cheap"] for r in logs], len(vocab))
    cost = descend(rows, [math.log(max(x, floor)) for x in extra], len(vocab))
    return {"words": {w: [round(gain[0][i], 4), round(cost[0][i], 4)] for w, i in vocab.items()},
            "size": [round(gain[1], 5), round(cost[1], 5)], "start": [round(gain[2], 5), round(cost[2], 5)]}  # fmt: skip


def judge(model, prompt):
    """(expected gain in score, expected extra cost in dollars, known words)."""
    known = [w for w in sorted(words(prompt)) if w in model["words"]]
    v, s = 1 / math.sqrt(len(known) or 1), size(prompt)
    g, c = (model["start"][k] + model["size"][k] * s + v * sum(model["words"][w][k] for w in known) for k in (0, 1))
    return g, math.exp(c), known


def worth(model, prompt):
    """Expected gain for each extra dollar. The router sends the prompts with the most to the strong model."""
    g, c, _ = judge(model, prompt)
    return g / c


def reasons(model, prompt, top=4):
    """The words that pushed hardest toward the strong model, and toward the cheap one."""
    known = judge(model, prompt)[2]
    ranked = sorted(known, key=lambda w: model["words"][w][0])
    return [w for w in reversed(ranked) if model["words"][w][0] > 0][:top], [w for w in ranked if model["words"][w][0] < 0][:top]


def save(model, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(model, f, ensure_ascii=False, separators=(",", ":"))


def load(path):
    with open(path, encoding="utf-8") as f:
        m = json.load(f)
    if not {"words", "size", "start"} <= set(m):
        raise ValueError(f"{path} is not a routewise router")
    return m
