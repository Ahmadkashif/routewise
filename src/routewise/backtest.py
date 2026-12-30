"""Replay logged prompts under a rule: how much quality it keeps and what it costs."""

import random
import zlib
from bisect import bisect_right

from . import model

FOLDS = 5
SHARES = (0.1, 0.25, 0.5)


def fold(prompt, k=FOLDS, salt="fold"):
    """The same prompt always lands in the same part, so a repeat can't sit on both sides."""
    return zlib.crc32(f"{salt}{prompt}".encode()) % k


def shortest(prompt):
    return 1 / (1 + len(prompt))


def by_task(logs):
    """The table rule: each task's average gain over its average extra cost."""
    total = {}
    for r in logs:
        for key in (r["task"], None):
            t = total.setdefault(key, [0.0, 0.0])
            t[0] += r["strong"] - r["cheap"]
            t[1] += r["strong_cost"] - r["cheap_cost"]
    table = {k: g / c if c > 0 else 0.0 for k, (g, c) in total.items()}
    return lambda r: table.get(r["task"], table[None])


def captured(rank, gain, extra, shares=SHARES):
    """Spend a share of the extra cost on the top-ranked prompts: what share of the strong model's lead comes back?

    Prompts that tie are taken together, in proportion. Sending at random returns the same share as is spent.
    """
    lead, bill = sum(gain), sum(extra)
    if lead <= 0 or bill <= 0:
        raise ValueError("the strong model is no better, or no dearer, on these prompts")
    order = sorted(range(len(rank)), key=lambda i: -rank[i])
    spent, won, x, y, i = [0.0], [0.0], 0.0, 0.0, 0
    while i < len(order):
        j = i
        while j < len(order) and rank[order[j]] == rank[order[i]]:
            x += extra[order[j]]
            y += gain[order[j]]
            j += 1
        spent.append(x / bill)
        won.append(y / lead)
        i = j
    out = []
    for s in shares:
        k = min(max(bisect_right(spent, s), 1), len(spent) - 1)
        a, b = spent[k - 1], spent[k]
        out.append(won[k - 1] + (won[k] - won[k - 1]) * ((s - a) / (b - a) if b > a else 0))
    return out


def parts(logs):
    return [r["strong"] - r["cheap"] for r in logs], [r["strong_cost"] - r["cheap_cost"] for r in logs]


def pick_cut(rank, logs, keep):
    """The highest cut-off that keeps this share of the strong model's total score on these logs."""
    goal = keep * sum(r["strong"] for r in logs)
    have = sum(r["cheap"] for r in logs)
    if have >= goal:
        return float("inf")
    order = sorted(range(len(logs)), key=lambda i: -rank[i])
    for n, i in enumerate(order):
        have += logs[i]["strong"] - logs[i]["cheap"]
        if have >= goal and (n + 1 == len(order) or rank[order[n + 1]] < rank[i]):
            return rank[i]
    return float("-inf")


def replay(rank, cut, logs):
    """What a cut-off would have done: shares of the strong model's score and cost, and how many prompts went to it."""
    up = [x >= cut for x in rank]
    score = sum(r["strong"] if u else r["cheap"] for r, u in zip(logs, up, strict=True))
    cost = sum(r["strong_cost"] if u else r["cheap_cost"] for r, u in zip(logs, up, strict=True))
    return {"quality": score / sum(r["strong"] for r in logs), "cost": cost / sum(r["strong_cost"] for r in logs), "sent": sum(up) / len(up)}


def held_out(logs, group=lambda r: fold(r["prompt"])):
    """Rank every prompt with routers that never saw its part."""
    groups = [group(r) for r in logs]
    rank, table = [0.0] * len(logs), [0.0] * len(logs)
    for g in sorted(set(groups)):
        rest = [r for r, k in zip(logs, groups, strict=True) if k != g]
        m, t = model.fit(rest), by_task(rest)
        for i, k in enumerate(groups):
            if k == g:
                rank[i], table[i] = model.worth(m, logs[i]["prompt"]), t(logs[i])
    return rank, table


def honest_replay(rank, logs, keep):
    """Replay with each part's cut-off picked on the other parts."""
    where = [fold(r["prompt"]) for r in logs]
    up = [False] * len(logs)
    for g in set(where):
        rest = [i for i, k in enumerate(where) if k != g]
        cut = pick_cut([rank[i] for i in rest], [logs[i] for i in rest], keep)
        for i, k in enumerate(where):
            up[i] = rank[i] >= cut if k == g else up[i]
    return replay([1 if u else 0 for u in up], 1, logs)


def lead(a, b, logs, share=0.25, rounds=300, seed=9):
    """95% interval for how much more of the lead ranking `a` captures than `b`, resampling prompts. b=None is random."""
    gain, extra = parts(logs)
    rng, out, n = random.Random(seed), [], len(logs)
    for _ in range(rounds):
        k = rng.choices(range(n), k=n)
        g, e = [gain[i] for i in k], [extra[i] for i in k]
        try:
            other = share if b is None else captured([b[i] for i in k], g, e, (share,))[0]
            out.append(captured([a[i] for i in k], g, e, (share,))[0] - other)
        except ValueError:
            continue
    if len(out) < rounds / 2:
        raise ValueError("the strong model's lead on these prompts is too small to test routing")
    out.sort()
    return [out[int(0.025 * len(out))], out[int(0.975 * len(out))]]
