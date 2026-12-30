"""Turn RouterBench into logs and run the published test. Needs pandas: uv sync --group bench."""

import ast
import csv
import importlib
import json
import pickle
import time
from pathlib import Path

from . import backtest, logs, model

CHEAP, STRONG = "zero-one-ai/Yi-34B-Chat", "gpt-4-1106-preview"
KEEP = (0.9, 0.95, 0.98)
# The file is a pickle, which can run code. These are the only names it may load, all plain table parts.
ALLOWED = {("pandas.core.indexes.base", "_new_Index"), ("pandas.core.indexes.base", "Index"), ("pandas.core.indexes.range", "RangeIndex"),
           ("pandas.core.frame", "DataFrame"), ("pandas.core.internals.managers", "BlockManager"), ("pandas._libs.internals", "_unpickle_block"),
           ("numpy", "dtype"), ("numpy", "ndarray"), ("numpy.core.multiarray", "_reconstruct"), ("numpy.core.numeric", "_frombuffer"),
           ("builtins", "slice")}  # fmt: skip


class Safe(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) not in ALLOWED:
            raise pickle.UnpicklingError(f"{module}.{name} is not allowed in this file")
        return getattr(importlib.import_module(module), name)


def family(task):
    t = task.lower()
    if t.startswith("mmlu"):
        return "school and professional exams"
    if t.startswith("chinese"):
        return "Chinese language"
    return {"hellaswag": "finish the sentence", "grade-school-math": "math word problems", "arc-challenge": "science exam",
            "winogrande": "who does the pronoun mean", "mbpp": "write Python"}.get(t, "other small tasks")  # fmt: skip


def plain(prompt):
    """Prompts are stored as a printed list of messages."""
    try:
        v = ast.literal_eval(prompt)
    except (ValueError, SyntaxError):
        return prompt
    return "\n".join(map(str, v)) if isinstance(v, list) else str(v)


def convert(path, out, cheap=CHEAP, strong=STRONG):
    with open(path, "rb") as f:
        d = Safe(f).load()
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([*logs.COLUMNS, "task"])
        cols = ("prompt", cheap, strong, f"{cheap}|total_cost", f"{strong}|total_cost", "eval_name")
        for row in zip(*(d[c] for c in cols), strict=True):
            w.writerow([plain(row[0]), *map(float, row[1:5]), row[5]])
    return len(d)


def run(path, out):
    every, start = logs.read(path), time.time()
    late = [r for r in every if backtest.fold(r["prompt"], salt="test") == 0]
    early = [r for r in every if backtest.fold(r["prompt"], salt="test") != 0]
    names = ("routewise", "shortest", "by_task")

    seen, seen_table = backtest.held_out(early)  # cut-offs come from here, never from the test prompts
    router, table = model.fit(early), backtest.by_task(early)
    train = dict(zip(names, (seen, [backtest.shortest(r["prompt"]) for r in early], seen_table), strict=True))
    test = {"routewise": [model.worth(router, r["prompt"]) for r in late], "shortest": [backtest.shortest(r["prompt"]) for r in late], "by_task": [table(r) for r in late]}
    gain, extra = backtest.parts(late)
    cuts = {k: {n: backtest.pick_cut(train[n], early, k) for n in names} for k in KEEP}
    known = {
        "prompts": len(late),
        "curve": {n: backtest.captured(test[n], gain, extra, [i / 20 for i in range(21)]) for n in names},
        "captured": {n: backtest.captured(test[n], gain, extra) for n in names},
        "lead": {n: [backtest.lead(test["routewise"], test.get(n), late, s) for s in backtest.SHARES] for n in ("random", "shortest", "by_task")},
        "keep": {str(k): {n: backtest.replay(test[n], cuts[k][n], late) for n in names} for k in KEEP},
        "cheap": backtest.replay([0] * len(late), 1, late),
        "scores": [sum(r[k] for r in late) / len(late) for k in ("cheap", "strong")],
        "dollars_per_1000": [1000 * sum(r[k] for r in late) / len(late) for k in ("cheap_cost", "strong_cost")],
    }  # fmt: skip

    groups = [family(r["task"]) for r in every]
    rank, _ = backtest.held_out(every, lambda r: family(r["task"]))
    short = [backtest.shortest(r["prompt"]) for r in every]
    unseen = {}
    for g in sorted(set(groups)):
        i = [n for n, x in enumerate(groups) if x == g]
        part = [every[n] for n in i]
        a, b = ([v[n] for n in i] for v in (rank, short))
        ga, ex = backtest.parts(part)
        j = [n for n, r in enumerate(late) if family(r["task"]) == g]
        gl, el = backtest.parts([late[n] for n in j])
        unseen[g] = {"prompts": len(part), "scores": [sum(r[k] for r in part) / len(part) for k in ("cheap", "strong")], "routewise": backtest.captured(a, ga, ex), "shortest": backtest.captured(b, ga, ex),
                     "familiar": backtest.captured([test["routewise"][n] for n in j], gl, el), "lead": backtest.lead(a, b, part)}  # fmt: skip
    gain, extra = backtest.parts(every)
    results = {"models": [CHEAP, STRONG], "prompts": len(every), "fitted_on": len(early), "shares": backtest.SHARES, "known": known, "unseen": unseen,
               "unseen_all": {"routewise": backtest.captured(rank, gain, extra), "shortest": backtest.captured(short, gain, extra)}}  # fmt: skip
    router["cuts"] = {str(k): v["routewise"] for k, v in cuts.items()}
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    model.save(router, out / "router.json")
    (out / "results.json").write_text(json.dumps(results, indent=1) + "\n")
    print(f"done in {time.time() - start:.0f}s")
    return results
