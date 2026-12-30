"""Read logged outcomes: the same prompts answered by a cheap and a strong model."""

import csv
import math
import sys

COLUMNS = ("prompt", "cheap_score", "strong_score", "cheap_cost", "strong_cost")


def read(path):
    """[{prompt, task, cheap, strong, cheap_cost, strong_cost}]. Scores are 0 to 1, costs are in dollars."""
    csv.field_size_limit(min(sys.maxsize, 2**31 - 1))
    out = []
    with open(path, newline="", encoding="utf-8-sig") as f:
        r = csv.DictReader(f)
        lost = [c for c in COLUMNS if c not in (r.fieldnames or [])]
        if lost:
            raise ValueError(f"{path} needs the columns {', '.join(lost)}")
        for n, row in enumerate(r, 1):
            try:
                a, b, c, d = (float(row[k]) for k in COLUMNS[1:])
            except (TypeError, ValueError):
                raise ValueError(f"{path} record {n}: scores and costs must be numbers") from None
            if not (0 <= a <= 1 and 0 <= b <= 1) or not (0 <= c < math.inf and 0 <= d < math.inf):
                raise ValueError(f"{path} record {n}: scores go from 0 to 1 and costs can't be negative")
            out.append({"prompt": row["prompt"], "task": row.get("task") or "", "cheap": a, "strong": b, "cheap_cost": c, "strong_cost": d})
    return out
