"""The demo: recorded RouterBench results, and the fitted router on made-up prompts."""

import json
from pathlib import Path

from . import model

DATA = Path(__file__).parent / "data"
CHOICE = '\nPrint only a single choice from "A" or "B" or "C" or "D" without explanation. Answer:'
EXAMPLES = [
    ("Exam question", "Please answer with the letter of the correct answer.\n\nWhich gas do plants take in to make sugar?\nA) Oxygen\nB) Carbon dioxide\nC) Helium\nD) Neon" + CHOICE),
    ("Finish a sentence", "A woman is standing on a ladder beside a wall. she\nA) eats the ladder with a spoon.\nB) dips a brush in paint and starts at the top.\nC) swims to the other side.\nD) is a tall wall." + CHOICE),
    ("Python function", "Write a function to count how many words in a list start with a given letter."),
    ("Chinese poem", "请写出这首诗的下一句，并说明作者。"),
    ("Long math problem", "TASK: Solve the following grade school math problem and provide a numerical answer.\n" + "Question: A baker has 12 trays with 8 rolls on each tray. 5 rolls burn. How many rolls are left?\nAnswer: Let's think step by step. 12 times 8 is 96. 96 minus 5 is 91. The answer is 91.\n" * 6 + "Question: Mia has 4 boxes with 9 pens each and gives away 7 pens. How many pens are left?\nAnswer: Let's think step by step."),
]  # fmt: skip


def run(out):
    router, r = model.load(DATA / "router.json"), json.loads((DATA / "results.json").read_text())
    k = r["known"]
    page = (DATA / "page.html").read_text()
    picks = []
    for name, text in EXAMPLES:
        gain, extra, _ = model.judge(router, text)
        picks.append({"name": name, "text": text, "gain": gain, "extra": extra})
    blob = json.dumps({"router": router, "results": r, "examples": picks}, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page.replace("/*DATA*/null", blob), encoding="utf-8")
    lines = ["Recorded results of the held-out test (not recomputed here).",
             f"{k['prompts']:,} RouterBench prompts, cheap model Yi-34B, strong model GPT-4 (November 2023).", "",
             "Share of the strong model's lead won back, by share of its extra cost spent",
             f"{'':<18}{'10%':>6}{'25%':>6}{'50%':>6}"]  # fmt: skip
    for key, name in (("routewise", "routewise"), ("by_task", "table by task"), ("shortest", "shortest first")):
        lines.append(f"{name:<18}" + "".join(f"{v:>6.0%}" for v in k["captured"][key]))
    u = r["unseen_all"]
    lines += ["", f"On kinds of task it never saw, at 25%: routewise {u['routewise'][1]:.0%}, shortest first {u['shortest'][1]:.0%}.", "",
              "Routed now: made-up prompts, set to keep 95% of the strong model's score."]  # fmt: skip
    cut = router["cuts"]["0.95"]
    lines += [f"  {'strong' if p['gain'] / p['extra'] >= cut else 'cheap':<8}{p['name']:<20}gain {p['gain']:+.2f} for ${p['extra']:.5f} more" for p in picks]
    return "\n".join(lines)
