import csv
import json
import os
import pickle
import random
import re
from pathlib import Path

import pytest

from routewise import backtest, demo, logs, model
from routewise.cli import main, verdict
from routewise.demo import DATA


def invented(n=900, seed=3, learnable=True):
    """Made-up logs: the strong model is better on 'proof' prompts only, or on a coin toss. Lengths tell nothing."""
    rng, out = random.Random(seed), []
    for i in range(n):
        hard = rng.random() < 0.4
        filler = " ".join(rng.choice(["red", "blue", "green", "tall", "small"]) for _ in range(rng.randint(5, 60)))
        word = ("proof" if hard else "recipe") if learnable else "thing"
        out.append({"prompt": f"{word} {filler} n{i}", "task": word, "cheap": 0.0 if hard else 1.0, "strong": 1.0, "cheap_cost": 0.0001, "strong_cost": 0.003})
    return out


def write(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([*logs.COLUMNS, "task"])
        w.writerows([r["prompt"], r["cheap"], r["strong"], r["cheap_cost"], r["strong_cost"], r["task"]] for r in rows)
    return str(path)


def test_words():
    assert model.words("Add 12 and 7, Bob's 詩句") == {"add", "0", "and", "bob", "s", "詩", "句"}


def test_router_learns_which_prompts_need_the_strong_model():
    m = model.fit(invented())
    assert model.judge(m, "proof red blue")[0] > 0.6 > 0.2 > model.judge(m, "recipe red blue")[0]
    assert model.reasons(m, "proof red")[0][0] == "proof"
    assert model.judge(m, "proof red")[1] == pytest.approx(0.0029, rel=0.1)


def test_captured_by_hand():
    gain, extra = [1, 0, 1, 0], [1, 1, 1, 1]
    assert backtest.captured([4, 1, 3, 2], gain, extra, (0.25, 0.5, 1)) == [0.5, 1, 1]
    assert backtest.captured([1, 2, 1, 2], gain, extra, (0.25, 0.5)) == [0, 0]
    assert backtest.captured([1, 1, 1, 1], gain, extra, (0.1, 0.5)) == pytest.approx([0.1, 0.5])  # all tied is the same as random


def test_costly_prompts_wait_when_they_gain_the_same():
    rows = [{"prompt": f"{'cheapish' if i % 2 else 'pricey'} n{i}", "task": "", "cheap": 0.5, "strong": 1.0, "cheap_cost": 0.0, "strong_cost": 0.001 if i % 2 else 0.05} for i in range(400)]
    m = model.fit(rows)
    assert model.worth(m, "cheapish") > 5 * model.worth(m, "pricey")


def test_cut_keeps_the_asked_share_and_no_more():
    data = [{"strong": 1.0, "cheap": c, "strong_cost": 1.0, "cheap_cost": 0.0} for c in (0.0, 0.0, 1.0, 1.0)]
    rank = [4, 3, 2, 1]
    cut = backtest.pick_cut(rank, data, 0.75)
    assert cut == 4 and backtest.replay(rank, cut, data) == {"quality": 0.75, "cost": 0.25, "sent": 0.25}
    assert backtest.replay(rank, backtest.pick_cut(rank, data, 0.5), data)["sent"] == 0


def test_prompts_are_scored_by_routers_that_never_saw_them(monkeypatch):
    seen, fit = [], model.fit
    monkeypatch.setattr(model, "fit", lambda rows: seen.append({r["prompt"] for r in rows}) or fit(rows))
    data = invented(300)
    data += data[:50]  # repeats of the same prompt must stay on one side
    backtest.held_out(data)
    assert len(seen) == backtest.FOLDS
    for k, prompts in enumerate(seen):
        assert prompts == {r["prompt"] for r in data if backtest.fold(r["prompt"]) != k}


def test_fit_and_route(tmp_path, capsys):
    out = str(tmp_path / "router.json")
    assert main(["fit", write(tmp_path / "l.csv", invented(3000)), "--out", out, "--keep", "0.95"]) == 0
    said = capsys.readouterr().out
    assert "Routing pays on these logs." in said
    kept = float(re.search(r"it kept ([\d.]+)%", said)[1])
    assert 93 < kept < 97
    assert main(["route", "--router", out, "proof red blue"]) == 0
    assert capsys.readouterr().out.startswith("strong")
    assert main(["route", "--router", out, "recipe red blue"]) == 0
    assert capsys.readouterr().out.startswith("cheap")
    assert main(["route", "--router", out, "zzz"]) == 0
    assert "nothing to go on" in capsys.readouterr().out


def test_it_says_when_routing_does_not_pay(tmp_path, capsys):
    assert main(["fit", write(tmp_path / "l.csv", invented(learnable=False)), "--out", str(tmp_path / "r.json")]) == 0
    assert "Don't use this router" in capsys.readouterr().out
    assert verdict([0.1, 0.3], [-0.1, 0.1]).startswith("Don't use this router. Sending the shortest")


@pytest.mark.parametrize("text, words", [("prompt,cheap_score\n", "needs the columns"), ("prompt,cheap_score,strong_score,cheap_cost,strong_cost\nhi,1,2,0,0\n", "record 1"),
                                         ("prompt,cheap_score,strong_score,cheap_cost,strong_cost\nhi,yes,1,0,0\n", "must be numbers"), ("prompt,cheap_score,strong_score,cheap_cost,strong_cost\nhi,0,1,0,1\n", "too few")])  # fmt: skip
def test_bad_logs_are_explained(tmp_path, capsys, text, words):
    (tmp_path / "l.csv").write_text(text)
    assert main(["fit", str(tmp_path / "l.csv")]) == 2
    assert words in capsys.readouterr().err


def test_logs_with_nothing_to_route_are_refused(tmp_path, capsys):
    rows = [r | {"strong": r["cheap"]} for r in invented()]
    assert main(["fit", write(tmp_path / "l.csv", rows), "--out", str(tmp_path / "r.json")]) == 2
    assert "no better" in capsys.readouterr().err


def test_only_plain_table_parts_load_from_the_pickle(tmp_path):
    from routewise.routerbench import Safe

    (tmp_path / "bad.pkl").write_bytes(pickle.dumps(print))
    with open(tmp_path / "bad.pkl", "rb") as f, pytest.raises(pickle.UnpicklingError, match="not allowed"):
        Safe(f).load()


def test_demo_is_self_contained_and_labelled(tmp_path, capsys):
    out = tmp_path / "index.html"
    assert main(["demo", "--out", str(out)]) == 0
    said, page = capsys.readouterr().out, out.read_text()
    assert "Recorded results" in said and "made-up prompts" in said and "never saw" in said
    assert "The examples are made up" in page and "/*DATA*/null" not in page
    assert not re.findall(r'(?:src|href)\s*=\s*["\']|url\(|@import|fetch\(|https?://', page)


def test_claims_match_the_results():
    r = json.loads((DATA / "results.json").read_text())
    k = r["known"]
    assert all(low > 0 for low, _ in k["lead"]["shortest"] + k["lead"]["random"])
    assert r["unseen_all"]["routewise"][1] < r["unseen_all"]["shortest"][1]
    assert abs(k["keep"]["0.95"]["routewise"]["quality"] - 0.95) < 0.005
    assert k["keep"]["0.95"]["routewise"]["cost"] < k["keep"]["0.95"]["shortest"]["cost"]


def test_no_prompts_are_shipped():
    assert {p.name for p in DATA.iterdir()} == {"page.html", "results.json", "router.json"}
    m = model.load(DATA / "router.json")
    assert all(model.words(w) == {w} for w in m["words"])
    assert len(demo.EXAMPLES) == 5


@pytest.mark.skipif("ROUTERBENCH" not in os.environ, reason="set ROUTERBENCH to routerbench_0shot.pkl to repeat the real run")
def test_published_results_repeat(tmp_path):
    assert main(["bench", os.environ["ROUTERBENCH"], "--logs", str(tmp_path / "l.csv"), "--out", str(tmp_path)]) == 0
    for name in ("results.json", "router.json"):
        assert json.loads((tmp_path / name).read_text()) == json.loads((Path(DATA) / name).read_text())
