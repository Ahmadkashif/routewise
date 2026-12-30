"""Learn from logs which prompts a cheap model handles, and test if routing pays."""

import argparse
import sys
import time

from . import __version__, backtest, logs, model

LEAST = 500


def main(argv=None):
    parser = argparse.ArgumentParser(prog="routewise", description=__doc__)
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("demo", help="show the recorded test results and route made-up prompts, offline")
    p.add_argument("--out", default="demo/index.html")
    p = sub.add_parser("fit", help="learn a router from your logs, and test it on prompts it has not seen")
    p.add_argument("logs", help=f"CSV with {', '.join(logs.COLUMNS)} and, if you have it, task")
    p.add_argument("--keep", type=float, default=0.95, help="share of the strong model's total score to keep")
    p.add_argument("--out", default="router.json")
    p = sub.add_parser("route", help="pick a model for one prompt; reads standard input without a prompt")
    p.add_argument("prompt", nargs="?")
    p.add_argument("--router", required=True)
    p = sub.add_parser("bench", help="repeat the RouterBench test, needs pandas")
    p.add_argument("pickle")
    p.add_argument("--logs", default="data/raw/logs.csv", help="where to write the converted logs")
    p.add_argument("--out", default="data/model")
    args = parser.parse_args(argv)
    try:
        if args.command == "demo":
            from . import demo

            start = time.time()
            print(demo.run(args.out))
            print(f"wrote {args.out} in {time.time() - start:.1f}s")
        elif args.command == "fit":
            fit(args)
        elif args.command == "route":
            route(args)
        else:
            from . import routerbench

            print(f"{routerbench.convert(args.pickle, args.logs)} prompts converted")
            routerbench.run(args.logs, args.out)
    except ImportError as e:
        print(f"routewise: this command needs pandas ({e}). Run uv sync --group bench", file=sys.stderr)
        return 2
    except (ValueError, OSError) as e:
        print(f"routewise: {e}", file=sys.stderr)
        return 2
    return 0


def verdict(over_random, over_shortest):
    if over_random[0] <= 0:
        return "Don't use this router. It is not clearly better than sending prompts at random."
    if over_shortest[0] <= 0:
        return "Don't use this router. Sending the shortest prompts to the strong model does about as well, or better."
    return "Routing pays on these logs."


def fit(args):
    if not 0 < args.keep <= 1:
        raise ValueError("--keep must be above 0 and at most 1")
    data = logs.read(args.logs)
    if len(data) < LEAST:
        raise ValueError(f"{len(data)} logged prompts is too few to test a router. Collect at least {LEAST}")
    gain, extra = backtest.parts(data)
    backtest.captured(gain, gain, extra)  # refuses logs with nothing to route before the slow part
    rank, _ = backtest.held_out(data)
    short = [backtest.shortest(r["prompt"]) for r in data]
    a, b = backtest.lead(rank, None, data), backtest.lead(rank, short, data)
    print(f"Tested on {len(data):,} logged prompts, each scored by a router that had not seen it.\n")
    print("Share of the strong model's lead won back by spending 25% of its extra cost:")
    for name, r in (("routewise", rank), ("shortest first", short)):
        print(f"  {name:<16}{backtest.captured(r, gain, extra, (0.25,))[0]:>6.0%}")
    print(f"  {'at random':<16}{0.25:>6.0%}")
    print(f"95% interval of the gain: {a[0]:+.0%} to {a[1]:+.0%} over random, {b[0]:+.0%} to {b[1]:+.0%} over shortest first.\n")
    got = backtest.honest_replay(rank, data, args.keep)
    print(f"Asked to keep {args.keep:.0%} of the strong model's score, it kept {got['quality']:.1%} at {got['cost']:.0%} of the cost, sending it {got['sent']:.0%} of prompts.")
    print(verdict(a, b))
    m = model.fit(data)
    cut = backtest.pick_cut(rank, data, args.keep)
    m["cut"] = max(-1e12, min(1e12, cut))
    model.save(m, args.out)
    print(f"Wrote {args.out}. It is only tested for the kinds of prompts in these logs.")


def route(args):
    m = model.load(args.router)
    if "cut" not in m:
        raise ValueError(f"{args.router} has no cut-off. Make one with routewise fit")
    prompt = sys.stdin.read() if args.prompt is None else args.prompt
    gain, extra, known = model.judge(m, prompt)
    strong, cheap = model.reasons(m, prompt)
    if not known:
        print("strong  (no word of this prompt was in the logs, so the router has nothing to go on)")
        return
    print(f"{'strong' if gain / extra >= m['cut'] else 'cheap'}  expected gain {gain:+.2f} in score for ${extra:.5f} more")
    print(f"words for the strong model: {', '.join(strong) or 'none'}. For the cheap one: {', '.join(cheap) or 'none'}")
