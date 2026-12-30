# routewise

Many apps send every request to one expensive language model, though a cheap one would answer many of them just as well. routewise learns from your logs which prompts need the expensive one, and tests whether routing would have paid before you switch it on.

![The demo page](demo/screenshot.png)

## Quick start

```sh
uv run routewise demo      # offline, writes demo/index.html
uv run pytest
```

With your own logs, a CSV with the columns `prompt, cheap_score, strong_score, cheap_cost, strong_cost`:

```sh
uv run routewise fit logs.csv --keep 0.95 --out router.json
uv run routewise route --router router.json "Summarise this email"
```

Scores go from 0 to 1 and costs are in dollars. You need at least 500 prompts answered by both models.

## How it works

1. **Two small linear models** look at the words and the length of a prompt. One predicts how much better the strong model will score. The other predicts how much more it will cost.
2. **Prompts are ranked** by expected gain for each extra dollar. The top ones go to the strong model.
3. **The cut-off** is the highest one that keeps the share of quality you asked for, on prompts the router had not seen.
4. **The replay** compares the router with sending prompts at random and with sending the shortest first. If the router is not clearly better, it tells you not to use it.

It is plain Python with no other packages, and no language model is called.

## Measured results

RouterBench holds the scores and costs of 11 models on the same 36,497 prompts. Here the cheap model is Yi-34B and the strong one is GPT-4, both from late 2023. The router was fitted on 29,127 prompts and tested on 7,370 others.

| Asked to keep | routewise | Table of task averages | Shortest prompts first |
|---|---|---|---|
| 90% of GPT-4's score | 90.6% at 14% of the cost | 90.0% at 15% | 89.1% at 19% |
| 95% | **95.0% at 24%** | 96.2% at 38% | 94.4% at 27% |
| 98% | 98.6% at 63% | 97.2% at 46% | 97.9% at 73% |

Yi-34B alone keeps 83% of the score at 6% of the cost.

Another view, at equal spending: use 25% of the extra cost, and see how much of GPT-4's lead comes back. routewise wins back 78%, shortest first 70%, the task table 67% and random 25%. The gain over shortest first is 8 points (95% interval 5.5 to 11).

### On kinds of task it never saw, don't trust it

With each of eight families of tasks hidden in turn, routewise wins back 66% and shortest first 72%. It was clearly worse on sentence completion (62% against 78%). On most exam and math prompts the two are about equal. Much of what the router learns is what kind of task a prompt is, so it has to be fitted on logs like your own traffic.

## Limits

- **The models and prices are from 2023.** The savings above are not today's savings. The method is what carries over.
- Most of RouterBench is exam questions with one right answer. Chat and long writing are a small part of it.
- You need both models' answers scored on the same prompts. Getting good scores is the hard part, and this does not help with it.
- "Shortest first" does well here because long prompts cost more and gain little in this mix. That may not hold for your traffic, and the replay will tell you.
- The 98% goal spends more than it has to: the task table gets close to it for less.
- The test prompts were scored twice. The first run missed its quality goals (86.6% when asked for 90%). The cause, a step size that stayed too large, was found and fixed on the fitting prompts alone, and then the test was run again.

## Data

[RouterBench](https://huggingface.co/datasets/withmartian/routerbench), from the paper by Hu and others, [arXiv:2403.12031](https://arxiv.org/abs/2403.12031). Its prompts and answers are not in this repo. Its dataset page names no licence: see [DATA_LICENSES.md](DATA_LICENSES.md). The code is under the [MIT licence](LICENSE).

To repeat the test (about 100 MB to download, under two minutes to run):

```sh
curl -L -o routerbench_0shot.pkl https://huggingface.co/datasets/withmartian/routerbench/resolve/784021482c3f320c6619ed4b3bb3b41a21424fcb/routerbench_0shot.pkl
uv run --group bench routewise bench routerbench_0shot.pkl --logs logs.csv
```

The file is a Python pickle, a format that can run code when opened. routewise opens it with a reader that allows only plain table parts.
