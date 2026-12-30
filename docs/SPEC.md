# routewise: what it must do

**User:** a developer whose app sends every request to one expensive language model, and who has logged how a cheaper one did on the same requests.

**Core idea:** learn from those logs which prompts the cheap model handles, then replay the logs to show whether routing would have paid.

## Criteria

1. From a CSV of prompts with scores and costs for two models, it learns a router from the words of the prompt alone.
2. Every replayed prompt is scored by a router that never saw it, and repeats of a prompt stay on one side.
3. The replay is compared with sending prompts at random and with sending the shortest first. If the router is not clearly better, it says not to use it.
4. The user names the share of the strong model's score to keep. The kept share and the cost are measured on held-out prompts.
5. It is tested on RouterBench twice: on new prompts of known tasks, and on whole families of tasks it never saw.
6. Bad or unusable logs are refused with a clear message.
7. The demo runs offline, writes one self-contained page, and labels what is recorded and what is made up.

## Out of scope

Calling models, scoring answers, more than two models at once, latency, and any promise for prompts unlike the logs.
