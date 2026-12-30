# Status: done

- **Tests:** `uv run pytest` in a clean copy: `17 passed, 1 skipped in 2.43s`. The skipped test repeats the whole RouterBench run; with `ROUTERBENCH=data/raw/routerbench_0shot.pkl` set it passed on 2026-12-31 and gave the shipped files exactly.
- **Demo:** `uv run routewise demo` (offline, under a second, writes `demo/index.html`). Looked at in desktop and phone widths.

| Criterion | Evidence (`tests/test_routewise.py`) |
|---|---|
| 1. Learns from logs | `test_router_learns_which_prompts_need_the_strong_model`, `test_costly_prompts_wait_when_they_gain_the_same` |
| 2. Unseen prompts only | `test_prompts_are_scored_by_routers_that_never_saw_them` |
| 3. Says when not to route | `test_it_says_when_routing_does_not_pay`, `test_captured_by_hand` |
| 4. Quality goal | `test_cut_keeps_the_asked_share_and_no_more`, `test_fit_and_route` |
| 5. RouterBench, twice | `src/routewise/data/results.json`, `test_claims_match_the_results`, `test_published_results_repeat` |
| 6. Bad logs refused | `test_bad_logs_are_explained`, `test_logs_with_nothing_to_route_are_refused` |
| 7. Demo | `test_demo_is_self_contained_and_labelled` |

## Known gaps

- On kinds of task it never saw, it does worse than sending the shortest prompts first.
- Models and prices are from 2023.
- The dataset page names no licence, so no prompts or answers are in the repo.
