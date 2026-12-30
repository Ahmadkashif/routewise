# Data sources and terms

The MIT licence covers the code only.

- **Source:** RouterBench, by Qitian Jason Hu and others (Martian and others), https://huggingface.co/datasets/withmartian/routerbench, file `routerbench_0shot.pkl`, revision `784021482c3f320c6619ed4b3bb3b41a21424fcb`.
- **How fetched:** 2026-12-31, one download from the public link, no account needed, with a generic client name.
- **Terms: the dataset page names no licence.** It says the data is "designed to be used with Martian's routerbench package for training and evaluating various model routing methods", which is what is done here. The paper (https://arxiv.org/abs/2403.12031) states no terms for the data. The authors' code repository is under the MIT licence, but it does not say that this covers the data. All read 2026-12-31.
- **What it is made of:** prompts from public benchmarks such as MMLU, HellaSwag, GSM8K, ARC, WinoGrande and MBPP, each with its own terms, and answers from 11 language models.
- **In this repo:** no prompts and no answers, because nothing gives a right to pass them on. `router.json` holds single words that appear in at least 20 prompts, each with two fitted weights. `results.json` holds summary scores.
- The prompts in the demo and the tests are made up.

The authors of RouterBench do not endorse this project.
