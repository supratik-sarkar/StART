# The browser workbench

The workbench does in a browser what `start workflow` does in a terminal: choose data, look at the plan, run it, read the stored results.

- [Hosted copy](https://start-mrt-gateway.sapman.workers.dev). It needs no account and no key. It is a small shared server and may ask you to wait.
- `make web` starts a local copy with made-up demo data (Node 20 is needed). It shows the screens, not real results.

## One run, step by step

1. **Engineering objective.** Write what you want to know, for example: *Check a small neural network on made-up data and show how sensitive it is.*
2. **Execution mode.** Choose **Deterministic Run**. It makes no language-model calls.
3. **Domain / executable workflow.** Choose **Deep Learning Diagnostics**.
4. **Canonical execution dataset.** Choose **Synthetic Tabular Neural Latent Benchmark**: 500 made-up rows with a fixed seed.
5. **Build plan.** The steps are listed. Nothing has run yet.
6. **Accept & execute plan.** The checks run and every result is stored.
7. Read the results. Each number belongs to a stored record.

## Other buttons

| Button | What it does |
|---|---|
| Capability & evaluation catalog | Lists every check the server has |
| Rerun | Runs the same setup again |
| Compare runs | Puts two runs next to each other. It needs at least two |
| Pinned records | Results you marked |
| New workspace | Starts again with an empty form |

## Questions

**The AI provider says Offline.** Then no language model is connected. The checks do not need one.

**It says there are too many requests.** Wait a minute and try once more. The checks did not fail.

**The run button does nothing.** An objective, a workflow and a data set are all needed before a plan can be built.
