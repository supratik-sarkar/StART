# StART

StART is for engineers who hand over a machine-learning model or accept one. It checks the model and keeps a record that shows if anyone changes a result later. It runs offline on your own machine, without an API key.

[![CI](https://github.com/supratik-sarkar/StART/actions/workflows/core-ci.yml/badge.svg)](https://github.com/supratik-sarkar/StART/actions/workflows/core-ci.yml)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/demo-dark.gif">
  <img src="docs/images/demo-light.gif" alt="Terminal recording. Model A scores AUC 0.73 and nothing is found. Model B scores 0.99 and a leakage check flags the column exit_survey_sent. One stored AUC is then changed and the ledger finds the edit." width="620">
</picture>

Model B looks better, but it reads the answer from a column that is empty in real use. StART finds such a column when it matches the answer 96% of the time or more: **150 of 150 made-up data sets flagged, and none of 50 clean ones.** Weaker copies slip through, see [Results](#results).

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="docs/images/panel-phone-dark.svg">
  <source media="(max-width: 600px)" srcset="docs/images/panel-phone-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/panel-dark.svg">
  <img src="docs/images/panel-light.svg" alt="Animated result. Eleven groups of 50 made-up data sets. Leaks that match the answer in up to 92% of rows are never flagged. At 94%, 4 of 50 are flagged, at 95%, 28 of 50, and from 96% every one, 150 of 150. No false alarms in 50 clean sets." width="860">
</picture>

```bash
git clone https://github.com/supratik-sarkar/StART.git && cd StART && make demo
```

You need Python 3.12 or newer. The first run installs into `.venv`.

## Use it on your data

Name the column your model predicts:

```bash
.venv/bin/start check customers.csv --target cancelled
```

This prints what was flagged, writes a report and a ledger, and prints the final hash to keep. The exit code is 1 on a failure or a leak, so it can stop a pipeline. Add `--score COLUMN` to check your model's scores too. From Python, use [`review_dataframes`](examples/your_own_data.py).

Do not use it to watch a model that is already running, to test a chatbot, or as the only reason to accept a model.

## How it works

```mermaid
flowchart TD
    D[Your table and model] --> C[Checks<br/>calculate every number]
    C --> L[(Ledger<br/>each record holds the hash<br/>of the one before)]
    L --> A[Agents<br/>explain the records]
    A --> G{Does every number<br/>point to a record?}
    G -->|yes| R[Report]
    G -->|no| A
```

Code calculates. Agents only explain, with fixed text or with a language model if you connect one. A section that states a number without a record is sent back once. If it fails again, fixed text replaces it.

## Results

**How strong must a leak be before it is noticed?** Each row is 50 made-up data sets of 2,000 customers. The [curve](docs/images/detection-light.png) has all eleven steps.

| The column matches the answer | Runs flagged | 95% interval |
|---|---:|---:|
| No such column | 0 of 50 | 0 to 7% |
| 90% of the time | **0 of 50** | 0 to 7% |
| 95% of the time | 28 of 50 | 42 to 69% |
| 96% of the time | 50 of 50 | 93 to 100% |

The checks use a fixed limit of 0.95, one column at a time. A short script of your own would find the same leaks. StART adds the other checks, the same way every time, and the record.

**Which edits to a finished ledger are caught?** 50 tries of each.

| Edit | Ledger alone | Ledger and a saved final hash |
|---|---:|---:|
| Change one number by 0.000001 | 50 | 50 |
| Turn a warning into a pass | 50 | 50 |
| Delete a record from the middle, or swap two | 50 | 50 |
| Cut records off the end | **0** | 50 |
| Change a number and recompute every hash | **0** | 50 |

So keep the final hash somewhere else, for example in the pull request that uses the model.

`make study` repeats both. The numbers are in [`docs/results/detection.json`](docs/results/detection.json).

## Limits

- It cannot tell that a column is filled in too late unless the column also looks suspicious in the data.
- `start review` does not run the leakage checks. Run `start check` first.
- The ledger shows changes. It does not prevent them or prove who wrote a record.
- Passing every check does not mean that a model is good. A person decides.
- The results above come from made-up data.
- Type checks cover the records and the core of the checks, not the whole package. [15 old tests](tests/quarantine.txt) are switched off, each with its reason.

## What is here

| Folder | What is in it |
|---|---|
| `src/start` | The package. Start with `evidence` (the ledger) and `tests` (the 79 checks). The [design page](docs/design.md#where-the-code-is) explains the rest |
| `examples` | Seven scripts and five [notebooks](examples/notebooks) |
| `docs` | [Design, workbench guide and results](docs/README.md) |
| `tests` | About 2,400 tests. `make test` runs them offline |
| `webapp` | A [browser workbench](docs/workbench.md). There is a [hosted copy](https://start-mrt-gateway.sapman.workers.dev), and `make web` starts one with demo data |
| `configs`, `data` | Settings, a small sample table and [stored benchmark records](docs/README.md#about-the-benchmark-report) |
| `scripts` | The study above, an installer and the checks that CI runs |

`start --help` lists every command, and `start list-tests` the checks. `make lint` runs the style and type checks.

Small fixes and new checks are welcome: see [CONTRIBUTING.md](CONTRIBUTING.md). To cite the software, use [CITATION.cff](CITATION.cff). Licensed under [Apache-2.0](LICENSE). StART stands for Standardized Agentic Reusable Tests.
