# StART

Check a machine-learning model, and keep a record of every result that shows if anyone changes it later.

[![CI](https://github.com/supratik-sarkar/StART/actions/workflows/core-ci.yml/badge.svg)](https://github.com/supratik-sarkar/StART/actions/workflows/core-ci.yml)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/demo-dark.gif">
  <img src="docs/images/demo-light.gif" alt="Terminal recording. Model A scores AUC 0.73 and nothing is found. Model B scores 0.99 and a leakage check flags the column exit_survey_sent. One stored AUC is then changed and the ledger finds the edit." width="620">
</picture>

StART stands for Standardized Agentic Reusable Tests. [Try it in the browser](https://start-mrt-gateway.sapman.workers.dev), or [watch the older walkthrough video](https://github.com/supratik-sarkar/StART/releases/download/v6.0.2/StART_v6.0.2_Zero_Cost_Demo_Master.mp4).

## Why this matters

A model with a surprisingly good score is often reading the answer from a column it will not have in real use. This is called leakage. A report may miss it, or somebody may tidy the number afterwards.

StART runs the same set of checks on every model. Code calculates every number. A language model, if you connect one, may only explain the results, and each sentence with a number in it must point to a recorded result.

## Results

**How strong must a leak be before it is noticed?** Each point is 50 made-up data sets of 2,000 customers.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/detection-dark.png">
  <img src="docs/images/detection-light.png" alt="Line chart. Leaks that match the answer up to 92 percent of the time are never flagged. At 95 percent, 56 percent of runs are flagged. From 96 percent upwards every run is flagged. With no leak, 0 of 50 runs are flagged." width="620">
</picture>

A column that copies the answer 96% of the time or more was always flagged, and clean data never was. A column that copies it 90% of the time was always **missed**. The checks use a fixed limit of 0.95, which catches blatant leaks and lets weaker ones through.

**Which edits to a finished ledger are caught?** 50 tries of each.

| Edit | Ledger alone | Ledger and a saved final hash |
|---|---:|---:|
| Change one number by 0.000001 | 50 of 50 | 50 of 50 |
| Turn a warning into a pass | 50 of 50 | 50 of 50 |
| Delete a record from the middle | 50 of 50 | 50 of 50 |
| Swap two records | 50 of 50 | 50 of 50 |
| Cut records off the end | **0 of 50** | 50 of 50 |
| Change a number and recompute every hash | **0 of 50** | 50 of 50 |

So keep the final hash somewhere else, for example in the pull request that uses the model. `start check` prints it.

Source for both: [`docs/results/detection.json`](docs/results/detection.json), from [`scripts/detection_study.py`](scripts/detection_study.py).

## Quick start

You need Python 3.12 or newer. The first run installs into `.venv`; after that it works offline and needs no API key.

```bash
git clone https://github.com/supratik-sarkar/StART.git
cd StART
make demo
```

```text
Model A   AUC 0.73   26 checks
  leakage  nothing found
Model B   AUC 0.99   26 checks
  leakage  FLAGGED
  why      exit_survey_sent alone nearly gives the answer
...
Every result is stored.   Ledger intact
Now change one AUC from 0.73 to 0.95.
  Edit found: EV-9ce118041b66
```

On your own table, name the column your model predicts:

```bash
.venv/bin/start check customers.csv --target cancelled
```

It prints what was flagged, writes a report and a ledger, and prints the final hash to keep. The exit code is 1 on a failure or a leak, so it can stop a pipeline. Add `--score COLUMN` to check your model's scores too. From Python, use `review_dataframes`, as in [`examples/your_own_data.py`](examples/your_own_data.py).

## How it works

```mermaid
flowchart TD
    D[Data and model] --> P[Plan<br/>which checks to run]
    P --> C[Checks<br/>calculate the numbers]
    C --> L[(Ledger<br/>one hash chain)]
    L --> A[Agents<br/>explain, with citations]
    A --> G{Citation check}
    G -->|every number is backed| R[Report and seal]
    G -->|a citation is wrong| A
```

Every record holds the hash of the one before it, so a change in the middle breaks everything after it:

```mermaid
sequenceDiagram
    participant C as Check
    participant L as Ledger
    participant V as Anyone, later
    C->>L: result 1
    L->>L: hash 1 = sha256(start + result 1)
    C->>L: result 2
    L->>L: hash 2 = sha256(hash 1 + result 2)
    V->>L: replay
    L-->>V: intact, or the first record that does not fit
```

The [design page](docs/design.md) covers the agents, the policy step, the seal and the browser workbench.

## Commands

| Command | What it does | What you get |
|---|---|---|
| `make demo` or `start demo` | Runs the story above | Two reports and a ledger |
| `start check FILE --target COLUMN` | Checks your table for leakage and other data problems | Flags, a report, a ledger and its final hash |
| `start review` | Guides you through building and reviewing a model | Dashboard, transcript and sealed evidence |
| `start list-tests` | Lists every check | JSON |
| `start attest replay LEDGER` | Recomputes the hash chain | Intact, or where it breaks |
| `start doctor` | Shows what is installed | A table |
| `make study` | Repeats the measurements above | `docs/results/detection.json` and the chart |
| `make web` | Starts the browser workbench | <http://127.0.0.1:4173>, with a [short guide](docs/WORKBENCH_CHEATSHEET.md) |
| `make test` | Runs the offline test suite | About 2,000 tests |

There are also checks for deep-learning models, rankings, factor models and portfolios.

## Limits

- It finds the leaks shown above. It cannot tell that a column is filled in too late unless the column also looks suspicious in the data.
- `start review` does not run the leakage checks. Run `start check` on the data first.
- The ledger shows changes. It does not stop them, and it does not prove who wrote a record.
- Passing every check does not mean that a model is good. A person still decides.
- The data in the demo and in the results is made up.
- Type checks cover the evidence and check core. Other parts still have type errors, and [some old test files](tests/quarantine.txt) are switched off.

## Roadmap

- A limit for leakage that adapts to how well the other columns do, measured with the same study.
- Write the final hash to a place outside the ledger folder automatically.
- Bring the switched-off test files back one by one.

## Contributing and citing

Small fixes and new checks are welcome: see [CONTRIBUTING.md](CONTRIBUTING.md). To cite the software, use [CITATION.cff](CITATION.cff).

Licensed under [Apache-2.0](LICENSE).
