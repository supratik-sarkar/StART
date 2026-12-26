# Design

StART keeps three jobs apart.

| Job | Who does it | Where |
|---|---|---|
| Calculate | Check code, with a fixed seed | `src/start/tests`, `src/start/modeling`, `src/start/portfolio` |
| Explain | Fixed text, or a language model if you connect one | `src/start/agents` |
| Prove | The ledger and the seal | `src/start/evidence`, `src/start/attestation` |

## A check

A check is a function that takes the tables and the model and returns a `TestResult`: a status, the numbers, one sentence, and what the check cannot see. `start list-tests` prints all of them. A new one is registered with `@register_test`.

The status is one of these:

| Status | Meaning |
|---|---|
| pass, warn, fail | The numbers were compared with a limit |
| recorded | The numbers were stored. Nobody said whether they are good |
| skipped | The check needs something that was not given, for example a time column |
| error | The check stopped |

A skipped check or an error blocks the sign-off text. It is never counted as a pass.

## The ledger

Each result becomes one line in `ledger.jsonl`:

```text
record_hash = sha256(record)
entry_hash  = sha256(previous entry_hash + record_hash)
```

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

`start attest replay LEDGER` recomputes the chain.

A change, a deletion or a swap in the middle breaks the chain from that line on. Two attacks are not visible from the file alone: cutting lines off the end, and rewriting every hash. Both change the last hash, so keep that hash somewhere else. The numbers are in the [README](../README.md#results).

## The seal

At the end of `start review`, a seal joins the plan, the policy, the last ledger hash, the settings and the software versions into one short string. It is a small Merkle tree, so a failed check says which part changed. `start attest verify-seal` recomputes it.

## Agents and the citation check

The agents see the records, not the raw data. When a language model writes a section, the citation check looks for sentences with a number and no record id, and for ids that do not exist. A section that fails is sent back once. If it fails again, fixed text is used.

The citation check does not understand the sentence. It can confirm that a cited record exists, not that the sentence is a fair summary of it.

## The policy step

Before anything runs, the plan is compared with a policy file that lists the allowed tasks and data folders. The result, allow or deny, is stored with every record. "Allow" means that the run may start. It says nothing about the model.

## The policy file

`configs/policy/default_policy.yaml` holds the allowed tasks and folders. Private language-model gateways and extra checks can be added from a separate package, without a change here.

## Where the code is

| Folder in `src/start` | What is in it |
|---|---|
| `tests` | The 79 checks, one folder per family, and 7 more for recommenders (`start list-tests --family recommender`). These are not the unit tests |
| `registry`, `risk`, `core` | How a check is registered, which checks fit which kind of model, and the shared types and settings |
| `evidence`, `attestation` | The ledger, the seal, and the check of citations |
| `agents`, `consensus`, `orchestration`, `engine` | The agents, how their disagreements are found, and the loop that runs plan, checks, review and report. The loop saves its progress in `~/.state_cache_v240` in your home folder |
| `providers` | Language models. With `START_PROFILE=airgapped` none is ever called |
| `modeling`, `recommender`, `portfolio` | Models to check and calculations that the checks use |
| `data`, `connectors` | Reading files and other sources, and made-up data |
| `runtime`, `analysis` | Running a workflow for the browser workbench, and the tables and charts it shows |
| `governance`, `policies` | Findings, sign-off and the policy step |
| `reporting`, `telemetry`, `ai_engineering` | Reports, traces, and adapters for optional outside tools |
| `review`, `cli`, `web` | The guided review, the command line and the web service. The guided review also uses the single files beside these folders |
| `certification`, `validation`, `closure` | The benchmark behind the stored records in `data/scientific_certification`, and the release checks that CI runs |
