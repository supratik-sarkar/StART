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

A change, a deletion or a swap in the middle breaks the chain from that line on. Two attacks are not visible from the file alone: cutting lines off the end, and rewriting every hash. Both change the last hash, so keep that hash somewhere else. The numbers are in the [README](../README.md#results).

## The seal

At the end of `start review`, a seal joins the plan, the policy, the last ledger hash, the settings and the software versions into one short string. It is a small Merkle tree, so a failed check says which part changed. `start attest verify-seal` recomputes it.

## Agents and the citation check

The agents see the records, not the raw data. When a language model writes a section, the citation check looks for sentences with a number and no record id, and for ids that do not exist. A section that fails is sent back once. If it fails again, fixed text is used.

The citation check does not understand the sentence. It can confirm that a cited record exists, not that the sentence is a fair summary of it.

## The policy step

Before anything runs, the plan is compared with a policy file that lists the allowed tasks and data folders. The result, allow or deny, is stored with every record. "Allow" means that the run may start. It says nothing about the model.

## The browser workbench

`webapp/` is a React application. `make web` starts it with built-in demo data. The hosted version talks to the same Python code through a web service in `src/start/web`.

## Layout

| Folder | What is in it |
|---|---|
| `src/start` | The package |
| `tests` | Tests. Those in `tests/quarantine.txt` are switched off |
| `examples`, `notebooks` | Longer walkthroughs |
| `configs` | Settings and policies |
| `data` | A public sample table and the stored benchmark results |
| `scripts` | The study in the README, release checks and deployment |
| `webapp`, `deploy` | The browser workbench and how it is hosted |
