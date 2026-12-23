"""A two-minute story: a model that looks too good, and the evidence that says why.

Two models predict which customers will cancel. The second one also sees a column that is
filled in *after* a customer cancels. It scores far better and is useless in practice. The
same checks run on both, every result is written to a hash-chained ledger, and at the end
one stored number is changed to show that the ledger notices.

The data is made up. No language model and no network connection is used.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from start.core.config import ModelConfig, OutputConfig, StartConfig, TestFamiliesConfig
from start.core.schemas import RunResult, Status
from start.evidence.ledger import EvidenceLedger
from start.orchestration.pipeline import build_context, run_review
from start.reporting import render_markdown

HONEST = ["tenure_months", "monthly_spend", "products", "support_calls"]
LEAK = "exit_survey_sent"


@dataclass(frozen=True)
class DemoResult:
    """What the demo produced."""

    folder: Path
    honest_auc: float
    leaky_auc: float
    honest: RunResult
    leaky: RunResult
    intact: bool
    edit_detected: bool


def make_customers(rows: int = 4000, seed: int = 42) -> pd.DataFrame:
    """Made-up customers. ``exit_survey_sent`` is mostly a copy of the answer."""
    rng = np.random.default_rng(seed)
    data = pd.DataFrame(
        {
            "tenure_months": rng.gamma(4, 12, rows).round(1),
            "monthly_spend": rng.lognormal(4.0, 0.5, rows).round(2),
            "products": rng.integers(1, 6, rows),
            "support_calls": rng.poisson(1.5, rows),
        }
    )
    logit = 0.4 - 0.02 * data["tenure_months"] - 0.3 * data["products"] + 0.45 * data["support_calls"]
    data["target"] = (rng.random(rows) < 1 / (1 + np.exp(-logit))).astype(int)
    data[LEAK] = np.where(rng.random(rows) < 0.98, data["target"], 1 - data["target"])
    return data


def _review(data: pd.DataFrame, features: list[str], folder: Path, name: str) -> tuple[float, RunResult]:
    config = StartConfig(
        project_name="demo",
        model=ModelConfig(model_id=name, target_column="target", score_column="score"),
        test_families=TestFamiliesConfig(enabled=["preprocessing", "supervised"]),
        output=OutputConfig(root=str(folder)),
    )
    train, test = train_test_split(
        data[[*features, "target"]], test_size=0.3, random_state=42, stratify=data["target"]
    )
    model = LogisticRegression(max_iter=2000).fit(train[features], train["target"])
    train = train.assign(score=model.predict_proba(train[features])[:, 1])
    test = test.assign(score=model.predict_proba(test[features])[:, 1])
    result = run_review(config, build_context(config, train, test, model=model))
    (folder / f"{name}.md").write_text(render_markdown(result), encoding="utf-8")
    return float(roc_auc_score(test["target"], test["score"])), result


def edit_one_number(ledger: Path, target: Path) -> tuple[str, float, float]:
    """Copy a ledger and improve one stored AUC, the way someone hiding a problem might."""
    lines = ledger.read_text(encoding="utf-8").splitlines()
    for i, line in enumerate(lines):
        entry = json.loads(line)
        metrics = entry["record"]["metrics"]
        if entry["record"]["test_id"] == "supervised.discrimination" and "roc_auc" in metrics:
            before, metrics["roc_auc"] = float(metrics["roc_auc"]), 0.95
            lines[i] = json.dumps(entry)
            target.write_text("\n".join(lines) + "\n", encoding="utf-8")
            return entry["record"]["evidence_id"], before, 0.95
    raise ValueError(f"{ledger} holds no AUC to edit")


def _flags(result: RunResult) -> list[str]:
    return [
        r.interpretation
        for r in result.evidence
        if "leakage" in r.test_id and r.status in (Status.WARN, Status.FAIL)
    ]


def run_demo(
    output_root: str | Path = "start_output",
    say: Callable[[str], None] = print,
    pause: float = 0.0,
) -> DemoResult:
    """Run the story and report each step through ``say``."""

    def step(text: str) -> None:
        say(text)
        time.sleep(pause)

    folder = Path(output_root) / f"demo-{time.strftime('%Y%m%d-%H%M%S')}"
    suffix = 1
    while folder.exists():
        suffix += 1
        folder = folder.with_name(f"{folder.name.split('_')[0]}_{suffix}")
    folder.mkdir(parents=True)
    data = make_customers()
    step("Two models predict which customers will cancel.\n")
    honest_auc, honest = _review(data, HONEST, folder, "model-a")
    leaky_auc, leaky = _review(data, [*HONEST, LEAK], folder, "model-b")
    for label, auc, result in (("A", honest_auc, honest), ("B", leaky_auc, leaky)):
        flags = _flags(result)
        step(f"Model {label}   AUC {auc:.2f}   {len(result.evidence)} checks")
        step(f"  leakage  {'FLAGGED' if flags else 'nothing found'}")
        if flags:
            step(f"  why      {LEAK} alone nearly gives the answer")
    step("\nModel B looks better, but that column is filled in after")
    step("a customer leaves. It will be empty when it matters.\n")
    ledger = folder / "ledger.jsonl"
    store = folder / "evidence_store"
    intact = EvidenceLedger(ledger, store).verify()
    step(f"Every result is stored.   Ledger {'intact' if intact else 'BROKEN'}")
    edited = folder / "ledger-edited.jsonl"
    evidence_id, before, after = edit_one_number(ledger, edited)
    detected = not EvidenceLedger(edited, store).verify()
    step(f"Now change one AUC from {before:.2f} to {after:.2f}.")
    step(f"  {'Edit found' if detected else 'NOT NOTICED'}: {evidence_id}\n")
    step(f"Reports: {folder}")
    return DemoResult(folder, honest_auc, leaky_auc, honest, leaky, intact, detected)
