"""The newcomer demo tells the truth, and the report repeats what the checks found."""

from __future__ import annotations

import pandas as pd
import pytest

from start.agents import EvidenceCriticAgent, NarrativeAgent
from start.core.schemas import EvidenceRecord, Status
from start.demo import LEAK, run_demo
from start.registry import TestContext, get_test


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    lines: list[str] = []
    result = run_demo(tmp_path_factory.mktemp("demo"), say=lines.append)
    return result, "\n".join(lines)


def test_only_the_leaking_model_is_flagged(demo):
    result, text = demo
    assert result.leaky_auc > 0.95 > result.honest_auc > 0.65
    flagged = {
        name: [r for r in run.evidence if "leakage" in r.test_id and r.status is Status.WARN]
        for name, run in (("honest", result.honest), ("leaky", result.leaky))
    }
    assert not flagged["honest"]
    assert any(LEAK in r.interpretation for r in flagged["leaky"])
    assert text.count("FLAGGED") == 1


def test_no_check_crashes(demo):
    result, _ = demo
    for run in (result.honest, result.leaky):
        assert not [r.test_id for r in run.evidence if r.status is Status.ERROR]


def test_the_ledger_notices_the_edit(demo):
    result, text = demo
    assert result.intact
    assert result.edit_detected
    assert "Edit found" in text


def test_the_report_names_the_leak(demo):
    result, _ = demo
    leaky = (result.folder / "model-b.md").read_text(encoding="utf-8")
    honest = (result.folder / "model-a.md").read_text(encoding="utf-8")
    assert LEAK in leaky
    assert LEAK not in honest
    assert "nominal" not in leaky


def test_row_overlap_handles_missing_values():
    train = pd.DataFrame({"a": [1.0, None, 3.0], "b": ["x", "y", "z"], "target": [0, 1, 0]})
    test = pd.DataFrame({"a": [None, 9.0], "b": ["y", "w"], "target": [1, 0]})
    result = get_test("preprocessing.leakage_row_overlap").fn(
        TestContext(train=train, test=test, target_column="target")
    )
    assert result.status is Status.FAIL
    assert result.metrics["n_test_rows_duplicated"] == 1


def test_report_text_repeats_the_recorded_result():
    record = EvidenceRecord(
        test_id="x.y",
        test_name="A check",
        status=Status.WARN,
        interpretation="Three rows look odd.",
        model_id="m",
        dataset_id="d",
        run_id="r",
    )

    class Model:
        available = True

    narrative = NarrativeAgent(Model()).generate("r", [record])
    assert "Three rows look odd." in narrative.findings[0]
    assert narrative.generator == "template"
    assert EvidenceCriticAgent().critique_narrative(narrative, [record]).ok


def test_check_command_flags_the_leak_and_only_the_leak(tmp_path):
    from typer.testing import CliRunner

    from start.cli import app
    from start.demo import make_customers

    data = make_customers()
    data.to_csv(tmp_path / "leaky.csv", index=False)
    data.drop(columns=LEAK).to_csv(tmp_path / "clean.csv", index=False)

    def run(name: str, *extra: str):
        args = ["check", str(tmp_path / name), "--target", "target", "--output-root", str(tmp_path / "o")]
        return CliRunner().invoke(app, [*args, *extra])

    leaky, clean = run("leaky.csv"), run("clean.csv")
    assert leaky.exit_code == 1
    assert LEAK in leaky.output
    assert clean.exit_code == 0
    assert "Leakage" not in clean.output
    assert "Final hash" in clean.output
    assert run("leaky.csv", "--score", "nope").exit_code == 2
    assert run("missing.csv").exit_code == 2


def test_preprocessing_table_does_not_claim_what_was_not_checked():
    from rich.console import Console

    from start.review import tables

    console = Console(width=200, record=True)
    console.print(tables.build_data_preprocessing_table([]))
    text = console.export_text()
    assert "PASS" not in text
    assert text.count("NOT CHECKED") == 5
