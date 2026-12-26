"""Focused contract checks for the final presentation-only integration pass."""

from __future__ import annotations

import io
from pathlib import Path

from rich.console import Console

from start.portfolio.artifacts import (
    render_reverse_stress_profile_artifact,
    render_scenario_pnl_waterfall_artifact,
)
from start.portfolio.contracts import (
    RepricingMethod,
    ReverseStressResult,
    ScenarioResult,
    ScenarioShock,
    ScenarioSpec,
    ScenarioType,
    ShockSpace,
    ShockUnit,
)
from start.review.terminal_observability import PresentationPacing, TerminalReviewObserver


def test_runtime_cards_do_not_create_or_reorder_semantic_events(tmp_path: Path) -> None:
    stream = io.StringIO()
    observer = TerminalReviewObserver(
        "RUN-PRESENTATION",
        console=Console(file=stream, width=132, color_system=None),
        session_kind="A",
        pacing=PresentationPacing(enabled=True),
    )
    before = list(observer.events)
    observer.flight_context("FLIGHT A", (("Dataset", "temporal"), ("Shape", "64×24×3")))
    observer.review_story(
        "ARCHITECTURE DECISION",
        question="Which implemented family matches rank-3 input?",
        alternatives=("lstm", "gru"),
        deterministic_result="lstm",
        evidence=("EV-ARCH",),
        outcome="accepted",
    )
    observer.artifact_board_ready(tmp_path / "artifact_manifest.json", run_id="RUN-PRESENTATION")

    assert observer.events == before
    assert "RUNTIME CONTEXT" in stream.getvalue()
    assert "ARCHITECTURE DECISION" in stream.getvalue()
    assert "\x1b]777;StART=" in stream.getvalue()


def test_source_wiring_is_runtime_owned_and_observer_has_no_sleep() -> None:
    root = Path(__file__).parents[1]
    observer_source = (root / "src/start/review/terminal_observability.py").read_text()
    temporal_source = (root / "src/start/interactive_review.py").read_text()
    market_source = (root / "src/start/review/executor.py").read_text()

    assert "time.sleep(" not in observer_source
    assert "observer.flight_context(" in temporal_source
    assert "observer.review_story(" in temporal_source
    assert "observer.artifact_board_ready(" in temporal_source
    assert '"start.scientific-artifacts/1"' in temporal_source
    assert '"execution-produced-scientific-inventory"' in temporal_source
    assert "observer.flight_context(" in market_source
    assert "observer.review_story(" in market_source
    assert "observer.artifact_board_ready(" in market_source


def test_scenario_artifact_preserves_explicit_shock_semantics(tmp_path: Path) -> None:
    scenario_spec = ScenarioSpec(
        scenario_id="SCEN-RATES",
        scenario_name="Rates up 100bp",
        scenario_type=ScenarioType.USER_DEFINED,
        shocks=(
            ScenarioShock(
                risk_factor_id="USD_10Y",
                shock_space=ShockSpace.YIELD,
                shock_unit=ShockUnit.BASIS_POINTS,
                raw_value=100.0,
                normalized_value=0.01,
                normalization_rule="basis_points / 10000",
                source_reference="fixture://rates",
            ),
        ),
        repricing_method=RepricingMethod.FACTOR_LINEAR,
        frequency="DAILY",
        currency="USD",
        specific_shock_policy="NONE",
        assumptions=("Parallel move only",),
    )
    scenario_result = ScenarioResult(
        scenario_id="SCEN-RATES",
        scenario_type=ScenarioType.USER_DEFINED.value,
        repricing_method=RepricingMethod.FACTOR_LINEAR.value,
        scenario_return=-0.04,
        scenario_loss=0.04,
        portfolio_value=1_000_000.0,
        scenario_pnl=-40_000.0,
        scenario_monetary_loss=40_000.0,
        asset_contributions={},
        factor_contributions={"USD_10Y": -0.04},
        specific_contribution=None,
        group_contributions={},
        partition_contract="EXHAUSTIVE_PARTITION",
        reconciliation_error=0.0,
        converged=True,
        limitations=("Linear factor approximation",),
        horizon="ONE_DAY",
        currency="USD",
    )

    artifact = render_scenario_pnl_waterfall_artifact(
        scenario_result,
        ("EV-SCENARIO",),
        output_dir=tmp_path,
        scenario_spec=scenario_spec,
    )
    payload = artifact.semantic_payload
    shock = payload["scenario_spec"]["shocks"][0]
    svg = Path(artifact.file_path or "").read_text(encoding="utf-8")

    assert shock["shock_unit"] == "BASIS_POINTS"
    assert shock["raw_value"] == 100.0
    assert shock["normalized_value"] == 0.01
    assert payload["horizon"] == "ONE_DAY"
    assert payload["currency"] == "USD"
    assert "1/1 non-zero explicit shocks" in svg
    assert "missing/specific policy NONE" in svg


def test_reverse_stress_artifact_never_labels_failed_solution_solved(tmp_path: Path) -> None:
    result = ReverseStressResult(
        target_loss=0.10,
        achieved_loss=0.06,
        achieved_return=-0.06,
        loss_gap=0.04,
        shock_vector={"MKT": -0.15},
        normalized_shocks={"MKT": -1.5},
        distance=1.5,
        distance_norm="L2",
        bounds_satisfied=False,
        solver_status="INFEASIBLE",
        converged=False,
        is_closed_form=False,
        limitations=("Target cannot be reached inside supplied bounds",),
    )

    artifact = render_reverse_stress_profile_artifact(
        result,
        ("EV-REVERSE",),
        output_dir=tmp_path,
    )
    payload = artifact.semantic_payload
    svg = Path(artifact.file_path or "").read_text(encoding="utf-8")

    assert payload["bounds_satisfied"] is False
    assert payload["solution_kind"] == "CONSTRAINED_OPTIMIZATION"
    assert payload["normalized_shocks"] == {"MKT": -1.5}
    assert "OUT_OF_BOUNDS" in svg
    assert "SOLVED" not in svg
