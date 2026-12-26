"""The market review runs exactly seven checkpoints, in this order."""

from start.core.schemas import EvidenceRecord, Status
from start.review.architecture import ReviewContextBundle, ReviewDomain, ReviewMode
from start.review.executor import run_domain_checkpoints

EXPECTED_MARKET_CHECKPOINTS = (
    "Portfolio Risk & Volatility Assumptions",
    "Factor Modeling & Attribution Assumptions",
    "VaR Backtesting & Exception Frequency",
    "Covariance Structure & Missing Data Treatment",
    "Scenario Analysis & Stress Testing",
    "Cross-Analytical Committee Synthesis",
    "Model Governance & Attestation Sign-off",
)


def test_market_checkpoint_census_matches_executor_source():
    """Mechanically verify that Market domain executes exactly the 7 expected checkpoints in order."""
    bundle = ReviewContextBundle(
        mode=ReviewMode.SINGLE_DOMAIN,
        domains=(ReviewDomain.MARKET,),
    )
    rec = EvidenceRecord(
        evidence_id="EV-001",
        test_id="portfolio.risk_statistics",
        test_name="Risk Statistics",
        model_id="M-DEFAULT",
        dataset_id="D-DEFAULT",
        run_id="R-TEST",
        status=Status.RECORDED,
    )
    
    # Run through domain checkpoints with automated acceptance
    decisions = run_domain_checkpoints(bundle, [rec], interactive=True, ask=lambda _: "A")
    actual_checkpoints = tuple(d["checkpoint"] for d in decisions)
    
    assert len(actual_checkpoints) == 7, f"Expected 7 checkpoints, found {len(actual_checkpoints)}: {actual_checkpoints}"
    assert actual_checkpoints == EXPECTED_MARKET_CHECKPOINTS
    assert actual_checkpoints[6] == "Model Governance & Attestation Sign-off"
