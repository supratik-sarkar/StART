"""Control frameworks and coverage.

A sound analysis and a review that somebody else can check are not
automatically the same thing. The gap between them is usually not analytic
rigour — it is traceability: which specific expectation does this piece of work
discharge, and where is the evidence that it did?

This module holds that mapping in one direction only. A framework declares a
set of expectations; each expectation names the review dimensions that
discharge it. StART then computes coverage from evidence that actually exists,
so an uncovered expectation is a fact about the review, not an opinion about it.

Two deliberate limits, stated plainly because tools in this space routinely
overclaim:

* These mappings are **interpretations**, not a certification of anything.
  They exist to make an argument checkable, and
  they are versioned so a reviewer can see which interpretation was in force
  when a review was sealed.
* Coverage means *a dimension was examined and produced evidence*. It does not
  mean the evidence was adequate. Adequacy is a judgement, and this module does
  not pretend to make it.

Sets issued by "StART" restate widely published good practice in StART's own
words. The NIST and ISO entries refer to those public standards by name.

Standard library only.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from start.risk.dimensions import DIMENSIONS

__all__ = [
    "Expectation",
    "ControlFramework",
    "FRAMEWORKS",
    "framework",
    "framework_ids",
    "MAPPING_VERSION",
    "coverage_report",
]

#: Version of the interpretation encoded here. Stamped into every coverage
#: report and every seal, so a future reader knows which reading was applied.
MAPPING_VERSION = "2026.12-2"


@dataclass(frozen=True)
class Expectation:
    """One traceable expectation within a framework."""

    id: str
    text: str
    #: Dimensions that, if examined, discharge this expectation.
    dimensions: tuple[str, ...]
    #: If True, partial coverage is not enough — every listed dimension is needed.
    requires_all: bool = False


@dataclass(frozen=True)
class ControlFramework:
    """A framework, reduced to traceable expectations."""

    id: str
    label: str
    issuer: str
    scope: str
    expectations: tuple[Expectation, ...] = field(default=())

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "label": self.label,
            "issuer": self.issuer,
            "scope": self.scope,
            "expectations": [
                {
                    "id": e.id,
                    "text": e.text,
                    "dimensions": list(e.dimensions),
                    "requires_all": e.requires_all,
                }
                for e in self.expectations
            ],
        }


_FRAMEWORKS: tuple[ControlFramework, ...] = (
    ControlFramework(
        id="model_evaluation",
        label="Core model evaluation practice",
        issuer="StART",
        scope="Model development, implementation, use; validation; governance.",
        expectations=(
            Expectation(
                id="model_evaluation.dev.conceptual",
                text="Evaluate the conceptual soundness of the design and construction, "
                "including the quality of the theory and the evidence supporting it.",
                dimensions=("conceptual_soundness", "assumption_validity"),
                requires_all=True,
            ),
            Expectation(
                id="model_evaluation.dev.data",
                text="Assess the quality and relevance of the data and other information "
                "used, and the appropriateness of any proxies.",
                dimensions=("data_quality_lineage",),
            ),
            Expectation(
                id="model_evaluation.val.outcomes",
                text="Perform outcomes analysis comparing outputs to actual outcomes, "
                "including backtesting where feasible.",
                dimensions=("outcomes_analysis", "accuracy_calibration"),
            ),
            Expectation(
                id="model_evaluation.val.process",
                text="Verify that the model is implemented as intended and that it "
                "performs as expected in the production environment.",
                dimensions=("implementation_verification", "reproducibility"),
                requires_all=True,
            ),
            Expectation(
                id="model_evaluation.val.benchmark",
                text="Compare against alternative theories and approaches, including "
                "benchmarking to challenger models.",
                dimensions=("benchmarking",),
            ),
            Expectation(
                id="model_evaluation.val.sensitivity",
                text="Conduct sensitivity analysis and evaluate behaviour over a range of "
                "input values, including extreme values.",
                dimensions=("sensitivity", "stress_scenario"),
            ),
            Expectation(
                id="model_evaluation.use.limits",
                text="Establish and enforce the range of use for which the model is "
                "approved, including limitations on use.",
                dimensions=("use_boundary", "output_consumption"),
            ),
            Expectation(
                id="model_evaluation.gov.monitoring",
                text="Maintain ongoing monitoring to confirm the model is appropriate and "
                "performing as intended.",
                dimensions=("monitoring", "stability"),
            ),
            Expectation(
                id="model_evaluation.gov.documentation",
                text="Maintain documentation sufficient for a knowledgeable third party to "
                "understand and evaluate the model.",
                dimensions=("documentation_completeness", "change_control"),
            ),
            Expectation(
                id="model_evaluation.vendor.thirdparty",
                text="Apply the same validation expectations to vendor and third-party "
                "products, adapted for limited transparency.",
                dimensions=("third_party_diligence", "benchmarking"),
            ),
        ),
    ),
    ControlFramework(
        id="independent_review",
        label="Independent review practice",
        issuer="StART",
        scope="Companion to the core model evaluation framework; same expectations.",
        expectations=(
            Expectation(
                id="independent_review.equivalent",
                text="Expectations align with the core framework; coverage is assessed against that "
                "framework's expectation set.",
                dimensions=("conceptual_soundness", "outcomes_analysis", "monitoring"),
            ),
        ),
    ),
    ControlFramework(
        id="data_aggregation",
        label="Data aggregation practice",
        issuer="StART",
        scope="Data architecture, accuracy, completeness, timeliness, adaptability.",
        expectations=(
            Expectation(
                id="data_aggregation.accuracy",
                text="Risk data aggregation must be accurate and reliable, with controls "
                "as strong as those over accounting data.",
                dimensions=("data_quality_lineage", "implementation_verification"),
                requires_all=True,
            ),
            Expectation(
                id="data_aggregation.completeness",
                text="Capture and aggregate all material risk data across the group.",
                dimensions=("data_quality_lineage", "use_boundary"),
            ),
            Expectation(
                id="data_aggregation.adaptability",
                text="Generate aggregated data to meet ad hoc requests, including under stress.",
                dimensions=("stress_scenario", "reproducibility"),
            ),
        ),
    ),
    ControlFramework(
        id="ai_system_lifecycle",
        label="AI system lifecycle practice",
        issuer="StART",
        scope="Lifecycle control, data quality, transparency, human oversight, "
        "robustness and accuracy, logging.",
        expectations=(
            Expectation(
                id="ai_lifecycle.risk_mgmt",
                text="Establish a continuous risk management system across the lifecycle.",
                dimensions=("conceptual_soundness", "monitoring", "change_control"),
            ),
            Expectation(
                id="ai_lifecycle.data_governance",
                text="Training, validation and testing data must be relevant, "
                "representative and examined for bias.",
                dimensions=("data_quality_lineage", "bias_fairness"),
                requires_all=True,
            ),
            Expectation(
                id="ai_lifecycle.transparency",
                text="Operation must be sufficiently transparent for deployers to "
                "interpret output and use it appropriately.",
                dimensions=("explainability", "use_boundary", "documentation_completeness"),
            ),
            Expectation(
                id="ai_lifecycle.oversight",
                text="Enable effective human oversight, including the ability to disregard "
                "or reverse output.",
                dimensions=("output_consumption", "use_boundary"),
                requires_all=True,
            ),
            Expectation(
                id="ai_lifecycle.robustness",
                text="Achieve appropriate accuracy, robustness and cybersecurity, and "
                "resist attempts to alter use or performance.",
                dimensions=("robustness_adversarial", "accuracy_calibration", "stability"),
            ),
            Expectation(
                id="ai_lifecycle.logging",
                text="Automatically record events over the lifetime of the system to a "
                "degree appropriate to its purpose.",
                dimensions=("reproducibility", "monitoring", "change_control"),
            ),
        ),
    ),
    ControlFramework(
        id="nist_ai_rmf",
        label="NIST AI Risk Management Framework 1.0",
        issuer="National Institute of Standards and Technology",
        scope="Govern, Map, Measure, Manage.",
        expectations=(
            Expectation(
                id="nist.govern",
                text="GOVERN: policies, accountability and culture for AI risk.",
                dimensions=("change_control", "documentation_completeness", "use_boundary"),
            ),
            Expectation(
                id="nist.map",
                text="MAP: establish context, intended purpose and downstream impact.",
                dimensions=("conceptual_soundness", "use_boundary", "output_consumption"),
            ),
            Expectation(
                id="nist.measure",
                text="MEASURE: analyse and track identified risks with repeatable methods.",
                dimensions=(
                    "accuracy_calibration",
                    "robustness_adversarial",
                    "bias_fairness",
                    "reproducibility",
                ),
            ),
            Expectation(
                id="nist.manage",
                text="MANAGE: prioritise and act on risks, including monitoring and response.",
                dimensions=("monitoring", "output_consumption"),
            ),
        ),
    ),
    ControlFramework(
        id="iso_42001",
        label="ISO/IEC 42001 — AI management systems",
        issuer="ISO/IEC",
        scope="Management-system requirements for responsible AI.",
        expectations=(
            Expectation(
                id="iso42001.lifecycle",
                text="Define and control the AI system lifecycle, including change and impact assessment.",
                dimensions=("change_control", "documentation_completeness", "monitoring"),
            ),
            Expectation(
                id="iso42001.thirdparty",
                text="Manage risks arising from third-party AI components and suppliers.",
                dimensions=("third_party_diligence",),
            ),
        ),
    ),
    ControlFramework(
        id="decision_fairness",
        label="Decision reasons and fairness practice",
        issuer="StART",
        scope="Credit decisions affecting individuals.",
        expectations=(
            Expectation(
                id="decision_fairness.reasons",
                text="Give specific and accurate principal reasons for an unfavourable decision.",
                dimensions=("explainability",),
                requires_all=True,
            ),
            Expectation(
                id="decision_fairness.disparity",
                text="Avoid unfair differences between groups, including through proxies.",
                dimensions=("bias_fairness",),
                requires_all=True,
            ),
        ),
    ),
    ControlFramework(
        id="market_model_practice",
        label="Market model practice",
        issuer="StART",
        scope="Internal models approach, backtesting, P&L attribution.",
        expectations=(
            Expectation(
                id="market_model.backtest",
                text="Backtest risk measures against realised outcomes with defined exception thresholds.",
                dimensions=("outcomes_analysis",),
                requires_all=True,
            ),
            Expectation(
                id="market_model.pla",
                text="Demonstrate alignment between front-office and risk-model P&L.",
                dimensions=("benchmarking", "implementation_verification"),
            ),
            Expectation(
                id="market_model.factors",
                text="Justify risk-factor selection and modellability.",
                dimensions=("conceptual_soundness", "data_quality_lineage"),
            ),
        ),
    ),
    ControlFramework(
        id="forward_looking_loss",
        label="Forward-looking loss practice",
        issuer="StART",
        scope="Forward-looking impairment estimation.",
        expectations=(
            Expectation(
                id="forward_loss.forward_looking",
                text="Incorporate reasonable and supportable forward-looking information, "
                "including multiple scenarios.",
                dimensions=("stress_scenario", "assumption_validity"),
            ),
            Expectation(
                id="forward_loss.overlays",
                text="Support and govern post-model adjustments and management overlays.",
                dimensions=("output_consumption", "documentation_completeness"),
                requires_all=True,
            ),
        ),
    ),
    ControlFramework(
        id="third_party_practice",
        label="Third-party model practice",
        issuer="StART",
        scope="Third-party lifecycle risk management.",
        expectations=(
            Expectation(
                id="third_party.diligence",
                text="Conduct due diligence proportionate to the risk of the activity.",
                dimensions=("third_party_diligence",),
                requires_all=True,
            ),
            Expectation(
                id="third_party.monitoring",
                text="Monitor third-party performance and changes throughout the relationship.",
                dimensions=("monitoring", "change_control"),
            ),
        ),
    ),
)

FRAMEWORKS: dict[str, ControlFramework] = {f.id: f for f in _FRAMEWORKS}

#: Frameworks referenced by stripes for which no expectation set is encoded yet.
#: Naming them explicitly is more honest than letting a lookup fail or, worse,
#: silently reporting full coverage of a framework nobody mapped.
UNMAPPED_FRAMEWORKS: frozenset[str] = frozenset(
    {
        "credit_parameter_practice",
        "liquidity_horizon_practice",
        "capital_planning_practice",
        "rate_sensitivity_practice",
        "prudent_valuation_practice",
        "loss_event_practice",
        "scenario_projection_practice",
        "fair_value_practice",
        "transaction_monitoring_practice",
        "screening_practice",
        "typology_coverage_practice",
        "climate_scenario_practice",
        "climate_disclosure_practice",
        "inventory_practice",
        "review_cycle_practice",
        "operational_resilience_practice",
        "nist_csf",
        "iso_27001",
    }
)


def framework(framework_id: str) -> ControlFramework:
    try:
        return FRAMEWORKS[framework_id]
    except KeyError:
        if framework_id in UNMAPPED_FRAMEWORKS:
            raise KeyError(
                f"Framework {framework_id!r} is referenced by a stripe but has no encoded "
                "expectation set in this release. StART reports it as unmapped rather than "
                "claiming coverage it cannot substantiate."
            ) from None
        raise KeyError(
            f"Unknown control framework {framework_id!r}. Known: {', '.join(sorted(FRAMEWORKS))}"
        ) from None


def framework_ids() -> tuple[str, ...]:
    return tuple(sorted(FRAMEWORKS))


# --------------------------------------------------------------------------- #
# Coverage
# --------------------------------------------------------------------------- #
def coverage_report(
    framework_ids_in_scope: list[str] | tuple[str, ...],
    examined_dimensions: set[str],
) -> dict[str, Any]:
    """Compute which expectations are discharged by the dimensions examined.

    ``examined_dimensions`` should contain only dimensions that actually
    produced evidence. Passing planned-but-unexecuted dimensions here converts
    the report from a statement of fact into a statement of intent, which is
    exactly the failure mode this module exists to prevent.
    """
    unknown = examined_dimensions - set(DIMENSIONS)
    if unknown:
        raise KeyError(f"Unknown dimension(s) in coverage input: {', '.join(sorted(unknown))}")

    per_framework: list[dict[str, Any]] = []
    unmapped: list[str] = []
    total_expectations = 0
    total_covered = 0

    for fid in framework_ids_in_scope:
        if fid not in FRAMEWORKS:
            unmapped.append(fid)
            continue
        fw = FRAMEWORKS[fid]
        rows: list[dict[str, Any]] = []
        covered_count = 0
        for exp in fw.expectations:
            hits = [d for d in exp.dimensions if d in examined_dimensions]
            if exp.requires_all:
                covered = len(hits) == len(exp.dimensions)
            else:
                covered = bool(hits)
            covered_count += int(covered)
            rows.append(
                {
                    "expectation_id": exp.id,
                    "text": exp.text,
                    "required_dimensions": list(exp.dimensions),
                    "requires_all": exp.requires_all,
                    "satisfied_by": hits,
                    "missing": [d for d in exp.dimensions if d not in examined_dimensions],
                    "covered": covered,
                }
            )
        total_expectations += len(fw.expectations)
        total_covered += covered_count
        per_framework.append(
            {
                "framework_id": fw.id,
                "label": fw.label,
                "issuer": fw.issuer,
                "expectations_total": len(fw.expectations),
                "expectations_covered": covered_count,
                "coverage_ratio": round(covered_count / len(fw.expectations), 4) if fw.expectations else 0.0,
                "expectations": rows,
            }
        )

    return {
        "mapping_version": MAPPING_VERSION,
        "frameworks": per_framework,
        "unmapped_frameworks": sorted(unmapped),
        "expectations_total": total_expectations,
        "expectations_covered": total_covered,
        "overall_coverage_ratio": round(total_covered / total_expectations, 4) if total_expectations else 0.0,
        "caveat": (
            "Coverage means a dimension was examined and produced evidence. It is not an "
            "assessment of whether that evidence was sufficient, and it does not certify "
            "anything."
        ),
    }
