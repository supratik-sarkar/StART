"""Small review envelopes used by the workflow-coherence tests."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from start.review.workflow_coherence import (
    build_predictive_coherence_envelope,
    build_unified_review_coherence_envelope,
)


def predictive_envelope(*, sequence: bool) -> Any:
    import pandas as pd

    if sequence:
        frame = pd.DataFrame(
            {
                "sequence_id": ["s0", "s1", "s2", "s3"],
                "split": ["train", "train", "test", "oos"],
                "target": [0, 1, 0, 1],
            }
        )
        context = SimpleNamespace(
            model_sample_count=4,
            model_feature_count=3,
            timesteps=6,
            sample_structure="4 independent sequences × 6 timesteps × 3 model features",
            model_input_contract="(4,6,3) (N,T,F)",
            split_description="order-preserving sequence holdout",
            architecture_alternatives=("rnn", "gru", "lstm", "bi_lstm"),
            modality="temporal_sequence",
        )
        config = SimpleNamespace(
            target="target",
            sequence_bundle=object(),
            architecture_family="gru",
            activation="tanh",
            explain_method="input_gradient",
            robustness_suite="standard",
            enterprise_mode=True,
            run_dl=True,
            objective="classify complete sequences",
            costlier_errors="balanced",
            data_path=None,
        )
        task = "binary_classification"
        run_id = "VERIFY-PREDICTIVE-SEQUENCE"
    else:
        frame = pd.DataFrame(
            {"feature_a": [0.0, 1.0, 2.0, 3.0], "feature_b": [1.0, 0.0, 1.0, 0.0], "target": [0, 1, 1, 0]}
        )
        context = SimpleNamespace(
            model_sample_count=4,
            model_feature_count=2,
            timesteps=None,
            sample_structure="4 rows × 2 model features",
            model_input_contract="(4,2) rank-2 tabular input",
            split_description="stratified holdout",
            architecture_alternatives=("mlp", "wide_deep", "residual_mlp"),
            modality="tabular",
        )
        config = SimpleNamespace(
            target="target",
            sequence_bundle=None,
            architecture_family="mlp",
            activation="relu",
            explain_method="integrated_gradients",
            robustness_suite="standard",
            enterprise_mode=True,
            run_dl=True,
            objective="classify tabular outcomes",
            costlier_errors="balanced",
            data_path=None,
        )
        task = "binary_classification"
        run_id = "VERIFY-PREDICTIVE-TABULAR"
    return build_predictive_coherence_envelope(
        run_id=run_id,
        config=config,
        frame=frame,
        task_type=task,
        presentation_context=context,
    )


def unified_envelope(domains: tuple[Any, ...]) -> Any:
    import numpy as np
    import pandas as pd

    from start.registry import TestContext
    from start.review.applicability import applicable_tests
    from start.review.architecture import (
        LLMReviewConfig,
        PredictiveTechnology,
        ReviewContextBundle,
        ReviewDomain,
        ReviewLifecycle,
        ReviewMode,
    )

    frame = pd.DataFrame({"feature": [0.0, 1.0, 2.0], "target": [0, 1, 0]})
    tabular = TestContext(train=frame, test=frame.copy(), target_column="target")
    market = SimpleNamespace(
        returns=pd.DataFrame({"asset_a": [0.01, -0.01, 0.02], "asset_b": [0.0, 0.01, -0.01]}),
        describe=lambda: {"kind": "market", "assets": 2, "periods": 3},
    )
    short_rate = SimpleNamespace(
        rates=np.array([0.02, 0.021, 0.019]),
        describe=lambda: {"kind": "short_rate", "periods": 3},
    )
    mode = ReviewMode.CROSS_DOMAIN if len(domains) > 1 else ReviewMode.SINGLE_DOMAIN
    bundle = ReviewContextBundle(
        tabular=tabular if ReviewDomain.PREDICTIVE in domains else None,
        market=market if ReviewDomain.MARKET in domains else None,
        short_rate=short_rate if ReviewDomain.TREASURY in domains else None,
        domains=domains,
        mode=mode,
        technology=(
            PredictiveTechnology.TRADITIONAL_ML
            if ReviewDomain.PREDICTIVE in domains
            else None
        ),
        lifecycle=ReviewLifecycle.INITIAL_VALIDATION,
        llm_config=LLMReviewConfig(backend_mode="none", provider="none"),
        business_context="bounded registry-driven review fixture",
    )
    return build_unified_review_coherence_envelope(
        run_id=f"VERIFY-UNIFIED-{'+'.join(domain.value for domain in domains)}",
        bundle=bundle,
        applicable=applicable_tests(domains),
    )
