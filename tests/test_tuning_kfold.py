from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from start.modeling.data import load_attrition_dataset
from start.modeling.enterprise_orchestrator import EnterpriseReviewOrchestrator
from start.modeling.tuning_run import run_tuning

pytest.importorskip("torch", reason="v2.4.0 tuning wizard tests require torch")


def test_tuning_run_kfold_regression_recurrent():
    # Verify that run_tuning supports k_fold validation for recurrent models
    df = load_attrition_dataset(seed=42)
    features = [c for c in df.columns if c != "attrition"][:4]

    run = run_tuning(
        df,
        "attrition",
        features,
        strategy="bounded_random_search",
        n_trials=3,
        primary_metric="auc_roc",
        seed=42,
        architecture="lstm",
        task_type="binary_classification",
        validation="k_fold",
        k_folds=3,
    )

    assert run.ran is True
    assert run.validation == "k_fold"
    assert len(run.trials) == 3
    for trial in run.trials:
        assert trial.validation_metric > 0.0


def test_leakage_prevention_tuning_train_only():
    # Verify that in EnterpriseReviewOrchestrator, we split the data and only train on _train_only
    df = load_attrition_dataset(seed=42)

    orchestrator = EnterpriseReviewOrchestrator()

    # Mock run_tuning and run_model_execution to see what data they receive
    from unittest.mock import patch

    with (
        patch("start.modeling.tuning_run.run_tuning") as mock_tuning,
        patch("start.modeling.model_execution.run_model_execution") as mock_model_exec,
        patch("start.governance.findings.FindingsRegister"),
        patch("start.reporting.agent_trace.TraceLog"),
        patch("start.reporting.artifacts.ArtifactRegistry"),
        patch("start.reporting.progress.ActionLog"),
        patch("start.modeling.review_orchestrator.ReviewOrchestrator") as mock_base_orch,
    ):
        # Stub base orchestrator run return value
        mock_base = MagicMock()
        mock_base.task_type = "binary_classification"
        mock_base.cohort_metrics = {"train": {"auc_roc": 0.8}}
        mock_base_orch.return_value.run.return_value = mock_base

        # Stub model exec return value
        mock_model = MagicMock()
        mock_model.feature_columns = [c for c in df.columns if c != "attrition"][:2]
        mock_model.explainability_method = "integrated_gradients"
        mock_model.to_dict.return_value = {
            "split_table": [],
            "metrics_by_split": {},
            "training_diagnostics": {},
            "explainability_method": "integrated_gradients",
            "global_importance": {},
            "explainability_available": True,
            "generalization_gap": 0.05,
        }
        mock_model_exec.return_value = mock_model

        # Stub run_tuning return value
        mock_tune = MagicMock()
        mock_tune.ran = True
        mock_tune.n_trials = 5
        mock_tune.strategy = "bounded_random_search"
        mock_tune.best_metric = 0.85
        mock_tune.best_params = {"learning_rate": 0.003}
        mock_tune.rejected_params = []
        mock_tune.trials = []
        mock_tune.validation = "holdout"
        mock_tune.to_dict.return_value = {
            "ran": True,
            "n_trials": 5,
            "strategy": "bounded_random_search",
            "best_metric": 0.85,
            "best_params": {"learning_rate": 0.003},
            "rejected_params": [],
            "trials": [],
            "validation": "holdout",
        }
        mock_tuning.return_value = mock_tune

        # Call orchestrator run
        orchestrator.run(
            df,
            user_target="attrition",
            split_strategy="time_based",
            run_dl=True,
            tuning_strategy="bounded_random_search",
            tuning_trials=5,
            split_props=(0.6, 0.2, 0.2),
        )

        # Verify that run_tuning's first argument (the dataframe) is NOT the full df
        # It should be _train_only, which has 60% of df rows (around 180 rows out of 300)
        called_df = mock_tuning.call_args[0][0]
        assert len(called_df) < len(df)
        assert abs(len(called_df) - int(0.6 * len(df))) <= 2
