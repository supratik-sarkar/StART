"""StART command-line interface.

Commands:
  start init    Scaffold configs and output directories in the current folder.
  start plan    Show the validation plan for a config (no execution).
  start run     Execute a full review run against a dataset.
  start report  Render the Markdown report for the latest (or given) run.
  start doctor  Diagnose the environment: device, runtimes, providers.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import typer
from rich.console import Console
from rich.table import Table

from start import __version__
from start.core.config import StartConfig, load_config, load_policy
from start.core.schemas import DatasetSummary, Materiality, ModelMetadata, TaskType

app = typer.Typer(name="start", help="StART: Standardized Agentic Reusable Tests.", no_args_is_help=True)
console = Console()

DEFAULT_CONFIG = "configs/default.yaml"


def _version_callback(value: bool) -> None:
    """Print the canonical package version and stop before command dispatch."""
    if value:
        typer.echo(f"StART {__version__}")
        raise typer.Exit()


@app.callback()
def root(
    version: bool = typer.Option(
        False,
        "--version",
        callback=_version_callback,
        is_eager=True,
        help="Show the StART version and exit.",
    ),
) -> None:
    """StART command group."""


@app.command()
def init(path: str = typer.Option(".", help="Project root to initialize.")) -> None:
    """Create config templates and output directories."""
    root = Path(path)
    (root / "configs" / "policy").mkdir(parents=True, exist_ok=True)
    (root / "start_output").mkdir(exist_ok=True)
    cfg_path = root / "configs" / "default.yaml"
    pol_path = root / "configs" / "policy" / "default_policy.yaml"
    if not cfg_path.exists():
        import yaml

        cfg_path.write_text(yaml.safe_dump(StartConfig().model_dump(), sort_keys=False))
        console.print(f"[green]Wrote[/green] {cfg_path}")
    if not pol_path.exists():
        pol_path.write_text(
            "name: default\nversion: 0.1.0\nallowed_task_types: []\n"
            "allowed_data_roots: []\nmax_materiality_without_review: high\n"
            "require_citations: true\nthresholds: {}\n"
        )
        console.print(f"[green]Wrote[/green] {pol_path}")
    console.print("[bold]StART project initialized.[/bold] Run `start doctor` next.")


@app.command()
def plan(config: str = typer.Option(DEFAULT_CONFIG, help="Path to YAML config.")) -> None:
    """Show the rule-based validation plan without executing anything."""
    from start.agents import ReviewPlannerAgent
    from start.providers.llm import get_llm_provider

    cfg = load_config(config)
    meta = ModelMetadata(
        model_id=cfg.model.model_id,
        task_type=TaskType(cfg.model.task_type),
        materiality=Materiality(cfg.model.materiality),
    )
    dataset = DatasetSummary(dataset_id=cfg.data.dataset_id, source=cfg.data.path)
    validation_plan = ReviewPlannerAgent(cfg, get_llm_provider(cfg.llm)).plan(meta, dataset)
    table = Table(title=f"Validation plan {validation_plan.plan_id}")
    table.add_column("Test ID")
    table.add_column("Reason")
    for item in validation_plan.planned_tests:
        table.add_row(item.test_id, item.reason)
    console.print(table)


@app.command()
def run(
    config: str = typer.Option(DEFAULT_CONFIG, help="Path to YAML config."),
    train: str = typer.Argument(..., help="Train dataset file (csv/parquet)."),
    test: str = typer.Option(None, help="Holdout dataset file (csv/parquet/feather)."),
    oos: str = typer.Option(None, help="Out-of-sample dataset file (csv/parquet/feather)."),
) -> None:
    """Execute a full review run and append evidence to the ledger."""
    from start.connectors import load_local_file
    from start.orchestration.pipeline import build_context, run_review

    cfg = load_config(config)
    train_df = load_local_file(train)
    test_df = load_local_file(test) if test else None
    extra = {"oos": load_local_file(oos)} if oos else None
    result = run_review(cfg, build_context(cfg, train_df, test_df, extra=extra))

    out_dir = Path(cfg.output.root) / cfg.output.reports_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    from start.reporting import render_markdown

    report_path = out_dir / f"{result.run_id}.md"
    report_path.write_text(render_markdown(result))
    (out_dir / f"{result.run_id}.json").write_text(result.model_dump_json(indent=2))

    table = Table(title=f"Run {result.run_id}")
    table.add_column("Evidence ID")
    table.add_column("Test")
    table.add_column("Status")
    for rec in result.evidence:
        color = {"pass": "green", "warn": "yellow", "fail": "red", "error": "red"}.get(
            rec.status.value, "white"
        )
        table.add_row(rec.evidence_id, rec.test_name, f"[{color}]{rec.status.value}[/{color}]")
    console.print(table)
    console.print(f"Report: [bold]{report_path}[/bold]")


@app.command()
def report(
    config: str = typer.Option(DEFAULT_CONFIG, help="Path to YAML config."),
    run_id: str = typer.Option(None, help="Run ID; defaults to latest report."),
) -> None:
    """Print a previously generated report."""
    cfg = load_config(config)
    reports = sorted((Path(cfg.output.root) / cfg.output.reports_dir).glob("RUN-*.md"))
    if not reports:
        console.print("[red]No reports found. Run `start run` first.[/red]")
        raise typer.Exit(1)
    target = next((p for p in reports if run_id and run_id in p.name), reports[-1])
    console.print(target.read_text())


@app.command()
def doctor(
    config: str = typer.Option(None, help="Optional YAML config to validate."),
    adapters: bool = typer.Option(False, "--adapters", help="Display full AI-engineering adapter matrix."),
) -> None:
    """Diagnose environment: devices, runtimes, providers, ledger integrity, adapters."""
    from start.ai_engineering import build_adapters
    from start.cli.panels import render_adapters_table
    from start.providers.compute import detect_device, is_databricks_runtime, mlflow_available
    from start.providers.llm import _PROVIDERS
    from start.registry import list_families, list_tests
    from start.runtime_profile import profile_banner

    if adapters:
        adapters_info = []
        for a in build_adapters():
            desc = a.describe()
            desc["name"] = a.name
            adapters_info.append(desc)
        console.print(render_adapters_table(adapters_info))
        return

    console.print(f"[dim]{profile_banner()}[/dim]\n")
    table = Table(title="start doctor")
    table.add_column("Check")
    table.add_column("Result")
    table.add_row("Detected device (CUDA→MPS→CPU)", detect_device().value)
    table.add_row("Databricks runtime", str(is_databricks_runtime()))
    table.add_row("MLFlow importable", str(mlflow_available()))
    for name, cls in _PROVIDERS.items():
        try:
            table.add_row(f"LLM provider '{name}' available", str(cls().available))
        except Exception:
            table.add_row(f"LLM provider '{name}' available", "False")
    table.add_row("Registered test families", ", ".join(list_families()))
    table.add_row("Registered tests", str(len(list_tests())))
    if config:
        cfg = load_config(config)
        policy = load_policy(cfg.policy_file)
        table.add_row("Config valid", "True")
        table.add_row("Policy hash", policy.content_hash()[:16] + "…")
        ledger_path = Path(cfg.output.root) / cfg.output.ledger_file
        if ledger_path.exists():
            from start.evidence.ledger import EvidenceLedger

            ledger = EvidenceLedger(ledger_path, Path(cfg.output.root) / cfg.output.evidence_store)
            table.add_row("Ledger integrity", str(ledger.verify()))
    console.print(table)


@app.command("list-tests")
def list_tests_cmd(family: str = typer.Option(None, help="Filter by family.")) -> None:
    """List registered deterministic tests."""
    from start.registry import list_tests

    payload = [
        {"test_id": s.test_id, "family": s.family, "name": s.name, "description": s.description}
        for s in list_tests(family)
    ]
    print(json.dumps(payload, indent=2))  # plain stdout: pipeable JSON


@app.command()
def demo(
    output_root: str = typer.Option("start_output", help="Folder for the reports and ledger."),
    pause: float = typer.Option(0.0, help="Seconds to wait between lines."),
) -> None:
    """Start here: a model that looks too good, and the evidence that says why. Offline."""
    from start.demo import run_demo

    result = run_demo(output_root, say=print, pause=pause)
    if not (result.intact and result.edit_detected):
        raise typer.Exit(code=1)


@app.command()
def check(
    data: Path = typer.Argument(..., help="Table to check (csv or parquet)."),
    target: str = typer.Option(..., help="Column the model predicts."),
    test: Path | None = typer.Option(None, help="Held-out table. Without it, DATA is split 60/20/20."),
    score: str | None = typer.Option(None, help="Column with the model's score, if there is one."),
    output_root: str = typer.Option("start_output", help="Folder for the report and ledger."),
) -> None:
    """Check a table for leakage and other data problems. Exit code 1 on a failure or a leak."""
    from start.connectors import load_local_file
    from start.core.schemas import Status
    from start.evidence.ledger import EvidenceLedger
    from start.orchestration.pipeline import review_dataframes
    from start.reporting import render_markdown

    for path in (data, test):
        if path is not None and not path.is_file():
            raise typer.BadParameter(f"No such file: {path}")
    train_df = load_local_file(data)
    test_df = load_local_file(test) if test else None
    for column in (target, score):
        if column and column not in train_df.columns:
            raise typer.BadParameter(f"'{column}' is not a column. Found: {', '.join(train_df.columns)}")
    config = StartConfig()
    config.output.root = output_root
    config.test_families.enabled = ["preprocessing", "supervised"] if score else ["preprocessing"]
    result = review_dataframes(train_df, test_df, target_column=target, score_column=score, config=config)
    order = {Status.FAIL: 0, Status.ERROR: 1, Status.WARN: 2}
    flagged = sorted((r for r in result.evidence if r.status in order), key=lambda r: order[r.status])
    # Outliers and similar warnings are worth reading but do not have to stop a pipeline.
    blocking = [r for r in flagged if r.status != Status.WARN or "leakage" in r.test_id]
    for r in sorted(flagged, key=lambda r: r not in blocking):
        label = "note" if r not in blocking else r.status.value.upper()
        print(f"{label:<5} {r.test_name}\n      {r.interpretation}")
    root = Path(output_root)
    report = root / f"{result.run_id}.md"
    report.write_text(render_markdown(result), encoding="utf-8")
    ledger = EvidenceLedger(root / config.output.ledger_file, root / config.output.evidence_store)
    skipped = sum(r.status == Status.SKIPPED for r in result.evidence)
    print(
        f"\n{len(result.evidence)} checks: {len(blocking)} flagged, "
        f"{len(flagged) - len(blocking)} notes, {skipped} not applicable"
    )
    print(f"Report      {report}")
    print(f"Final hash  {ledger.head()}")
    if blocking:
        raise typer.Exit(code=1)


@app.command("propensity-demo")
def propensity_demo(
    non_interactive: bool = typer.Option(
        False, "--non-interactive", help="Run with safe defaults, no prompts."
    ),
    model: str = typer.Option("random_forest", help="random_forest | xgboost | lightgbm."),
    tuning: str = typer.Option("none", help="none | grid | random | optuna."),
    cv: int = typer.Option(None, help="K for K-fold CV (3 or 5); omit for holdout."),
    cohort: str = typer.Option("test", help="Sensitivity cohort: test | oos | development."),
    seed: int = typer.Option(42, help="Random seed."),
    output_root: str = typer.Option("start_output", help="Output directory root."),
    train: str = typer.Option(None, help="Your train data (csv/parquet/feather/Delta dir)."),
    test: str = typer.Option(None, help="Your test data; omit to auto-split train."),
    oos: str = typer.Option(None, help="Your out-of-sample data; omit to auto-split train."),
    target: str = typer.Option(None, help="Target column name in your data."),
    agent_mode: str = typer.Option(
        "deterministic", "--agent-mode", help="deterministic | llm (evidence-grounded)."
    ),
    llm_provider: str = typer.Option(
        None, help="Agent LLM provider override (none | openai | anthropic | ... )."
    ),
) -> None:
    """Propensity-style model review demo: 60/20/20 split, feature checks,
    model + tuning choice, train/test/OOS metrics, explainability with honest
    SHAP fallback, top-feature shock sensitivity, full evidence pipeline."""
    from start.modeling.data import TARGET_COLUMN
    from start.modeling.propensity import PropensityOptions, prompt_options, run_propensity_demo

    opts = PropensityOptions(
        model=model,
        tuning=tuning,
        cv_folds=cv,
        sensitivity_cohort=cohort,
        seed=seed,
        output_root=output_root,
        train_path=train,
        test_path=test,
        oos_path=oos,
        target_column=target or TARGET_COLUMN,
        agent_mode=agent_mode,
        llm_provider=llm_provider or "",
    )
    if not non_interactive:
        opts = prompt_options(initial=opts)
    run_propensity_demo(opts)


@app.command()
def recommend(
    train: str = typer.Argument(..., help="Dataset file (csv/parquet/feather/Delta dir)."),
    target: str = typer.Option(None, help="Target column name."),
    timestamp_col: str = typer.Option(None, help="Timestamp column, if time-indexed."),
    entity_col: str = typer.Option(None, help="Entity/ID column, if panel-structured."),
    dataset_type: str = typer.Option(
        "auto",
        help="Declare a domain type (limit_order_book | tick_events | volatility_surface | "
        "panel_time_series | time_series | text_alternative | tabular); 'auto' infers.",
    ),
) -> None:
    """Profile a dataset, recommend candidate models, and produce a
    model/dataset-specific validation plan (available-now vs roadmap)."""
    from start.agents import ModelRecommendationAgent, ValidationPlannerAgent
    from start.connectors import load_local_file
    from start.taxonomy import profile_dataset

    df = load_local_file(train)
    profile = profile_dataset(
        df,
        target_column=target,
        timestamp_column=timestamp_col,
        entity_id_column=entity_col,
        declared_type=dataset_type,
    )
    console.print("\n[bold]Dataset profile[/bold]")
    console.print(f"  {profile.describe()}")

    console.print("\n[bold]Model recommendations[/bold]")
    for line in ModelRecommendationAgent().recommend(profile):
        console.print(f"  {line}")

    plan = ValidationPlannerAgent().plan_for(profile)
    console.print("\n[bold]Validation plan[/bold]")
    console.print(f"  model family: {plan['model_family']} | dataset type: {plan['dataset_type']}")
    console.print("  available now:")
    for item in plan["available_now"] or ["  (none registered for this type yet)"]:
        console.print(f"    - {item}")
    console.print("  roadmap:")
    for item in plan["roadmap"] or ["  (none)"]:
        console.print(f"    - {item}")
    console.print(
        "\n  explainability route — implemented: "
        f"{', '.join(plan['explainability']['implemented']) or 'none'}; "
        f"roadmap: {', '.join(plan['explainability']['roadmap']) or 'none'}"
    )


def _resolve_agent_llm(
    llm_provider: str | None,
    cfg,
    *,
    agent_mode: str = "deterministic",
    prompt_for_key: bool | None = None,
    allow_fallback: bool = False,
) -> tuple[str, object, bool]:
    """Resolve the agent-layer LLM provider from CLI flag > config.

    In llm mode, makes sure the provider's API key is available for this
    session: read from the environment, or — on an interactive terminal, or
    when --prompt-for-key is passed — collected via a hidden getpass prompt.
    The key is set for the current process only and never echoed, logged, or
    persisted. Missing key with prompting disabled fails clearly unless
    --allow-deterministic-fallback was given; never a silent fallback."""
    from start.core.config import LLMConfig
    from start.providers.keys import ensure_provider_key, key_required
    from start.providers.llm import get_llm_provider

    name = llm_provider or cfg.agent.llm_provider or cfg.llm.provider or "none"
    if agent_mode == "llm" and key_required(name):
        status = ensure_provider_key(name, prompt_for_key=prompt_for_key)
        if not status.ok:
            if allow_fallback:
                console.print(
                    f"[yellow]WARNING: {status.env_var} is not set and prompting is "
                    f"disabled; falling back to deterministic mode per configuration.[/yellow]"
                )
                return "none", get_llm_provider(LLMConfig(provider="none")), True
            console.print(
                f"[red]Missing {status.env_var} for provider '{name}'. Set the "
                f"environment variable, re-run with --prompt-for-key to enter it "
                f"securely, or pass --allow-deterministic-fallback.[/red]"
            )
            raise typer.Exit(code=1)
    return name, get_llm_provider(LLMConfig(provider=cast(Any, name), model=cfg.llm.model)), False


def _load_review(
    config: str,
    agent_mode: str,
    llm_provider: str | None,
    run_id: str,
    evidence_dir: str,
    ledger: str,
    prompt_for_key: bool | None = None,
    allow_fallback: bool = False,
):
    from start.agents.review import load_run_records, run_agent_review

    cfg = load_config(config)
    root = evidence_dir or cfg.output.root
    resolved_run, records = load_run_records(root, ledger, run_id)
    name, llm, fell_back = _resolve_agent_llm(
        llm_provider,
        cfg,
        agent_mode=agent_mode,
        prompt_for_key=prompt_for_key,
        allow_fallback=allow_fallback,
    )
    if fell_back:
        agent_mode = "deterministic"  # CLI already printed the explicit warning
    review = run_agent_review(
        records,
        mode=agent_mode,
        llm=llm,
        policy_hash=records[0].policy_hash if records else None,
    )
    return resolved_run, records, review


def _print_review_sections(run_id: str, review, sections: tuple[str, ...]) -> None:
    console.print(
        f"\n[bold]Agent review — run {run_id}[/bold] | mode: {review.mode}"
        + (f" | provider: {review.llm_provider}" if review.mode == "llm" else "")
    )
    for note in review.notes:
        console.print(f"  [yellow]{note}[/yellow]")
    titles = {
        "review_plan": "Review plan",
        "suggested_tests": "Suggested next tests",
        "findings": "Model findings",
        "challenge_memo": "Challenge memo",
        "missing_evidence": "Missing evidence",
        "governance": "Governance assessment",
    }
    for key in sections:
        if key == "signoff":
            console.print("\n[bold]Sign-off recommendation[/bold]")
            console.print(f"  {review.signoff}")
            continue
        items = getattr(review, key)
        console.print(f"\n[bold]{titles[key]}[/bold]")
        for item in items:
            console.print(f"  - {item}")
    console.print(
        f"\nEvidence critique status: "
        f"{'[green]PASSED[/green]' if review.critique_ok else '[red]FAILED[/red]'}"
    )


_AGENT_OPTS = {
    "config": typer.Option(DEFAULT_CONFIG, help="Path to YAML config."),
    "agent_mode": typer.Option("deterministic", help="deterministic | llm."),
    "llm_provider": typer.Option(
        None, help="none | openai | anthropic | grok | huggingface | hf_local | enterprise_llm_gateway."
    ),
    "run_id": typer.Option("latest", help="RUN-... id from the ledger, or 'latest'."),
    "evidence_dir": typer.Option("", help="Output root holding the ledger (default: config output root)."),
    "ledger": typer.Option("ledger.jsonl", help="Ledger filename."),
}


@app.command("agent-review")
def agent_review_cmd(
    config: str = _AGENT_OPTS["config"],
    prompt_for_key: bool = typer.Option(
        None,
        "--prompt-for-key/--no-prompt-for-key",
        help="Securely prompt for a missing API key (default: only on interactive terminals).",
    ),
    allow_fallback: bool = typer.Option(
        False, "--allow-deterministic-fallback", help="Fall back instead of failing on a missing key."
    ),
    agent_mode: str = typer.Option("deterministic", "--agent-mode", help="deterministic | llm."),
    llm_provider: str = _AGENT_OPTS["llm_provider"],
    run_id: str = _AGENT_OPTS["run_id"],
    evidence_dir: str = _AGENT_OPTS["evidence_dir"],
    ledger: str = _AGENT_OPTS["ledger"],
) -> None:
    """Full dual-mode agent review over stored evidence: plan, suggestions,
    findings, challenge memo, missing evidence, governance, and sign-off."""
    resolved_run, _, review = _load_review(
        config, agent_mode, llm_provider, run_id, evidence_dir, ledger, prompt_for_key, allow_fallback
    )
    _print_review_sections(
        resolved_run,
        review,
        (
            "review_plan",
            "suggested_tests",
            "findings",
            "challenge_memo",
            "missing_evidence",
            "governance",
            "signoff",
        ),
    )


@app.command("review-plan")
def review_plan_cmd(
    config: str = _AGENT_OPTS["config"],
    prompt_for_key: bool = typer.Option(
        None,
        "--prompt-for-key/--no-prompt-for-key",
        help="Securely prompt for a missing API key (default: only on interactive terminals).",
    ),
    allow_fallback: bool = typer.Option(
        False, "--allow-deterministic-fallback", help="Fall back instead of failing on a missing key."
    ),
    agent_mode: str = typer.Option("deterministic", "--agent-mode"),
    llm_provider: str = _AGENT_OPTS["llm_provider"],
    run_id: str = _AGENT_OPTS["run_id"],
    evidence_dir: str = _AGENT_OPTS["evidence_dir"],
    ledger: str = _AGENT_OPTS["ledger"],
) -> None:
    """Review plan for a stored run."""
    resolved_run, _, review = _load_review(
        config, agent_mode, llm_provider, run_id, evidence_dir, ledger, prompt_for_key, allow_fallback
    )
    _print_review_sections(resolved_run, review, ("review_plan",))


@app.command("suggest-tests")
def suggest_tests_cmd(
    config: str = _AGENT_OPTS["config"],
    prompt_for_key: bool = typer.Option(
        None,
        "--prompt-for-key/--no-prompt-for-key",
        help="Securely prompt for a missing API key (default: only on interactive terminals).",
    ),
    allow_fallback: bool = typer.Option(
        False, "--allow-deterministic-fallback", help="Fall back instead of failing on a missing key."
    ),
    agent_mode: str = typer.Option("deterministic", "--agent-mode"),
    llm_provider: str = _AGENT_OPTS["llm_provider"],
    run_id: str = _AGENT_OPTS["run_id"],
    evidence_dir: str = _AGENT_OPTS["evidence_dir"],
    ledger: str = _AGENT_OPTS["ledger"],
) -> None:
    """Suggested next validation tests for a stored run."""
    resolved_run, _, review = _load_review(
        config, agent_mode, llm_provider, run_id, evidence_dir, ledger, prompt_for_key, allow_fallback
    )
    _print_review_sections(resolved_run, review, ("suggested_tests", "missing_evidence"))


@app.command("challenge-findings")
def challenge_findings_cmd(
    config: str = _AGENT_OPTS["config"],
    prompt_for_key: bool = typer.Option(
        None,
        "--prompt-for-key/--no-prompt-for-key",
        help="Securely prompt for a missing API key (default: only on interactive terminals).",
    ),
    allow_fallback: bool = typer.Option(
        False, "--allow-deterministic-fallback", help="Fall back instead of failing on a missing key."
    ),
    agent_mode: str = typer.Option("deterministic", "--agent-mode"),
    llm_provider: str = _AGENT_OPTS["llm_provider"],
    run_id: str = _AGENT_OPTS["run_id"],
    evidence_dir: str = _AGENT_OPTS["evidence_dir"],
    ledger: str = _AGENT_OPTS["ledger"],
) -> None:
    """Adversarial challenge memo for a stored run."""
    resolved_run, _, review = _load_review(
        config, agent_mode, llm_provider, run_id, evidence_dir, ledger, prompt_for_key, allow_fallback
    )
    _print_review_sections(resolved_run, review, ("findings", "challenge_memo"))


@app.command("signoff")
def signoff_cmd(
    config: str = _AGENT_OPTS["config"],
    prompt_for_key: bool = typer.Option(
        None,
        "--prompt-for-key/--no-prompt-for-key",
        help="Securely prompt for a missing API key (default: only on interactive terminals).",
    ),
    allow_fallback: bool = typer.Option(
        False, "--allow-deterministic-fallback", help="Fall back instead of failing on a missing key."
    ),
    agent_mode: str = typer.Option("deterministic", "--agent-mode"),
    llm_provider: str = _AGENT_OPTS["llm_provider"],
    run_id: str = _AGENT_OPTS["run_id"],
    evidence_dir: str = _AGENT_OPTS["evidence_dir"],
    ledger: str = _AGENT_OPTS["ledger"],
) -> None:
    """Governance assessment and sign-off recommendation for a stored run."""
    resolved_run, _, review = _load_review(
        config, agent_mode, llm_provider, run_id, evidence_dir, ledger, prompt_for_key, allow_fallback
    )
    _print_review_sections(resolved_run, review, ("governance", "signoff"))


@app.command("llm-check")
def llm_check(
    llm_provider: str = typer.Option(..., "--llm-provider", help="Provider to verify."),
    prompt_for_key: bool = typer.Option(
        None,
        "--prompt-for-key/--no-prompt-for-key",
        help="Securely prompt for a missing API key (default: only on interactive terminals).",
    ),
) -> None:
    """Verify an LLM provider end to end: dependency installed, key available
    (or securely prompted), one synthetic-evidence test call, and the output
    checked against the evidence citation gate. No raw data is ever sent."""
    from start.providers.keys import (
        PROVIDER_KEY_ENV,
        dependency_available,
        ensure_provider_key,
        run_llm_check,
    )

    if llm_provider not in PROVIDER_KEY_ENV:
        console.print(
            f"[red]Unknown provider '{llm_provider}'. Known: {', '.join(sorted(PROVIDER_KEY_ENV))}[/red]"
        )
        raise typer.Exit(code=1)

    dep_ok, dep_msg = dependency_available(llm_provider)
    console.print(f"Provider: {llm_provider}")
    console.print(f"Dependency: {dep_msg}")
    if not dep_ok:
        raise typer.Exit(code=1)

    if llm_provider == "none":
        console.print("Mode: deterministic (no key, no LLM — this is the default and is fully supported)")
        return
    if llm_provider == "enterprise_llm_gateway":
        console.print(
            "Mode: placeholder — enterprise_llm_gateway has no public implementation; "
            "provide a private one outside this repository."
        )
        return

    status = ensure_provider_key(llm_provider, prompt_for_key=prompt_for_key)
    console.print(f"Key source: {status.source}")
    if not status.ok and llm_provider != "hf_local":
        console.print(f"[red]Missing {status.env_var}; set it or re-run with --prompt-for-key.[/red]")
        raise typer.Exit(code=1)

    result = run_llm_check(llm_provider)
    console.print(f"Mode: {result['mode']}")
    console.print(f"Synthetic evidence sent: {result['synthetic_evidence_sent']}")
    console.print(f"Raw dataset sent: {result['raw_dataset_sent']}")
    console.print(f"Critique: {result['critique']}")
    if result["critique"] == "failed":
        raise typer.Exit(code=1)


review_app = typer.Typer(
    name="review",
    help="StART: Standardized Agentic Reusable Tests — consolidated review commands.",
    no_args_is_help=False,
    context_settings={"allow_interspersed_args": True},
)
app.add_typer(review_app, name="review")

# Stripe-agnostic surface. Imported here rather than defined inline because
# everything it reaches is standard-library only, so `start risk` and
# `start attest` keep working when the modelling stack is absent or broken —
from start.cli.keys_cli import keys_app  # noqa: E402
from start.cli.provider_cli import provider_app  # noqa: E402
from start.cli.risk_cli import attest_app, risk_app  # noqa: E402

app.add_typer(risk_app, name="risk")
app.add_typer(attest_app, name="attest")
app.add_typer(keys_app, name="keys")
app.add_typer(provider_app, name="provider")


@review_app.callback(invoke_without_command=True)
def review_callback(
    ctx: typer.Context,
    data: str = typer.Argument(
        None, help="Dataset path (csv/tsv/parquet/feather/excel/json/jsonl). Omit for the demo dataset."
    ),
    non_interactive: bool = typer.Option(
        False, "--non-interactive", help="Run with the given flags, no prompts."
    ),
    target: str = typer.Option(None, help="Target column. Omit to let discovery propose one."),
    task: str = typer.Option(None, "--task", help="Override task inference (e.g. binary_classification)."),
    split_strategy: str = typer.Option(
        "stratified", help="random | stratified | time_based | group | custom."
    ),
    architecture: str = typer.Option(
        "mlp", help="Tabular family: mlp | residual_mlp | wide_deep | catboost | distributed_random_forest."
    ),
    activation: str = typer.Option("relu", help="relu | leaky_relu | gelu | tanh | selu | elu."),
    explain_method: str = typer.Option(
        "integrated_gradients", help="integrated_gradients | gradient_shap | permutation."
    ),
    robustness: str = typer.Option("standard", help="Robustness suite: standard | extended."),
    agent_mode: str = typer.Option(
        "deterministic", "--agent-mode", help="deterministic | llm (evidence-grounded)."
    ),
    llm_provider: str = typer.Option(
        "none",
        "--llm-provider",
        "--provider",
        help="LLM provider (none | openai | anthropic | grok | gateway | enterprise_llm_gateway).",
    ),
    model: str = typer.Option(None, "--model", help="Model name for the chosen LLM provider."),
    answers: str = typer.Option(
        None,
        "--answers",
        help="File with newline-delimited answers (test affordance only; refused in enterprise).",
    ),
    transcript: str = typer.Option(
        None, "--transcript", help="File to save the review interaction transcript."
    ),
    run_dl: bool = typer.Option(
        False, "--run-dl/--no-run-dl", help="Train a tabular DL model (binary classification)."
    ),
    enterprise: bool = typer.Option(
        True,
        "--enterprise/--standard",
        help="Enterprise committee review (DEFAULT): evidence-first committee "
        "cards, dataset/FE transparency, ValidationAgent sensitivity review, "
        "evidence-weighted signoff, adapter transparency, and dashboard.html/.json/.md. "
        "Use --standard for the legacy/basic review.",
    ),
    cost: str = typer.Option(
        "balanced",
        "--cost",
        help="Which errors are costlier: balanced | false_negatives | false_positives. "
        "Routes the primary metric (e.g. false_negatives -> recall/PR-AUC).",
    ),
    accept_recommendations: bool = typer.Option(
        False,
        "--accept-recommendations",
        help="Auto-accept agent recommendations (architecture, feature engineering).",
    ),
    show_progress: bool = typer.Option(
        True, "--show-progress/--no-progress", help="Show progress bars and percentages."
    ),
    output_root: str = typer.Option("start_output", help="Output directory root."),
    seed: int = typer.Option(42, help="Random seed."),
    open_figures: bool = typer.Option(
        True, "--open-figures/--no-open-figures", help="Open generated PNG figures in the system viewer."
    ),
    figure_delay: float = typer.Option(
        1.5, "--figure-delay", help="Delay between opening figures in seconds."
    ),
    execution_mode: str = typer.Option(
        "linear", "--execution-mode", help="Execution mode: linear (default) | graph (cyclic remediation)."
    ),
    trace: str = typer.Option("off", "--trace", help="Trace mode: off | summary | engineering | debug."),
) -> None:
    """Run the StART model review setup wizard or run a standard non-interactive review."""
    if ctx.invoked_subcommand is not None:
        return

    import os

    if answers and os.environ.get("START_PROFILE") == "enterprise":
        console.print(
            "[red]--answers is a test-harness affordance and is refused under the enterprise profile.[/red]"
        )
        raise typer.Exit(code=1)

    if llm_provider not in ("none", "") and agent_mode == "deterministic":
        agent_mode = "llm"

    # If it is interactive:
    if not non_interactive:
        from start.review.architecture import ReviewDomain
        from start.review.executor import run_market_treasury_review
        from start.review.multiline_input import ReviewCancelled
        from start.review.wizard import run_review_wizard

        try:
            wizard_state = run_review_wizard(seed=seed)
            bundle = wizard_state["bundle"]
            if ReviewDomain.PREDICTIVE in bundle.domains and (
                ReviewDomain.MARKET not in bundle.domains and ReviewDomain.TREASURY not in bundle.domains
            ):
                # Pure Predictive
                config_state = wizard_state["predictive_config"]
                selection = config_state.get("dataset_selection")
                data_path_sel = selection.source_path if selection else None
                target = config_state.get("target_column")
                run_dl = config_state.get("workflow_mode") == "Deep Learning Suite"

                from start.interactive_review import (
                    ReviewConfig,
                    run_interactive_review,
                )

                cfg = ReviewConfig(
                    data_path=data_path_sel,
                    target=target,
                    dataset_selection=selection,
                    sequence_bundle=config_state.get("sequence_bundle"),
                    task_override=config_state.get("task_type", task),
                    split_strategy=config_state.get("split_strategy_name", "stratified"),
                    architecture_family=config_state.get("model", architecture),
                    activation=config_state.get("activation", activation),
                    explain_method=config_state.get("explain_method", explain_method),
                    robustness_suite=robustness,
                    agent_mode=config_state.get("agent_mode", agent_mode),
                    llm_provider=config_state.get("llm_provider", llm_provider),
                    run_dl=run_dl,
                    enterprise_mode=enterprise,
                    execution_mode=execution_mode,
                    costlier_errors=cost,
                    accept_recommendations=accept_recommendations,
                    show_progress=show_progress,
                    non_interactive=non_interactive,
                    output_root=output_root,
                    seed=seed,
                    class_weight=config_state.get("class_weight"),
                    preset_key=config_state.get("preset_key"),
                    custom_space=config_state.get("custom_tuning_params"),
                    tuning_strategy=config_state.get("tuning_strategy", "none"),
                    tuning_trials=config_state.get("tuning_trials", 0),
                    k_folds=config_state.get("k_folds", 3),
                    validation_scheme=config_state.get("validation_scheme", "holdout"),
                    objective=config_state.get("business_context", ""),
                    llm_model=config_state.get("llm_model") or model,
                    open_figures=open_figures,
                    figure_delay=figure_delay,
                )
                cfg.train_prop = config_state.get("split_proportions", (0.60, 0.20, 0.20))[0]
                cfg.test_prop = config_state.get("split_proportions", (0.60, 0.20, 0.20))[1]
                cfg.oos_prop = config_state.get("split_proportions", (0.60, 0.20, 0.20))[2]

                if config_state.get("clarification"):
                    cfg.notes.append(f"User clarification: {config_state['clarification']}")
                    from start.interactive_review import _infer_cost_priority

                    inferred = _infer_cost_priority(config_state["clarification"])
                    if inferred:
                        cfg.costlier_errors = inferred
                run_interactive_review(cfg)
                return

            elif ReviewDomain.MARKET in bundle.domains or ReviewDomain.TREASURY in bundle.domains:
                # Market / Treasury / Cross-domain Market+Treasury
                if ReviewDomain.PREDICTIVE in bundle.domains:
                    config_state = wizard_state["predictive_config"]
                    selection = config_state.get("dataset_selection")
                    data_path_sel = selection.source_path if selection else None
                    target = config_state.get("target_column")
                    run_dl = config_state.get("workflow_mode") == "Deep Learning Suite"
                    from start.interactive_review import (
                        ReviewConfig,
                        run_interactive_review,
                    )

                    p_cfg = ReviewConfig(
                        data_path=data_path_sel,
                        target=target,
                        dataset_selection=selection,
                        architecture_family=config_state.get("model", architecture),
                        activation=config_state.get("activation", activation),
                        run_dl=run_dl,
                        enterprise_mode=enterprise,
                        output_root=output_root,
                        seed=seed,
                    )
                    run_interactive_review(p_cfg)

                run_market_treasury_review(bundle, output_root=output_root, interactive=True)
                return
        except ReviewCancelled:
            console.print("[yellow]Review cancelled by reviewer.[/yellow]")
            raise typer.Exit(code=1) from None

    from start.interactive_review import (
        ReviewConfig,
        prompt_review_config,
        run_interactive_review,
    )

    cfg = ReviewConfig(
        data_path=data,
        target=target,
        task_override=task,
        split_strategy=split_strategy,
        architecture_family=architecture,
        activation=activation,
        explain_method=explain_method,
        robustness_suite=robustness,
        agent_mode=agent_mode,
        llm_provider=llm_provider,
        llm_model=model,
        run_dl=run_dl,
        enterprise_mode=enterprise,
        execution_mode=execution_mode,
        costlier_errors=cost,
        accept_recommendations=accept_recommendations,
        show_progress=show_progress,
        non_interactive=non_interactive,
        output_root=output_root,
        seed=seed,
        open_figures=open_figures,
        figure_delay=figure_delay,
    )
    try:
        if not non_interactive:
            cfg = prompt_review_config(initial=cfg)
        run_interactive_review(cfg)
    except ReviewCancelled:
        console.print("[yellow]Review cancelled by reviewer.[/yellow]")
        raise typer.Exit(code=1) from None


@review_app.command("propensity-demo")
def review_propensity_demo(
    non_interactive: bool = typer.Option(
        False, "--non-interactive", help="Run with safe defaults, no prompts."
    ),
    model: str = typer.Option(
        "random_forest", help="random_forest | xgboost | lightgbm | catboost | distributed_random_forest."
    ),
    tuning: str = typer.Option("none", help="none | grid | random | optuna."),
    cv: int = typer.Option(None, help="K for K-fold CV (3 or 5); omit for holdout."),
    cohort: str = typer.Option("test", help="Sensitivity cohort: test | oos | development."),
    seed: int = typer.Option(42, help="Random seed."),
    output_root: str = typer.Option("start_output", help="Output directory root."),
    train: str = typer.Option(None, help="Your train data (csv/parquet/feather/Delta dir)."),
    test: str = typer.Option(None, help="Your test data; omit to auto-split train."),
    oos: str = typer.Option(None, help="Your out-of-sample data; omit to auto-split train."),
    target: str = typer.Option(None, help="Target column name in your data."),
    agent_mode: str = typer.Option(
        "deterministic", "--agent-mode", help="deterministic | llm (evidence-grounded)."
    ),
    llm_provider: str = typer.Option(
        None, help="Agent LLM provider override (none | openai | anthropic | ... )."
    ),
) -> None:
    """Propensity-style model review demo: 60/20/20 split, feature checks, model + tuning choice."""
    from start.modeling.data import TARGET_COLUMN
    from start.modeling.propensity import PropensityOptions, prompt_options, run_propensity_demo

    opts = PropensityOptions(
        model=model,
        tuning=tuning,
        cv_folds=cv,
        sensitivity_cohort=cohort,
        seed=seed,
        output_root=output_root,
        train_path=train,
        test_path=test,
        oos_path=oos,
        target_column=target or TARGET_COLUMN,
        agent_mode=agent_mode,
        llm_provider=llm_provider or "",
    )
    if not non_interactive:
        opts = prompt_options(initial=opts)
    run_propensity_demo(opts)


@app.command("workflow")
@review_app.command("run-workflow")
def review_run_workflow_cmd(
    workflow: str = typer.Argument(
        "predictive_ml", help="Workflow ID (predictive_ml, deep_learning, quantitative_finance, etc.)"
    ),
    context: str = typer.Option(
        None,
        "--context",
        "-c",
        help="Context ID (institutional_credit_v1, deep_learning_v1, institutional_market_v1)",
    ),
    seed: int = typer.Option(42, "--seed", help="Deterministic random seed"),
    output_root: str = typer.Option("start_output", "--output-root", help="Output directory root"),
    trace: str = typer.Option("off", "--trace", help="Trace mode: off | summary | engineering | debug"),
) -> None:
    """Execute a canonical StART workflow using the shared execution service."""
    import uuid

    from start.runtime import CanonicalExecutionService

    observer = None
    runtime_sink = None
    runtime_run_id = None
    if trace.lower() in ("engineering", "summary", "debug"):
        from start.review.terminal_observability import (
            RuntimePresentationSink,
            TerminalReviewObserver,
        )

        runtime_run_id = f"RUN-{uuid.uuid4().hex[:8]}"
        observer = TerminalReviewObserver(
            runtime_run_id,
            console=console,
            session_kind="C",
            control_plane=True,
        )
        runtime_sink = RuntimePresentationSink(observer, workflow_id=workflow)

    context_id = context or (
        "institutional_market_v1"
        if workflow == "quantitative_finance"
        else ("deep_learning_v1" if workflow == "deep_learning" else "institutional_credit_v1")
    )

    console.print(
        f"[bold cyan]Executing Canonical Workflow '{workflow}' on Context '{context_id}' (seed={seed}, trace={trace})...[/bold cyan]"
    )
    res = CanonicalExecutionService.execute(
        workflow_id=workflow,
        context_id=context_id,
        seed=seed,
        output_root=output_root,
        trace_mode=trace,
        run_id=runtime_run_id,
        event_sink=runtime_sink,
    )
    console.print(f"[green]Workflow '{workflow}' completed successfully -> {res.output_path}[/green]")
    console.print(
        f"Records: {len(res.records)} | Governance: {res.governance_disposition} | Merkle: {str(res.merkle_root)[:16]}"
    )

    if observer is not None:
        observer.session_completed(source_component="start.cli.main")
        observer.export(Path(res.output_path) / "presentation_events.json")
        res.workflow_coherence = observer.coherence_envelope
        res.run_outcome_capsule = observer.outcome_capsule


@review_app.command("agent-review")
def review_agent_review_cmd(
    config: str = _AGENT_OPTS["config"],
    prompt_for_key: bool = typer.Option(
        None,
        "--prompt-for-key/--no-prompt-for-key",
        help="Securely prompt for a missing API key (default: only on interactive terminals).",
    ),
    allow_fallback: bool = typer.Option(
        False, "--allow-deterministic-fallback", help="Fall back instead of failing on a missing key."
    ),
    agent_mode: str = typer.Option("deterministic", "--agent-mode", help="deterministic | llm."),
    llm_provider: str = _AGENT_OPTS["llm_provider"],
    run_id: str = _AGENT_OPTS["run_id"],
    evidence_dir: str = _AGENT_OPTS["evidence_dir"],
    ledger: str = _AGENT_OPTS["ledger"],
) -> None:
    """Full dual-mode agent review over stored evidence."""
    agent_review_cmd(
        config, prompt_for_key, allow_fallback, agent_mode, llm_provider, run_id, evidence_dir, ledger
    )


@review_app.command("review-plan")
def review_review_plan_cmd(
    config: str = _AGENT_OPTS["config"],
    prompt_for_key: bool = typer.Option(
        None,
        "--prompt-for-key/--no-prompt-for-key",
        help="Securely prompt for a missing API key (default: only on interactive terminals).",
    ),
    allow_fallback: bool = typer.Option(
        False, "--allow-deterministic-fallback", help="Fall back instead of failing on a missing key."
    ),
    agent_mode: str = typer.Option("deterministic", "--agent-mode"),
    llm_provider: str = _AGENT_OPTS["llm_provider"],
    run_id: str = _AGENT_OPTS["run_id"],
    evidence_dir: str = _AGENT_OPTS["evidence_dir"],
    ledger: str = _AGENT_OPTS["ledger"],
) -> None:
    """Review plan for a stored run."""
    review_plan_cmd(
        config, prompt_for_key, allow_fallback, agent_mode, llm_provider, run_id, evidence_dir, ledger
    )


@review_app.command("suggest-tests")
def review_suggest_tests_cmd(
    config: str = _AGENT_OPTS["config"],
    prompt_for_key: bool = typer.Option(
        None,
        "--prompt-for-key/--no-prompt-for-key",
        help="Securely prompt for a missing API key (default: only on interactive terminals).",
    ),
    allow_fallback: bool = typer.Option(
        False, "--allow-deterministic-fallback", help="Fall back instead of failing on a missing key."
    ),
    agent_mode: str = typer.Option("deterministic", "--agent-mode"),
    llm_provider: str = _AGENT_OPTS["llm_provider"],
    run_id: str = _AGENT_OPTS["run_id"],
    evidence_dir: str = _AGENT_OPTS["evidence_dir"],
    ledger: str = _AGENT_OPTS["ledger"],
) -> None:
    """Suggested next validation tests for a stored run."""
    suggest_tests_cmd(
        config, prompt_for_key, allow_fallback, agent_mode, llm_provider, run_id, evidence_dir, ledger
    )


@review_app.command("challenge-findings")
def review_challenge_findings_cmd(
    config: str = _AGENT_OPTS["config"],
    prompt_for_key: bool = typer.Option(
        None,
        "--prompt-for-key/--no-prompt-for-key",
        help="Securely prompt for a missing API key (default: only on interactive terminals).",
    ),
    allow_fallback: bool = typer.Option(
        False, "--allow-deterministic-fallback", help="Fall back instead of failing on a missing key."
    ),
    agent_mode: str = typer.Option("deterministic", "--agent-mode"),
    llm_provider: str = _AGENT_OPTS["llm_provider"],
    run_id: str = _AGENT_OPTS["run_id"],
    evidence_dir: str = _AGENT_OPTS["evidence_dir"],
    ledger: str = _AGENT_OPTS["ledger"],
) -> None:
    """Adversarial challenge memo for a stored run."""
    challenge_findings_cmd(
        config, prompt_for_key, allow_fallback, agent_mode, llm_provider, run_id, evidence_dir, ledger
    )


@review_app.command("signoff")
def review_signoff_cmd(
    config: str = _AGENT_OPTS["config"],
    prompt_for_key: bool = typer.Option(
        None,
        "--prompt-for-key/--no-prompt-for-key",
        help="Securely prompt for a missing API key (default: only on interactive terminals).",
    ),
    allow_fallback: bool = typer.Option(
        False, "--allow-deterministic-fallback", help="Fall back instead of failing on a missing key."
    ),
    agent_mode: str = typer.Option("deterministic", "--agent-mode"),
    llm_provider: str = _AGENT_OPTS["llm_provider"],
    run_id: str = _AGENT_OPTS["run_id"],
    evidence_dir: str = _AGENT_OPTS["evidence_dir"],
    ledger: str = _AGENT_OPTS["ledger"],
) -> None:
    """Governance assessment and sign-off recommendation for a stored run."""
    signoff_cmd(
        config, prompt_for_key, allow_fallback, agent_mode, llm_provider, run_id, evidence_dir, ledger
    )


@app.command("verify-live-agents")
def verify_live_agents(
    provider: str = typer.Option("openai", help="LLM provider: openai | anthropic"),
) -> None:
    """Execute live model discovery and Q&A integration tests to verify the release gate."""
    import os

    # Load env variables from .env or ~/.env if available
    for env_path in (".env", os.path.expanduser("~/.env")):
        if os.path.exists(env_path):
            with open(env_path) as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith("#") and "=" in line:
                        k, v = line.split("=", 1)
                        k, v = k.strip(), v.strip()
                        if v.startswith(('"', "'")) and v.endswith(v[0]):
                            v = v[1:-1]
                        if k and v and k not in os.environ:
                            os.environ[k] = v

    from start.agent_dialogue import AgentContext, ask_agent
    from start.core.config import LLMConfig
    from start.providers.llm import get_llm_provider
    from start.providers.model_discovery import RealProviderModelDiscovery
    from start.review_session import ReviewSession

    console.print(f"[bold]Starting Live Release-Gate Verification for {provider}...[/bold]")

    # 1. Discover models
    discovery = RealProviderModelDiscovery()
    models = discovery.list_models(provider)
    if not models:
        console.print(
            f"[red]Error: Live model discovery returned no models. "
            f"Verify {provider.upper()}_API_KEY is correct.[/red]"
        )
        raise typer.Exit(code=1)

    selected_model = models[0]
    console.print(f"  Live model discovery: PASSED (found {len(models)} models, selected '{selected_model}')")

    # 2. Resolve LLM provider
    llm = get_llm_provider(LLMConfig(provider=cast(Any, provider), model=selected_model))
    if llm.name == "none":
        console.print("[red]Error: Failed to instantiate live LLM provider (returned NoLLMProvider).[/red]")
        raise typer.Exit(code=1)

    session = ReviewSession(run_id="SMOKE-TEST")

    # 3. Query ArchitectureReviewAgent
    q1 = (
        "Why is LSTM appropriate for a 600-row tabular multiclass dataset "
        "when no temporal sequence structure was detected? "
        "Compare it with MLP, XGBoost and Wide & Deep."
    )
    ctx1 = AgentContext(
        agent="ArchitectureReviewAgent",
        recommendation="lstm",
        reason="LSTM was chosen by wizard.",
        risk_if_ignored="Potential suboptimal performance.",
        alternatives=[{"family": "mlp"}, {"family": "xgboost"}, {"family": "wide_deep"}],
        dataset_summary="600 rows x 23 cols",
        checkpoint="architecture",
        business_context="Robust generalization and explainability",
        reviewer_clarification="Compare with other architectures",
        task_type="multiclass_classification",
        model_name="lstm",
    )

    console.print(f"\n[bold]Querying ArchitectureReviewAgent with '{selected_model}'...[/bold]")
    ex1 = ask_agent("ArchitectureReviewAgent", q1, ctx1, session, llm=llm, llm_connected=True)

    ans1 = ex1.answer.strip()
    response_id1 = getattr(llm, "last_response_id", "")
    latency1 = getattr(llm, "last_latency_seconds", 0.0)
    in_tokens1 = getattr(llm, "last_input_tokens", 0)
    out_tokens1 = getattr(llm, "last_output_tokens", 0)

    console.print(f"  [cyan]Answer:[/cyan]\n{ans1}\n")
    console.print("  [cyan]Telemetry:[/cyan]")
    console.print(f"    Response ID : {response_id1}")
    console.print(f"    Latency     : {latency1:.4f}s")
    console.print(f"    Tokens      : {in_tokens1} (in) / {out_tokens1} (out)")

    # Assertions
    if not ans1 or ans1 == "Deterministic answer fallback":
        console.print("[red]Error: ArchitectureReviewAgent answer is empty or fallback.[/red]")
        raise typer.Exit(code=1)
    if not response_id1:
        console.print("[red]Error: Response ID is empty.[/red]")
        raise typer.Exit(code=1)
    if latency1 <= 0:
        console.print("[red]Error: Measured latency is not positive.[/red]")
        raise typer.Exit(code=1)
    if in_tokens1 <= 0 or out_tokens1 <= 0:
        console.print("[red]Error: Token counts are zero.[/red]")
        raise typer.Exit(code=1)

    # 4. Query FeatureEngineeringAgent
    q2 = (
        "Why is median imputation preferable to KNN or MICE when two columns "
        "have approximately 4.3% missingness? State assumptions and trade-offs."
    )
    ctx2 = AgentContext(
        agent="FeatureEngineeringAgent",
        recommendation="median imputation",
        reason="Low missingness fraction.",
        risk_if_ignored="Missingness can cause downstream issues.",
        alternatives=None,
        dataset_summary="600 rows x 23 cols",
        checkpoint="fe",
        business_context="Imputation selection validation",
        reviewer_clarification="State assumptions and trade-offs",
        task_type="multiclass_classification",
        model_name="lstm",
    )

    console.print(f"\n[bold]Querying FeatureEngineeringAgent with '{selected_model}'...[/bold]")
    ex2 = ask_agent("FeatureEngineeringAgent", q2, ctx2, session, llm=llm, llm_connected=True)

    ans2 = ex2.answer.strip()
    response_id2 = getattr(llm, "last_response_id", "")
    latency2 = getattr(llm, "last_latency_seconds", 0.0)
    in_tokens2 = getattr(llm, "last_input_tokens", 0)
    out_tokens2 = getattr(llm, "last_output_tokens", 0)

    console.print(f"  [cyan]Answer:[/cyan]\n{ans2}\n")
    console.print("  [cyan]Telemetry:[/cyan]")
    console.print(f"    Response ID : {response_id2}")
    console.print(f"    Latency     : {latency2:.4f}s")
    console.print(f"    Tokens      : {in_tokens2} (in) / {out_tokens2} (out)")

    # Assertions
    if not ans2 or ans2 == "Deterministic answer fallback":
        console.print("[red]Error: FeatureEngineeringAgent answer is empty or fallback.[/red]")
        raise typer.Exit(code=1)
    if not response_id2:
        console.print("[red]Error: Response ID is empty.[/red]")
        raise typer.Exit(code=1)
    if latency2 <= 0:
        console.print("[red]Error: Measured latency is not positive.[/red]")
        raise typer.Exit(code=1)
    if in_tokens2 <= 0 or out_tokens2 <= 0:
        console.print("[red]Error: Token counts are zero.[/red]")
        raise typer.Exit(code=1)

    console.print(
        f"\n[bold green]RELEASE GATE VERIFICATION PASSED for "
        f"{provider.upper()} ({selected_model})[/bold green]"
    )


if __name__ == "__main__":
    app()
