"""Evaluation harness: immutable run store, A1-A16 runners, dev sweep, and report aggregator."""

from eval.harness.report import (
    RunSummary,
    aggregate_runs,
    discover_run_dirs,
    load_run_summary,
    render_csv,
    render_markdown_table,
)
from eval.harness.run_store import (
    RunContext,
    RunExistsError,
    RunStore,
    compute_config_hash,
    get_git_sha,
    make_run_id,
)
from eval.harness.runners import (
    BudgetExceededError,
    EvalConfig,
    RunResult,
    load_eval_config,
    run_ablation,
)
from eval.harness.sweep import (
    SweepEntry,
    SweepResult,
    TestSplitForbiddenError,
    run_parameter_sweep,
)

__all__ = [
    "BudgetExceededError",
    "EvalConfig",
    "RunContext",
    "RunExistsError",
    "RunResult",
    "RunStore",
    "RunSummary",
    "SweepEntry",
    "SweepResult",
    "TestSplitForbiddenError",
    "aggregate_runs",
    "compute_config_hash",
    "discover_run_dirs",
    "get_git_sha",
    "load_eval_config",
    "load_run_summary",
    "make_run_id",
    "render_csv",
    "render_markdown_table",
    "run_ablation",
    "run_parameter_sweep",
]
