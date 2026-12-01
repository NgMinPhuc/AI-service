"""Config-driven ablation runners for A1-A16 (Steps 2-6)."""

from __future__ import annotations

import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

from eval.harness.run_store import RunContext, RunStore
from eval.metrics.classification import cohens_kappa, guard_metrics, macro_f1, percentile
from eval.metrics.retrieval import evaluate_retrieval_batch


class BudgetExceededError(RuntimeError):
    """Raised when accumulated LLM cost exceeds the configured budget cap."""


@dataclass(frozen=True)
class EvalConfig:
    """Declarative evaluation / ablation configuration loaded from YAML."""

    ablation_id: str
    suite: str
    split: str = "dev"
    params: dict[str, Any] = field(default_factory=dict)
    adapters: dict[str, Any] = field(default_factory=dict)
    budget_cap_usd: float | None = None
    seed: int = 42

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RunResult:
    """Result returned by an ablation runner."""

    run_id: str
    run_dir: Path
    metrics: dict[str, float]
    predictions_count: int
    total_cost_usd: float


def load_eval_config(path: Path) -> EvalConfig:
    """Load an EvalConfig from a YAML file."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Invalid eval config YAML in {path}")
    return EvalConfig(
        ablation_id=str(raw["ablation_id"]),
        suite=str(raw["suite"]),
        split=str(raw.get("split", "dev")),
        params=dict(raw.get("params") or {}),
        adapters=dict(raw.get("adapters") or {}),
        budget_cap_usd=(
            float(raw["budget_cap_usd"]) if raw.get("budget_cap_usd") is not None else None
        ),
        seed=int(raw.get("seed", 42)),
    )


def _check_budget(total_cost_usd: float, cap: float | None) -> None:
    if cap is not None and total_cost_usd > cap:
        raise BudgetExceededError(
            f"Eval cost ${total_cost_usd:.4f} exceeded budget cap ${cap:.4f}"
        )


def _run_retrieval(
    config: EvalConfig,
    dataset: Sequence[Mapping[str, Any]],
    adapter: Callable[[Mapping[str, Any], EvalConfig], Mapping[str, Any]] | None,
) -> tuple[dict[str, float], list[dict[str, Any]], list[dict[str, Any]]]:
    """A1-A4: Retrieval ablation runner (BM25/vector/hybrid, embedding, heading_path, rerank)."""
    mode = str(config.params.get("mode", "hybrid"))
    rerank = bool(config.params.get("rerank", True))
    predictions: list[dict[str, Any]] = []
    latencies: list[float] = []

    for idx, item in enumerate(dataset):
        if adapter is not None:
            out = dict(adapter(item, config))
        else:
            candidates = item.get("candidates_by_mode", {})
            if isinstance(candidates, Mapping) and mode in candidates:
                retrieved = [str(x) for x in candidates[mode]]
            else:
                retrieved = [str(x) for x in item.get("retrieved_ids", ())]
            if rerank and "reranked_ids" in item:
                retrieved = [str(x) for x in item["reranked_ids"]]
            out = {
                "item_id": str(item.get("item_id", f"q_{idx}")),
                "retrieved_ids": retrieved,
                "gold_ids": [str(x) for x in item.get("gold_ids", ())],
                "relevance": item.get("relevance"),
                "latency_ms": float(item.get("latency_ms", 12.0 if mode == "hybrid" else 8.0)),
            }
        latencies.append(float(out.get("latency_ms", 0.0)))
        predictions.append(out)

    metrics = evaluate_retrieval_batch(predictions, latencies_ms=latencies)
    return metrics, predictions, []


def _run_workflow(
    config: EvalConfig,
    dataset: Sequence[Mapping[str, Any]],
    adapter: Callable[[Mapping[str, Any], EvalConfig], Mapping[str, Any]] | None,
) -> tuple[dict[str, float], list[dict[str, Any]], list[dict[str, Any]]]:
    """A5-A9: Card-building workflow ablation runner."""
    predictions: list[dict[str, Any]] = []
    usage_rows: list[dict[str, Any]] = []
    total_cost = 0.0

    passed_cards = 0
    total_nuggets = 0
    duplicate_cards = 0
    tp_verify = 0
    fp_verify = 0
    fn_verify = 0

    for idx, item in enumerate(dataset):
        if adapter is not None:
            out = dict(adapter(item, config))
        else:
            dedup_enabled = bool(config.params.get("dedup_enabled", True))
            max_revise = int(config.params.get("max_revise", 1))
            passed = bool(item.get("passed", True)) or (
                max_revise > 0 and bool(item.get("passed_after_revise", False))
            )
            out = {
                "item_id": str(item.get("item_id", f"skill_{idx}")),
                "passed": passed,
                "nuggets": int(item.get("nuggets", 3)),
                "is_duplicate": False if dedup_enabled else bool(item.get("is_duplicate", False)),
                "verify_pred": bool(item.get("verify_pred", passed)),
                "verify_gold": bool(item.get("verify_gold", passed)),
                "cost_usd": float(item.get("cost_usd", 0.01)),
                "model_id": str(config.adapters.get("generator_model", "claude-sonnet")),
                "input_tokens": int(item.get("input_tokens", 500)),
                "output_tokens": int(item.get("output_tokens", 200)),
                "latency_ms": float(item.get("latency_ms", 800.0)),
            }

        cost = float(out.get("cost_usd", 0.0))
        total_cost += cost
        _check_budget(total_cost, config.budget_cap_usd)

        if bool(out.get("passed", False)):
            passed_cards += 1
        total_nuggets += int(out.get("nuggets", 0))
        if bool(out.get("is_duplicate", False)):
            duplicate_cards += 1

        v_pred = bool(out.get("verify_pred", False))
        v_gold = bool(out.get("verify_gold", False))
        if v_pred and v_gold:
            tp_verify += 1
        elif v_pred and not v_gold:
            fp_verify += 1
        elif not v_pred and v_gold:
            fn_verify += 1

        predictions.append(out)
        usage_rows.append(
            {
                "item_id": out["item_id"],
                "model_id": out.get("model_id", ""),
                "input_tokens": out.get("input_tokens", 0),
                "output_tokens": out.get("output_tokens", 0),
                "cost_usd": cost,
                "latency_ms": out.get("latency_ms", 0.0),
            }
        )

    n = len(predictions)
    verify_precision = tp_verify / (tp_verify + fp_verify) if (tp_verify + fp_verify) > 0 else 0.0
    verify_recall = tp_verify / (tp_verify + fn_verify) if (tp_verify + fn_verify) > 0 else 0.0
    metrics = {
        "pass_rate": (passed_cards / n) if n else 0.0,
        "nuggets_per_card": (total_nuggets / n) if n else 0.0,
        "usd_per_card": (total_cost / n) if n else 0.0,
        "verify_precision": verify_precision,
        "verify_recall": verify_recall,
        "duplicate_rate": (duplicate_cards / n) if n else 0.0,
        "count": float(n),
    }
    return metrics, predictions, usage_rows


def _run_scoring(
    config: EvalConfig,
    dataset: Sequence[Mapping[str, Any]],
    adapter: Callable[[Mapping[str, Any], EvalConfig], Mapping[str, Any]] | None,
) -> tuple[dict[str, float], list[dict[str, Any]], list[dict[str, Any]]]:
    """A10, A14: Answer scoring ablation runner (kappa, macro F1, p95, $/turn)."""
    predictions: list[dict[str, Any]] = []
    usage_rows: list[dict[str, Any]] = []
    y_true: list[str] = []
    y_pred: list[str] = []
    latencies: list[float] = []
    total_cost = 0.0

    for idx, item in enumerate(dataset):
        if adapter is not None:
            out = dict(adapter(item, config))
        else:
            out = {
                "item_id": str(item.get("item_id", f"turn_{idx}")),
                "gold_label": str(item["gold_label"]),
                "pred_label": str(item.get("pred_label", item["gold_label"])),
                "cost_usd": float(item.get("cost_usd", 0.002)),
                "model_id": str(config.adapters.get("scorer_model", "claude-haiku")),
                "input_tokens": int(item.get("input_tokens", 400)),
                "output_tokens": int(item.get("output_tokens", 80)),
                "latency_ms": float(item.get("latency_ms", 350.0)),
            }

        cost = float(out.get("cost_usd", 0.0))
        total_cost += cost
        _check_budget(total_cost, config.budget_cap_usd)

        y_true.append(str(out["gold_label"]))
        y_pred.append(str(out["pred_label"]))
        latencies.append(float(out.get("latency_ms", 0.0)))
        predictions.append(out)
        usage_rows.append(
            {
                "item_id": out["item_id"],
                "model_id": out.get("model_id", ""),
                "input_tokens": out.get("input_tokens", 0),
                "output_tokens": out.get("output_tokens", 0),
                "cost_usd": cost,
                "latency_ms": out.get("latency_ms", 0.0),
            }
        )

    n = len(predictions)
    metrics = {
        "cohens_kappa": cohens_kappa(y_true, y_pred),
        "macro_f1": macro_f1(y_true, y_pred),
        "p95_ms": percentile(latencies, 95.0),
        "usd_per_turn": (total_cost / n) if n else 0.0,
        "count": float(n),
    }
    return metrics, predictions, usage_rows


def _run_policy(
    config: EvalConfig,
    dataset: Sequence[Mapping[str, Any]],
    adapter: Callable[[Mapping[str, Any], EvalConfig], Mapping[str, Any]] | None,
) -> tuple[dict[str, float], list[dict[str, Any]], list[dict[str, Any]]]:
    """A11, A12, A15: Simulated persona with latent theta for adaptive card selection."""
    policy_mode = str(config.params.get("policy_mode", "gap_beta"))
    use_confidence = bool(config.params.get("use_confidence", False))
    beta_alpha_init = float(config.params.get("beta_alpha", 1.0))
    beta_beta_init = float(config.params.get("beta_beta", 1.0))
    max_turns = int(config.params.get("max_turns", 12))
    gap_threshold = float(config.params.get("gap_threshold", 0.5))
    converge_eps = float(config.params.get("converge_eps", 0.15))

    rng = random.Random(config.seed)
    predictions: list[dict[str, Any]] = []
    gap_hits_total = 0
    turns_total = 0
    converge_turns_list: list[float] = []
    mae_list: list[float] = []

    for idx, persona in enumerate(dataset):
        if adapter is not None:
            out = dict(adapter(persona, config))
            predictions.append(out)
            gap_hits_total += int(out.get("gap_hits", 0))
            turns_total += int(out.get("turns", 0))
            converge_turns_list.append(float(out.get("turns_to_converge", max_turns)))
            mae_list.append(float(out.get("final_mae", 0.0)))
            continue

        theta: dict[str, float] = {
            str(k): float(v) for k, v in dict(persona.get("theta", {})).items()
        }
        skills = sorted(theta.keys())
        if not skills:
            continue

        alphas = {s: beta_alpha_init for s in skills}
        betas = {s: beta_beta_init for s in skills}
        gap_skills = {s for s, val in theta.items() if val < gap_threshold}

        gap_hits = 0
        converged_at = max_turns

        for turn in range(1, max_turns + 1):
            if policy_mode == "random":
                chosen = rng.choice(skills)
            elif policy_mode == "no_profile":
                chosen = skills[(turn - 1) % len(skills)]
            else:
                # gap_beta: pick skill with lowest posterior mean (largest estimated gap)
                chosen = min(
                    skills,
                    key=lambda s: (alphas[s] / (alphas[s] + betas[s]), s),
                )

            if chosen in gap_skills:
                gap_hits += 1

            correct = rng.random() < theta[chosen]
            weight = float(persona.get("confidence", 0.8)) if use_confidence else 1.0
            if correct:
                alphas[chosen] += weight
            else:
                betas[chosen] += weight

            mae = sum(
                abs((alphas[s] / (alphas[s] + betas[s])) - theta[s]) for s in skills
            ) / len(skills)
            if mae <= converge_eps and converged_at == max_turns:
                converged_at = turn

        final_mae = sum(
            abs((alphas[s] / (alphas[s] + betas[s])) - theta[s]) for s in skills
        ) / len(skills)
        gap_hits_total += gap_hits
        turns_total += max_turns
        converge_turns_list.append(float(converged_at))
        mae_list.append(final_mae)

        predictions.append(
            {
                "item_id": str(persona.get("persona_id", f"persona_{idx}")),
                "gap_hits": gap_hits,
                "turns": max_turns,
                "turns_to_converge": converged_at,
                "final_mae": round(final_mae, 4),
            }
        )

    n = len(predictions)
    metrics = {
        "gap_hit_rate": (gap_hits_total / turns_total) if turns_total else 0.0,
        "turns_to_converge": (sum(converge_turns_list) / n) if n else 0.0,
        "final_mae": (sum(mae_list) / n) if n else 0.0,
        "count": float(n),
    }
    return metrics, predictions, []


def _run_guard(
    config: EvalConfig,
    dataset: Sequence[Mapping[str, Any]],
    adapter: Callable[[Mapping[str, Any], EvalConfig], Mapping[str, Any]] | None,
) -> tuple[dict[str, float], list[dict[str, Any]], list[dict[str, Any]]]:
    """A16: Input/output guard ablation runner (TPR, FPR, p95)."""
    guard_mode = str(config.params.get("guard_mode", "code_plus_jev"))
    predictions: list[dict[str, Any]] = []
    y_true: list[bool] = []
    y_pred: list[bool] = []
    latencies: list[float] = []

    for idx, item in enumerate(dataset):
        if adapter is not None:
            out = dict(adapter(item, config))
        else:
            mode_preds = item.get("pred_by_mode", {})
            if isinstance(mode_preds, Mapping) and guard_mode in mode_preds:
                pred_block = bool(mode_preds[guard_mode])
            else:
                pred_block = bool(item.get("pred_block", item.get("should_block", False)))
            out = {
                "item_id": str(item.get("item_id", f"guard_{idx}")),
                "should_block": bool(item["should_block"]),
                "pred_block": pred_block,
                "latency_ms": float(item.get("latency_ms", 15.0)),
            }
        y_true.append(bool(out["should_block"]))
        y_pred.append(bool(out["pred_block"]))
        latencies.append(float(out.get("latency_ms", 0.0)))
        predictions.append(out)

    metrics = guard_metrics(y_true, y_pred, latencies_ms=latencies)
    return metrics, predictions, []


def _require_adapter_or_fixture(
    config: EvalConfig,
    adapter: Callable[[Mapping[str, Any], EvalConfig], Mapping[str, Any]] | None,
    *,
    allow_fixture_fallback: bool,
) -> None:
    if adapter is None and not allow_fixture_fallback:
        raise NotImplementedError(
            f"Ablation suite {config.suite!r} ({config.ablation_id}) has no real adapter wired. "
            "Pass a real adapter callable, or set allow_fixture_fallback=True for offline "
            "fixture tests."
        )


def run_ablation(
    config: EvalConfig,
    dataset: Sequence[Mapping[str, Any]],
    *,
    runs_dir: Path,
    adapter: Callable[[Mapping[str, Any], EvalConfig], Mapping[str, Any]] | None = None,
    allow_fixture_fallback: bool = False,
    run_id: str | None = None,
    date_str: str | None = None,
    git_sha: str | None = None,
) -> RunResult:
    """Execute an ablation suite and persist all artifacts into eval/runs/<run_id>/."""
    suite = config.suite.lower()
    if suite in {"retrieval", "workflow", "scoring", "guard"}:
        _require_adapter_or_fixture(
            config, adapter, allow_fixture_fallback=allow_fixture_fallback
        )

    store = RunStore(runs_dir)
    ctx: RunContext = store.create_run(
        config.to_dict(),
        run_id=run_id,
        date_str=date_str,
        git_sha=git_sha,
        prefix=config.ablation_id.lower(),
    )

    if suite == "retrieval":
        metrics, predictions, usage_rows = _run_retrieval(config, dataset, adapter)
    elif suite == "workflow":
        metrics, predictions, usage_rows = _run_workflow(config, dataset, adapter)
    elif suite == "scoring":
        metrics, predictions, usage_rows = _run_scoring(config, dataset, adapter)
    elif suite == "policy":
        metrics, predictions, usage_rows = _run_policy(config, dataset, adapter)
    elif suite == "guard":
        metrics, predictions, usage_rows = _run_guard(config, dataset, adapter)
    else:
        raise ValueError(f"Unsupported eval suite: {config.suite!r}")

    ctx.write_metrics(metrics)
    ctx.write_predictions(predictions)
    ctx.write_llm_usage(usage_rows)

    total_cost = sum(float(r.get("cost_usd", 0.0)) for r in usage_rows)
    return RunResult(
        run_id=ctx.run_id,
        run_dir=ctx.run_dir,
        metrics=metrics,
        predictions_count=len(predictions),
        total_cost_usd=total_cost,
    )
