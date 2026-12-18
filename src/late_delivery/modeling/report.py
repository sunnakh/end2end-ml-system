"""Write an M3 run's report: report.md for people, metrics.json and run.json for machines,
and calibration / precision-recall plots."""

from __future__ import annotations

import json
import math
from dataclasses import asdict
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt  # noqa: E402
import polars as pl  # noqa: E402

from late_delivery.config import TrainingConfig  # noqa: E402
from late_delivery.modeling.experiment import ExperimentResult  # noqa: E402
from late_delivery.modeling.gate import GateResult  # noqa: E402

_STATUS = {True: "pass", False: "**FAIL**", None: "skip"}


def _clean(value: Any) -> Any:
    """JSON-safe: NaN/inf become null, dates become ISO strings."""
    if isinstance(value, float):
        return None if math.isnan(value) or math.isinf(value) else value
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_clean(v) for v in value]
    return value


def _rows(df: pl.DataFrame) -> list[dict[str, Any]]:
    return [_clean(r) for r in df.to_dicts()]


def _gate_json(g: GateResult) -> dict[str, Any]:
    out: dict[str, Any] = _clean({"passed": g.passed, "checks": [vars(c) for c in g.checks]})
    return out


def _fmt(v: Any, digits: int = 3) -> str:
    if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
        return "–"
    if isinstance(v, float):
        return f"{v:.{digits}f}"
    return str(v)


def _table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + " --- |" * len(headers)]
    lines += ["| " + " | ".join(_fmt(v) for v in row) + " |" for row in rows]
    return "\n".join(lines)


def _monthly_table(monthly: pl.DataFrame, split: str) -> str:
    part = monthly.filter(pl.col("split") == split).sort(["month", "model"])
    rule_savings = dict(
        part.filter(pl.col("model") == "rule").select("month", "net_savings").iter_rows()
    )
    rows = []
    for r in part.iter_rows(named=True):
        vs_rule = r["net_savings"] - rule_savings[r["month"]] if r["model"] != "rule" else None
        rows.append([
            r["month"], r["model"], f"{r['late_rate']:.1%}",
            f"{_fmt(r['recall_at_k'])} [{_fmt(r['recall_lo'])}–{_fmt(r['recall_hi'])}]",
            r["precision_at_k"], r["lift_at_k"], r["pr_auc"], r["roc_auc"], r["brier"],
            f"{int(r['contacts'])}/{int(r['budget'])}", f"{r['net_savings']:,.0f}",
            "–" if vs_rule is None else f"{vs_rule:+,.0f}",
        ])  # fmt: skip
    headers = ["Month", "Model", "Late rate", "Recall@K [95% CI]", "Precision@K", "Lift",
               "PR-AUC", "ROC-AUC", "Brier", "Contacts / budget", "Net R$",
               "vs rule R$"]  # fmt: skip
    return _table(headers, rows)


def _gate_section(g: GateResult, tolerance: float) -> str:
    rows = [[_STATUS[c.passed], c.name, c.detail] for c in g.checks]
    out = [_table(["Result", "Check", "Detail"], rows)]
    borderline = [
        c.name for c in g.checks
        if c.name.startswith("slice") and c.passed and c.diff is not None and c.diff < -tolerance
    ]  # fmt: skip
    if borderline:
        out.append(
            "\n**Borderline:** " + ", ".join(borderline) + " dropped by more than the tolerance "
            "but passed because the drop is not clearly real (its interval reaches 0). "
            "Watch these slices in the next run."
        )
    return "\n".join(out)


def _span(start: date, end: date) -> str:
    return f"{start:%Y-%m} to {end:%Y-%m}"


def _coverage_lines(monthly: pl.DataFrame, cfg: TrainingConfig) -> list[str]:
    """Validation months the decision snapshot holds only partly (orders still in transit
    at its cut-off have no outcome yet), found from the numbers, not from a fixed month."""
    rows = monthly.filter(
        (pl.col("split") == "validation") & (pl.col("model") == "chosen")
        & (pl.col("orders") < pl.col("orders_in_eval_snapshot"))
    ).sort("month")  # fmt: skip
    return [
        f"- {r['month']} is partial in the decision snapshot: {int(r['orders']):,} of "
        f"{r['orders_in_eval_snapshot']:,} orders (mean promise {r['mean_promised_days']:.1f} "
        f"days), because orders still in transit on {cfg.test_start} have no outcome yet."
        for r in rows.iter_rows(named=True)
    ]


def _excluded_line(meta: dict[str, dict[str, Any]]) -> str:
    parts = []
    for name in ("decision", "evaluation"):
        m = meta.get(name) or {}
        if "excluded_not_yet_due" in m:
            parts.append(
                f"{name} snapshot left out {m['excluded_not_yet_due']:,} orders not yet due "
                f"and labels {m.get('late_without_delivery', 0):,} late without a delivery"
            )
    return f"- Label maturity: {'; '.join(parts)}." if parts else ""


def _budget_note(monthly: pl.DataFrame, cfg: TrainingConfig) -> str:
    """Where a month's late rate is below the budget share, part of the budget must go to
    on-time orders; say how the 0.10 minimum score dealt with that, from the numbers."""
    rows = monthly.filter(
        (pl.col("split") == "test") & (pl.col("model") == "chosen")
        & (pl.col("late_rate") < cfg.budget_share)
    ).sort("month")  # fmt: skip
    if rows.height == 0:
        return "- Every test month's late rate is at or above the budget share."
    parts = [
        f"{r['month']} ({r['late_rate']:.1%} late: {int(r['contacts'])} contacts of "
        f"{int(r['budget'])} allowed)"
        for r in rows.iter_rows(named=True)
    ]
    return (
        f"- Late rate below the {cfg.budget_share:.0%} budget in " + "; ".join(parts) + ". "
        "Even a perfect ranking must spend part of such a budget on on-time orders; the "
        f"{cfg.min_score:.2f} minimum score only holds contacts back when predicted risk "
        "is low."
    )


def _plots(result: ExperimentResult, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 0.6], [0, 0.6], ls="--", c="grey", lw=1, label="perfect")
    for split in ("validation", "test"):
        rel = result.curves[f"reliability_{split}"]
        ax.plot(rel["mean_pred"], rel["frac_late"], marker="o", label=split)
    ax.set(xlabel="mean predicted P(late)", ylabel="observed late share",
           title="Calibration (10 equal-count bins)")  # fmt: skip
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "reliability.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 5))
    for split in ("validation", "test"):
        pr = result.curves[f"pr_{split}"]
        ax.plot(pr["recall"], pr["precision"], label=split)
    ax.set(xlabel="recall", ylabel="precision", title="Precision-recall, chosen model")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "pr_curve.png", dpi=120)
    plt.close(fig)


def write_report(result: ExperimentResult, cfg: TrainingConfig, out_dir: Path) -> None:
    """report.md holds the decision and the month-by-month results; every other table
    (all candidates, slices, never-delivered orders) is in metrics.json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    r, m, lk = result, result.monthly, result.leakage
    metrics = {
        "chosen": r.chosen, "counts": r.counts, "gate": _gate_json(r.gate),
        "calendar_gate": _gate_json(r.calendar_gate), "candidates": _rows(r.candidates),
        "monthly": _rows(m), "slices": _rows(r.slices),
        "undelivered": _rows(r.undelivered), "leakage": lk,
    }  # fmt: skip
    (out_dir / "metrics.json").write_text(json.dumps(_clean(metrics), indent=2, sort_keys=True))
    run = {
        "run_id": r.run_id, "git_commit": r.git_commit, "snapshot_hashes": r.snapshot_hashes,
        "config": cfg.model_dump(mode="json"), "fits": _rows(r.fits),
        "gate_passed": r.gate.passed, "expected_champion_revision": r.expected_champion_revision,
        "timings": r.timings,
        "snapshot_meta": r.snapshot_meta, "candidate": asdict(r.candidate),
    }  # fmt: skip
    _plots(r, out_dir)

    status = "PASSED" if r.gate.passed else "BLOCKED"
    calendar = "BLOCKED" if not r.calendar_gate.passed else "PASSED (the gate is broken)"
    run_lines = "\n".join(
        line for line in [
            f"- Code commit `{r.git_commit}`; snapshots: decision "
            f"`{r.snapshot_hashes['decision'][:12]}` (cut {cfg.test_start}), evaluation "
            f"`{r.snapshot_hashes['evaluation'][:12]}` (cut {cfg.evaluation_cutoff})",
            f"- Rows: train {r.counts['train']:,} · validation {r.counts['validation']:,} · "
            f"refit {r.counts['refit']:,} · test {r.counts['test']:,}",
            _excluded_line(r.snapshot_meta), *_coverage_lines(m, cfg),
        ] if line
    )  # fmt: skip
    md = f"""# Training run {r.run_id}

## Run

{run_lines}

## Decision

**{r.chosen["model"]}** won with a {r.chosen["window_months"]}-month window.
{r.candidates["eligible"].sum()} of {r.candidates.height} candidates qualified with finite
ranking metrics and validation Brier no worse than their own training-rate baseline.
Validation recall@K determined the ranking, with PR-AUC breaking ties.
Promotion gate result — **{status}**.
Validation numbers are slightly optimistic (the same months picked the model); the
test months were never used for any choice.

{_gate_section(r.gate, cfg.gate.slice_tolerance)}

Calendar-only model (must be blocked): **{calendar}**.

## Month by month

`chosen` is refit on train + validation; `walk_forward` is retrained before each test
month (diagnostic only).

**Test ({_span(cfg.test_start, cfg.test_end)}, the real performance)**

{_monthly_table(m, "test")}

**Validation ({_span(cfg.valid_start, cfg.test_start - timedelta(days=1))}, used for the choice)**

{_monthly_table(m, "validation")}

![calibration](reliability.png) ![precision-recall](pr_curve.png)

## Leakage check

Random 80/20 split of the same rows vs the time split. PR-AUC rises with the late rate,
so compare it divided by the late rate: random {_fmt(lk["random_pr_auc_lift"], 2)}
({lk["random_late_rate"]:.1%} late) vs time {_fmt(lk["time_pr_auc_lift"], 2)}
({lk["time_late_rate"]:.1%} late).

## Notes

{_budget_note(m, cfg)}
- Costs (R$2 per contact, R$20 per missed late order) are simulated assumptions.
- All candidates, slices and never-delivered results: `metrics.json`.
"""
    (out_dir / "report.md").write_text(md)
    run_tmp = out_dir / "run.json.tmp"
    run_tmp.write_text(json.dumps(_clean(run), indent=2, sort_keys=True))
    run_tmp.replace(out_dir / "run.json")
