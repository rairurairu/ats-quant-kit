"""Command-line entry point for ATS Quant Kit (zero-credential laptop quantitative gatekeeper)."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any

from . import (
    __version__,
    adapters,
    core,
    data_loader,
    experiment_ledger,
    factor_factory,
    independent_check,
    quant_toolkit,
    quant_validation,
)


def _write_json(path: str | Path, payload: dict[str, Any]) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def _extract_primary_variant(report: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    variants = report.get("variants") or {}
    if not variants:
        raise ValueError("quant_experiment returned no variants")
    vname = next(iter(variants))
    return vname, variants[vname]


def _evaluate_and_record(
    panel: dict[str, Any],
    *,
    factor_name: str,
    factor_expression: str,
    hypothesis: str,
    holding_sessions: int,
    rebalance_every: int,
    exposure_mode: str,
    turnover_buffer: float,
    ledger_dir: Path,
    strategy_family: str,
    fee_bps: float = 10.0,
    slippage_bps: float = 5.0,
    train_sessions: int = 80,
    test_sessions: int = 25,
    verify_causality: bool = True,
) -> dict[str, Any]:
    bench = panel["benchmark"]
    n_assets = len(panel["symbols"]) - 1
    top_k = max(1, min(4, n_assets // 2 or 1))
    causal_factor_ok = bool(factor_factory.verify_causal_invariance(factor_expression, panel, benchmark=bench))
    spec = {
        "benchmark": bench,
        "factor_expressions": {factor_name: factor_expression},
        "features": [factor_name],
        "model": "rank_composite",
        "allocator": "equal_weight",
        "exposure_mode": exposure_mode,
        "holding_sessions": holding_sessions,
        "rebalance_every": rebalance_every,
        "top_k": top_k,
        "fee_bps": fee_bps,
        "slippage_bps": slippage_bps,
        "stress_multiplier": 2.0,
        "turnover_buffer": turnover_buffer,
        "train_sessions": train_sessions,
        "test_sessions": test_sessions,
    }
    report = quant_toolkit.quant_experiment(panel, spec)
    prefix_causality = (
        quant_toolkit.verify_experiment_causality(panel, spec, report=report, cutoffs=2)
        if verify_causality
        else {"passed": None, "status": "skipped"}
    )
    vname, vinfo = _extract_primary_variant(report)
    aligned = report.get("aligned_returns") or {}
    aligned_stress = report.get("aligned_stress_returns") or {}
    summaries = report.get("summaries") or {}
    strat_sum = summaries.get(vname) or {}
    ew_sum = summaries.get("equal_weight") or {}
    mkt_sum = summaries.get("market") or {}
    panel_id = panel.get("input_sha256") or report.get("panel_digest") or "panel"
    ledger_dir.mkdir(parents=True, exist_ok=True)
    trials = experiment_ledger.record_quant_experiment(
        ledger_dir, report, panel_id=str(panel_id)[:16],
        hypothesis=hypothesis, strategy_family=strategy_family,
    )
    k_eff_info = experiment_ledger.cumulative_effective_trials(
        ledger_dir, strategy_family=strategy_family, panel_id=str(panel_id)[:16],
    )
    k_eff = max(1.0, float(k_eff_info.get("effective_trials") or 1.0))
    turnover_val = float(
        (vinfo.get("turnover_sum") if isinstance(vinfo, dict) else None)
        or strat_sum.get("turnover_sum")
        or strat_sum.get("average_turnover")
        or 0.0
    )
    gate = quant_validation.evaluate_promotion_gates(
        spec,
        strategy_returns=aligned.get(vname) or [],
        strategy_stress_returns=aligned_stress.get(vname) or [],
        equal_weight_returns=aligned.get("equal_weight") or [],
        cash_returns=aligned.get("cash") or [],
        drawdown=float(strat_sum.get("drawdown") or 0.0),
        turnover=turnover_val,
        periods_per_year=float(report.get("periods_per_year") or 252.0),
        market_returns=aligned.get("market"),
        cumulative_k_eff=k_eff,
        candidate_name=factor_name,
    )
    return {
        "engine": report.get("engine"),
        "panel_digest": report.get("panel_digest"),
        "source": panel.get("source"),
        "window": {"first_decision": report.get("first_decision"), "last_exit": report.get("last_exit")},
        "factor_name": factor_name,
        "factor_expression": factor_expression,
        "causal_invariance_passed": causal_factor_ok,
        "prefix_causality": {
            "passed": prefix_causality.get("passed"),
            "max_return_diff": prefix_causality.get("max_return_diff"),
            "max_weight_diff": prefix_causality.get("max_weight_diff"),
        },
        "metrics": {
            "strategy": strat_sum,
            "equal_weight": ew_sum,
            "market": mkt_sum,
            "family_spa": report.get("family"),
        },
        "ledger": {"recorded_trials": len(trials), "cumulative_k_eff": k_eff, "ledger_dir": str(ledger_dir)},
        "promotion_gate": gate,
        "limitations": report.get("limitations"),
    }


def _cmd_prepare_data(args: argparse.Namespace) -> int:
    if args.synthetic:
        panel = data_loader.write_synthetic_panel_csv(
            args.output, benchmark=args.benchmark, n_sessions=args.sessions, seed=args.seed,
        )
    elif args.yfinance:
        syms = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
        panel = data_loader.download_yfinance_panel(
            syms, benchmark=args.benchmark, start=args.start, end=args.end, out_csv=args.output,
        )
    else:
        panel = data_loader.load_panel_csv(args.csv, benchmark=args.benchmark)
    meta = {k: v for k, v in panel.items() if k not in ("series", "dates")}
    meta["n_sessions"] = len(panel["dates"])
    meta["date_range"] = [panel["dates"][0], panel["dates"][-1]]
    if args.meta_output:
        _write_json(args.meta_output, meta)
    print(json.dumps(meta, indent=2))
    return 0


def _cmd_eval_factor(args: argparse.Namespace) -> int:
    panel = data_loader.load_panel_csv(args.data, benchmark=args.benchmark)
    factor_factory.validate_expression(args.expression)
    causal_ok = bool(factor_factory.verify_causal_invariance(args.expression, panel, benchmark=panel["benchmark"]))
    scores_mat, meta = factor_factory.evaluate_expression(args.expression, panel, benchmark=panel["benchmark"])
    names = sorted(set(panel["series"]) - {panel["benchmark"]})
    custom_scores = {
        sym: [None if not (v == v) else float(v) for v in scores_mat[:, idx]]
        for idx, sym in enumerate(names)
    }
    diag = quant_toolkit.factor_diagnostics(
        panel, benchmark=panel["benchmark"], custom_scores=custom_scores, horizons=(1, 5, 10),
    )
    out = {
        "expression": args.expression,
        "causal_invariance_passed": causal_ok,
        "expression_meta": meta,
        "diagnostics": diag,
    }
    if args.output:
        _write_json(args.output, out)
    print(json.dumps(out, indent=2, default=str))
    return 0 if causal_ok else 2


def _cmd_run_experiment(args: argparse.Namespace) -> int:
    panel = data_loader.load_panel_csv(args.data, benchmark=args.benchmark)
    result = _evaluate_and_record(
        panel,
        factor_name=args.factor_name,
        factor_expression=args.expression,
        hypothesis=args.hypothesis,
        holding_sessions=args.holding_sessions,
        rebalance_every=args.rebalance_every,
        exposure_mode=args.exposure_mode,
        turnover_buffer=args.turnover_buffer,
        ledger_dir=Path(args.ledger_dir),
        strategy_family=args.family,
        fee_bps=args.fee_bps,
        slippage_bps=args.slippage_bps,
        train_sessions=args.train_sessions,
        test_sessions=args.test_sessions,
        verify_causality=not args.skip_causality,
    )
    if args.output:
        _write_json(args.output, result)
    print(json.dumps(result, indent=2, default=str))
    return 0


def _cmd_propose_and_test(args: argparse.Namespace) -> int:
    panel = data_loader.load_panel_csv(args.data, benchmark=args.benchmark)
    pre_context = {
        "symbols": [s for s in panel["symbols"] if s != panel["benchmark"]],
        "benchmark": panel["benchmark"],
        "n_sessions": len(panel["dates"]),
        "date_range": [panel["dates"][0], panel["dates"][-1]],
        "source": panel["source"],
        "note": "Propose one causal factor hypothesis BEFORE seeing any out-of-sample returns.",
    }
    proposal_res = adapters.invoke_agent(
        args.adapter, "propose_hypothesis", pre_context, timeout=args.timeout, model=args.model,
    )
    record: dict[str, Any] = {
        "kit_version": __version__,
        "run_at_utc": datetime.now(timezone.utc).isoformat(),
        "adapter": args.adapter,
        "input_data": str(args.data),
        "input_sha256": panel.get("input_sha256"),
        "proposal_step": proposal_res.to_dict(),
        "experiment_step": None,
        "review_step": None,
        "status": "proposal_rejected",
    }
    if proposal_res.valid and proposal_res.payload:
        p = proposal_res.payload
        exp = _evaluate_and_record(
            panel,
            factor_name=p["factor_name"],
            factor_expression=p["factor_expression"],
            hypothesis=p["hypothesis"],
            holding_sessions=int(p["holding_sessions"]),
            rebalance_every=int(p["rebalance_every"]),
            exposure_mode=str(p.get("exposure_mode", "long_only")),
            turnover_buffer=float(p.get("turnover_buffer", 0.05)),
            ledger_dir=Path(args.ledger_dir),
            strategy_family=args.family,
            fee_bps=args.fee_bps,
            slippage_bps=args.slippage_bps,
            train_sessions=args.train_sessions,
            test_sessions=args.test_sessions,
        )
        record["experiment_step"] = exp
        record["status"] = "completed"
        if not args.skip_review:
            review_ctx = {
                "hypothesis": p["hypothesis"],
                "factor_name": p["factor_name"],
                "factor_expression": p["factor_expression"],
                "causal_invariance_passed": exp["causal_invariance_passed"],
                "prefix_causality": exp["prefix_causality"],
                "metrics": exp["metrics"],
                "ledger": exp["ledger"],
                "promotion_gate": exp["promotion_gate"],
            }
            review_res = adapters.invoke_agent(
                args.adapter, "review_outcome", review_ctx, timeout=args.timeout, model=args.model,
            )
            record["review_step"] = review_res.to_dict()
    if args.output:
        _write_json(args.output, record)
    print(json.dumps(record, indent=2, default=str))
    return 0 if record["status"] == "completed" else 2


def _cmd_audit_family(args: argparse.Namespace) -> int:
    res = experiment_ledger.analyze_family_trials(
        Path(args.ledger_dir), strategy_family=args.family or None,
    )
    if args.output:
        _write_json(args.output, res)
    print(json.dumps(res, indent=2, default=str))
    return 0


def _cmd_verify_independent(args: argparse.Namespace) -> int:
    if args.data:
        panel = data_loader.load_panel_csv(args.data, benchmark=args.benchmark)
    else:
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            panel = data_loader.write_synthetic_panel_csv(Path(td) / "syn.csv", n_sessions=240)
    res = independent_check.run_all_independent_checks(panel)
    if args.output:
        _write_json(args.output, res)
    print(json.dumps(res, indent=2, default=str))
    return 0 if res["all_passed"] else 1


def _cmd_decimal_sim(args: argparse.Namespace) -> int:
    bars = core.load_bars(args.data)
    cfg = core.load_config(args.config)
    strat = core.simulate(bars, cfg)
    bh_cfg = core.Config(
        initial_cash=cfg.initial_cash, currency=cfg.currency, fee_bps=cfg.fee_bps,
        slippage_bps=cfg.slippage_bps, max_allocation=cfg.max_allocation,
        lot_size=cfg.lot_size, lookback=cfg.lookback, strategy="buy_hold",
    )
    bh = core.simulate(bars, bh_cfg)
    out = {"input_sha256": data_loader.sha256_file(args.data), "strategy": strat, "buy_hold": bh}
    if args.output:
        _write_json(args.output, out)
    print(json.dumps(out, indent=2, default=str))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ats-quant", description="ATS Quant Kit — deterministic quant gatekeeper with swappable AI agent CLI components.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_prep = sub.add_parser("prepare-data", help="Validate a CSV panel, generate a lawful synthetic panel, or download via yfinance")
    p_prep.add_argument("--csv", help="Existing multi-asset OHLCV CSV to validate")
    p_prep.add_argument("--synthetic", action="store_true", help="Generate deterministic synthetic panel")
    p_prep.add_argument("--yfinance", action="store_true", help="Download public Yahoo Finance bars via yfinance")
    p_prep.add_argument("--symbols", default="QQQ,IWM,TLT,GLD,XLF,XLE", help="Comma-separated tickers for --yfinance")
    p_prep.add_argument("--benchmark", default="SPY", help="Benchmark ticker symbol")
    p_prep.add_argument("--start", default="2025-01-01")
    p_prep.add_argument("--end", default="2026-12-01")
    p_prep.add_argument("--sessions", type=int, default=240)
    p_prep.add_argument("--seed", type=int, default=20261206)
    p_prep.add_argument("--output", required=True, help="Output CSV path")
    p_prep.add_argument("--meta-output", help="Optional JSON provenance metadata output path")

    p_fac = sub.add_parser("eval-factor", help="Check causal invariance and cross-sectional IC diagnostics for a factor AST")
    p_fac.add_argument("--data", required=True)
    p_fac.add_argument("--benchmark", required=True)
    p_fac.add_argument("--expression", required=True)
    p_fac.add_argument("--output")

    p_exp = sub.add_parser("run-experiment", help="Run purged/embargoed walk-forward CV, causality check, ledger logging, and statistical gate")
    p_exp.add_argument("--data", required=True)
    p_exp.add_argument("--benchmark", required=True)
    p_exp.add_argument("--factor-name", required=True)
    p_exp.add_argument("--expression", required=True)
    p_exp.add_argument("--hypothesis", default="User-specified causal factor experiment")
    p_exp.add_argument("--holding-sessions", type=int, default=5)
    p_exp.add_argument("--rebalance-every", type=int, default=5)
    p_exp.add_argument("--exposure-mode", choices=["long_only", "long_short"], default="long_only")
    p_exp.add_argument("--turnover-buffer", type=float, default=0.05)
    p_exp.add_argument("--fee-bps", type=float, default=10.0)
    p_exp.add_argument("--slippage-bps", type=float, default=5.0)
    p_exp.add_argument("--train-sessions", type=int, default=80)
    p_exp.add_argument("--test-sessions", type=int, default=25)
    p_exp.add_argument("--ledger-dir", default="outputs/ledger")
    p_exp.add_argument("--family", default="default_family")
    p_exp.add_argument("--skip-causality", action="store_true")
    p_exp.add_argument("--output")

    p_pt = sub.add_parser("propose-and-test", help="Run the full deterministic loop with a swappable agent CLI component")
    p_pt.add_argument("--adapter", choices=list(adapters.ALLOWED_ADAPTERS), required=True)
    p_pt.add_argument("--data", required=True)
    p_pt.add_argument("--benchmark", required=True)
    p_pt.add_argument("--model", help="Optional model override for the chosen adapter")
    p_pt.add_argument("--timeout", type=int, default=120)
    p_pt.add_argument("--fee-bps", type=float, default=10.0)
    p_pt.add_argument("--slippage-bps", type=float, default=5.0)
    p_pt.add_argument("--train-sessions", type=int, default=80)
    p_pt.add_argument("--test-sessions", type=int, default=25)
    p_pt.add_argument("--ledger-dir", default="outputs/ledger")
    p_pt.add_argument("--family", default="agent_family")
    p_pt.add_argument("--skip-review", action="store_true")
    p_pt.add_argument("--output")

    p_aud = sub.add_parser("audit-family", help="Run family-level CSCV/PBO, DSR, and effective-trial audit on the ledger")
    p_aud.add_argument("--ledger-dir", required=True)
    p_aud.add_argument("--family", default="")
    p_aud.add_argument("--output")

    p_ver = sub.add_parser("verify-independent", help="Run all 4 independent second-implementation & negative-control checks")
    p_ver.add_argument("--data")
    p_ver.add_argument("--benchmark")
    p_ver.add_argument("--output")

    p_dec = sub.add_parser("decimal-sim", help="Run exact Decimal single-asset simulation with buy-and-hold reference")
    p_dec.add_argument("--data", required=True)
    p_dec.add_argument("--config", required=True)
    p_dec.add_argument("--output")

    args = parser.parse_args(argv)
    dispatch = {
        "prepare-data": _cmd_prepare_data,
        "eval-factor": _cmd_eval_factor,
        "run-experiment": _cmd_run_experiment,
        "propose-and-test": _cmd_propose_and_test,
        "audit-family": _cmd_audit_family,
        "verify-independent": _cmd_verify_independent,
        "decimal-sim": _cmd_decimal_sim,
    }
    return dispatch[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
