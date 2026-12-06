"""Independent second-implementation verification checks (Appendix C compliance).

Avoids circular self-checking by verifying ATS's deterministic core against:
1. Separate pure-Python Decimal arithmetic on a hand-checkable 4-bar HKD 10,000 trial.
2. Planted look-ahead leakage negative controls (AST guard + causal-invariance check).
3. Planted placebo / p-hacking negative controls (VerificationPolicy + DSR/PBO gate).
4. Independent equal-weight open-to-open return cross-check against quant_toolkit.
"""
from __future__ import annotations

from decimal import Decimal
import math
from typing import Any

import numpy as np

from . import core, factor_factory, quant_toolkit, quant_validation, validation_policy


def check_hand_calculated_hkd_trial() -> dict[str, Any]:
    """Independent pure-Python Decimal arithmetic vs ats_kit.core.simulate on DEMO.HK."""
    bars = [
        core.Bar(date="2026-10-05", symbol="DEMO.HK", close=Decimal("100"), currency="HKD"),
        core.Bar(date="2026-10-06", symbol="DEMO.HK", close=Decimal("101"), currency="HKD"),
        core.Bar(date="2026-10-07", symbol="DEMO.HK", close=Decimal("103"), currency="HKD"),
        core.Bar(date="2026-10-08", symbol="DEMO.HK", close=Decimal("104"), currency="HKD"),
    ]
    cfg = core.Config(
        initial_cash=Decimal("10000"),
        currency="HKD",
        fee_bps=Decimal("10"),
        slippage_bps=Decimal("5"),
        max_allocation=Decimal("0.95"),
        lot_size=1,
        lookback=1,
        strategy="momentum",
    )
    sim_mom = core.simulate(bars, cfg)
    sim_bh = core.simulate(
        bars,
        core.Config(
            initial_cash=cfg.initial_cash, currency=cfg.currency, fee_bps=cfg.fee_bps,
            slippage_bps=cfg.slippage_bps, max_allocation=cfg.max_allocation,
            lot_size=cfg.lot_size, lookback=cfg.lookback, strategy="buy_hold",
        ),
    )

    # Independent hand arithmetic (no calls into core.simulate / core.advance):
    # Buy-and-hold enters at bar 1 (close=101): fill = 101 * (1 + 5/10000) = 101.0505
    bh_fill = Decimal("101") * (Decimal("1") + Decimal("5") / Decimal("10000"))
    bh_cost_per_share = bh_fill * (Decimal("1") + Decimal("10") / Decimal("10000"))
    bh_shares = int((Decimal("10000") * Decimal("0.95")) // bh_cost_per_share)
    bh_cash = Decimal("10000") - bh_shares * bh_cost_per_share
    bh_expected_end = bh_cash + bh_shares * Decimal("104")

    # 1-bar momentum evaluates close[1] > close[0] (101 > 100 -> True) at bar 1, executes at bar 2 (close=103)
    mom_fill = Decimal("103") * (Decimal("1") + Decimal("5") / Decimal("10000"))
    mom_cost_per_share = mom_fill * (Decimal("1") + Decimal("10") / Decimal("10000"))
    mom_shares = int((Decimal("10000") * Decimal("0.95")) // mom_cost_per_share)
    mom_cash = Decimal("10000") - mom_shares * mom_cost_per_share
    mom_expected_end = mom_cash + mom_shares * Decimal("104")

    bh_actual = Decimal(str(sim_bh["ending_equity"]))
    mom_actual = Decimal(str(sim_mom["ending_equity"]))
    bh_diff = abs(bh_actual - bh_expected_end)
    mom_diff = abs(mom_actual - mom_expected_end)
    passed = bh_diff <= Decimal("0.000001") and mom_diff <= Decimal("0.000001")
    return {
        "check": "independent_decimal_hkd_trial",
        "passed": passed,
        "buy_and_hold": {
            "expected_shares": bh_shares,
            "expected_final_equity": str(bh_expected_end),
            "actual_final_equity": str(bh_actual),
            "abs_diff": str(bh_diff),
        },
        "momentum": {
            "expected_shares": mom_shares,
            "expected_final_equity": str(mom_expected_end),
            "actual_final_equity": str(mom_actual),
            "abs_diff": str(mom_diff),
        },
    }


def check_planted_leakage_rejected(panel: dict[str, Any]) -> dict[str, Any]:
    """Negative control: verify unsafe/future-peeking expressions are rejected while causal AST passes."""
    bench = panel["benchmark"]
    bad_exprs = [
        ("negative_delay_lookahead", "delay(close, -1) / close - 1"),
        ("retroactive_adjusted_close_leak", "cs_rank(adjusted_close)"),
        ("forbidden_import_exec", "__import__('os').system('echo leak')"),
        ("unknown_future_fn", "future_return(close, 5)"),
    ]
    rejected: dict[str, str] = {}
    for label, expr in bad_exprs:
        try:
            factor_factory.validate_expression(expr)
            # If validate_expression didn't raise, evaluate_expression must still catch it
            factor_factory.evaluate_expression(expr, panel, benchmark=bench)
            return {"check": "planted_leakage_rejection", "passed": False, "failed_to_reject": label}
        except Exception as exc:
            rejected[label] = str(exc)

    valid_expr = "cs_rank(ts_mean(rel_ret, 20) / (ts_std(ret, 20) + 1e-6))"
    causal_ok = bool(factor_factory.verify_causal_invariance(valid_expr, panel, benchmark=bench))
    return {
        "check": "planted_leakage_rejection",
        "passed": len(rejected) == len(bad_exprs) and causal_ok,
        "rejected_expressions": rejected,
        "valid_causal_expression_invariance": causal_ok,
    }


def check_planted_placebo_and_phacking_blocked() -> dict[str, Any]:
    """Negative control: verify placebo names and p-hacked noise series are blocked by VerificationPolicy."""
    is_placebo, tokens = validation_policy.detect_placebo(
        {"factor_expressions": {"sign_flip_alpha": "cs_rank(returns)"}},
        candidate_name="sign_flip_alpha",
    )
    rng = np.random.default_rng(20261206)
    noise_strat = rng.normal(0.0001, 0.012, size=80).tolist()
    noise_stress = [r - 0.0005 for r in noise_strat]
    ew = rng.normal(0.0003, 0.010, size=80).tolist()
    cash = [0.0] * 80
    gate = quant_validation.evaluate_promotion_gates(
        {"factor_expressions": {"sign_flip_alpha": "cs_rank(returns)"}, "exposure_mode": "long_only"},
        strategy_returns=noise_strat,
        strategy_stress_returns=noise_stress,
        equal_weight_returns=ew,
        cash_returns=cash,
        drawdown=0.14,
        turnover=0.35,
        periods_per_year=50.4,
        cumulative_k_eff=25.0,
        candidate_name="sign_flip_alpha",
    )
    passed = is_placebo and (not gate.get("passed"))
    return {
        "check": "planted_placebo_and_phacking_gate",
        "passed": passed,
        "placebo_detected": is_placebo,
        "placebo_tokens": tokens,
        "gate_passed": bool(gate.get("passed")),
        "failed_gates": gate.get("reasons") or [],
    }


def check_independent_equal_weight_and_causality(panel: dict[str, Any]) -> dict[str, Any]:
    """Run quant_experiment + verify_experiment_causality and cross-check equal-weight math independently."""
    bench = panel["benchmark"]
    spec = {
        "benchmark": bench,
        "factor_expressions": {"vol_mom_20": "cs_rank(ts_mean(rel_ret, 20) / (ts_std(ret, 20) + 1e-6))"},
        "features": ["vol_mom_20"],
        "model": "rank_composite",
        "allocator": "equal_weight",
        "exposure_mode": "long_only",
        "holding_sessions": 5,
        "rebalance_every": 5,
        "top_k": 3,
        "fee_bps": 10.0,
        "slippage_bps": 5.0,
        "stress_multiplier": 2.0,
        "turnover_buffer": 0.05,
        "train_sessions": 80,
        "test_sessions": 25,
    }
    report = quant_toolkit.quant_experiment(panel, spec)
    causality = quant_toolkit.verify_experiment_causality(panel, spec, report=report, cutoffs=2)
    # Independently recompute compounded return from the reported equal_weight period return vector
    ew_rets = report.get("aligned_returns", {}).get("equal_weight") or []
    indep_nav = 1.0
    peak = 1.0
    indep_dd = 0.0
    for r in ew_rets:
        indep_nav *= 1.0 + float(r)
        peak = max(peak, indep_nav)
        indep_dd = max(indep_dd, 1.0 - indep_nav / peak)
    ew_summary = report.get("summaries", {}).get("equal_weight") or {}
    reported_ret = ew_summary.get("return")
    reported_dd = ew_summary.get("drawdown")
    ret_diff = abs((indep_nav - 1.0) - float(reported_ret)) if reported_ret is not None else math.inf
    dd_diff = abs(indep_dd - float(reported_dd)) if reported_dd is not None else math.inf
    passed = bool(causality.get("passed")) and ret_diff < 1e-11 and dd_diff < 1e-11
    return {
        "check": "independent_ew_compound_and_prefix_causality",
        "passed": passed,
        "prefix_causality_passed": bool(causality.get("passed")),
        "prefix_max_return_diff": causality.get("max_return_diff"),
        "prefix_max_weight_diff": causality.get("max_weight_diff"),
        "ew_periods": len(ew_rets),
        "ew_return_abs_diff": ret_diff,
        "ew_drawdown_abs_diff": dd_diff,
    }


def run_all_independent_checks(panel: dict[str, Any]) -> dict[str, Any]:
    results = [
        check_hand_calculated_hkd_trial(),
        check_planted_leakage_rejected(panel),
        check_planted_placebo_and_phacking_blocked(),
        check_independent_equal_weight_and_causality(panel),
    ]
    return {
        "all_passed": all(r["passed"] for r in results),
        "checks": results,
    }
