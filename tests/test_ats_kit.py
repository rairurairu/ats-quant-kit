"""Unit and end-to-end tests for ATS Quant Kit."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from ats_kit import adapters, cli, data_loader, independent_check


class TestATSQuantKit(unittest.TestCase):
    def test_independent_verification_suite(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            panel = data_loader.write_synthetic_panel_csv(Path(td) / "syn.csv", n_sessions=240)
            res = independent_check.run_all_independent_checks(panel)
            self.assertTrue(res["all_passed"], json.dumps(res, indent=2))
            self.assertEqual(len(res["checks"]), 4)

    def test_adapter_rejects_malformed_and_unsafe_proposals(self) -> None:
        # 1. Retroactive adjusted_close leak must fail validation
        errs_leak = adapters.validate_proposal_payload({
            "hypothesis": "Test retroactive adjusted close signal on ETFs.",
            "economic_mechanism": "Uses adjusted_close directly which leaks future dividends.",
            "factor_name": "bad_adj_factor",
            "factor_expression": "cs_rank(adjusted_close)",
            "holding_sessions": 5,
            "rebalance_every": 5,
            "exposure_mode": "long_only",
            "turnover_buffer": 0.05,
            "invalidation_criteria": "Reject if causality check fails.",
        })
        self.assertTrue(any("Unsafe or invalid factor AST" in e for e in errs_leak), errs_leak)

        # 2. Placebo / sign-flip identifier must fail validation
        errs_placebo = adapters.validate_proposal_payload({
            "hypothesis": "Sign flip placebo control check on ETFs.",
            "economic_mechanism": "Placebo mechanism should be blocked deterministically.",
            "factor_name": "placebo_signal_v1",
            "factor_expression": "cs_rank(ts_mean(rel_ret, 20))",
            "holding_sessions": 5,
            "rebalance_every": 5,
            "exposure_mode": "long_only",
            "turnover_buffer": 0.05,
            "invalidation_criteria": "Always reject placebo.",
        })
        self.assertTrue(any("Placebo/control identifier rejected" in e for e in errs_placebo), errs_placebo)

        # 3. Valid causal proposal passes
        errs_ok = adapters.validate_proposal_payload({
            "hypothesis": "Volatility-scaled relative momentum persists across 5-session holds.",
            "economic_mechanism": "Gradual information diffusion scaled by trailing realized volatility.",
            "factor_name": "vol_mom_20d",
            "factor_expression": "cs_rank(ts_mean(rel_ret, 20) / (ts_std(ret, 20) + 1e-6))",
            "holding_sessions": 5,
            "rebalance_every": 5,
            "exposure_mode": "long_only",
            "turnover_buffer": 0.05,
            "invalidation_criteria": "Reject if DSR < 0.95 or stressed return trails equal-weight.",
        })
        self.assertEqual(errs_ok, [])

    def test_extract_json_from_fenced_prose(self) -> None:
        raw = 'Sure! Here is the JSON:\n```json\n{"a": 1, "b": "ok"}\n```\nDone.'
        self.assertEqual(adapters.extract_json_object(raw), {"a": 1, "b": "ok"})

    def test_end_to_end_cli_propose_and_test_deterministic(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            csv_path = root / "panel.csv"
            out_json = root / "run.json"
            ledger_dir = root / "ledger"
            self.assertEqual(
                cli.main(["prepare-data", "--synthetic", "--benchmark", "BMK", "--sessions", "240", "--output", str(csv_path)]),
                0,
            )
            rc = cli.main([
                "propose-and-test",
                "--adapter", "deterministic",
                "--data", str(csv_path),
                "--benchmark", "BMK",
                "--ledger-dir", str(ledger_dir),
                "--family", "unit_test_family",
                "--output", str(out_json),
            ])
            self.assertEqual(rc, 0)
            rec = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(rec["status"], "completed")
            self.assertTrue(rec["proposal_step"]["valid"])
            self.assertTrue(rec["experiment_step"]["causal_invariance_passed"])
            self.assertTrue(rec["experiment_step"]["prefix_causality"]["passed"])
            self.assertGreaterEqual(rec["experiment_step"]["ledger"]["recorded_trials"], 1)
            self.assertTrue(rec["review_step"]["valid"])

    def test_cli_decimal_sim_matches_hand_check(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "dec.json"
            rc = cli.main([
                "decimal-sim",
                "--data", str(repo_root / "examples" / "sample_hkd_trial.csv"),
                "--config", str(repo_root / "examples" / "sample_config.json"),
                "--output", str(out),
            ])
            self.assertEqual(rc, 0)
            data = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(data["buy_hold"]["ending_equity"], "10264.9058035")
            self.assertEqual(data["strategy"]["ending_equity"], "10077.7812620")


if __name__ == "__main__":
    unittest.main()
