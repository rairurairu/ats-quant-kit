# ATS Quant Kit (`ats-quant-kit`)

> **Intelligence as a Component, Deterministic Code as Gatekeeper**  
> A portable, laptop-runnable quantitative research and statistical verification workbench extracted from the 284-commit **Autonomous Trading System (ATS)**, designed for the [openJiuwen / JiuwenSwarm (WorkSwarm)](https://github.com/openJiuwen-ai/jiuwenswarm) ecosystem and any swappable AI agent CLI.

---

## Finance User, Task, and Supported Scope

- **User**: Quantitative researcher, finance student, or systematic strategy operator evaluating cross-sectional equity/ETF hypotheses.
- **Task**: Convert dated multi-asset OHLCV market data into a causally verified, transaction-costed, purged/embargoed walk-forward evaluation with append-only trial accounting (preventing p-hacking), formal statistical promotion gates (CSCV/PBO, autocorrelation-adjusted DSR, Hansen SPA, placebo blocking), and independent arithmetic verification.
- **Architecture Philosophy**: Deterministic Python owns the outer control loop, clocks, math, ledger, and gates. AI agents (**WorkSwarm `jiuwenswarm-process` / `jiuwenswarm chat`**, **GitHub Copilot CLI**, **OpenAI Codex CLI**, **Claude Code CLI**, or any **OpenAI-compatible API**) plug in strictly as **replaceable, untrusted reasoning components** behind a validated JSON boundary—never controlling broker accounts, ledgers, or thresholds.
- **Paper-first & live-disabled**: Real-money live trading is neither implemented nor authorized.

---

## Required Software & Tested Versions

- **Python**: `3.11+` (tested on Windows 11, CPython `3.12.16`)
- **Core dependencies**: Standard library alone runs `decimal-sim` (exact `Decimal` backtest). Full quant stack (`requirements.txt`): `numpy>=2.0`, `pandas>=2.2`, `scipy>=1.14`, `statsmodels>=0.14`, `scikit-learn>=1.5`, `arch>=7.0`, `ml4t-diagnostic==0.2.1`, `skfolio==1.15.7`, `yfinance>=1.8`.
- **Optional AI Agent CLIs (swappable)**:
  - **WorkSwarm / JiuwenSwarm**: `jiuwenswarm-process --run-json` (`--adapter workswarm-process`), `jiuwenswarm chat --json` (`--adapter workswarm-cli`), or native local Gateway WebSocket `ws://127.0.0.1:19001/tui` (`--adapter workswarm-ws`, tested live against Windows WorkSwarm Desktop / `deepseek-v4-flash-0731`) — [openJiuwen-ai/jiuwenswarm](https://github.com/openJiuwen-ai/jiuwenswarm)
  - **GitHub Copilot CLI**: `1.0.88` (`--adapter copilot`)
  - **OpenAI Codex CLI / Claude Code CLI / OpenAI-compatible HTTP**: `--adapter codex|claude|openai`
  - **Zero-LLM Control**: `--adapter deterministic` (requires no API key or model access)

---

## Input Files, Units, Sources, and Data-Access Instructions

1. **Bundled lawful offline examples (zero network)**:
   - `examples/sample_multi_asset_panel.csv`: 240-session deterministic synthetic multi-asset daily OHLCV panel (`BMK` + `ETF_A..ETF_F`, USD, `seed=20261206`, `split=0` on non-split days).
   - `examples/sample_hkd_trial.csv` + `examples/sample_config.json`: 4-bar hand-checkable HKD 10,000 trial (`DEMO.HK`, 10 bps fees, 5 bps slippage, 95% allocation, 1-share lots).
2. **Public market data via `yfinance`** (optional; subject to Yahoo Finance terms):
   ```bash
   python -m ats_kit.cli prepare-data --yfinance \
     --symbols XLK,XLF,XLE,XLV,XLI,TLT,GLD,IWM --benchmark SPY \
     --start 2024-06-01 --end 2026-12-01 \
     --output outputs/fresh_run/etf_panel.csv \
     --meta-output outputs/fresh_run/etf_panel_meta.json
   ```
   Records exact tickers, `auto_adjust=False` price basis (raw OHLC + explicit `Adj Close`, `Dividends`, `Stock Splits`), UTC retrieval timestamp, and file SHA-256.


---

## How to Start: Exact Commands & Skill Invocation

```bash
# 1. Install dependencies (optional venv recommended)
pip install -r requirements.txt

# 2. Run all unit tests
python -m unittest discover -s tests -v

# 3. Run all 4 independent verification & negative-control checks (hand Decimal math,
#    planted look-ahead leakage, planted placebo/p-hacking, and prefix causality <= 1e-12)
python -m ats_kit.cli verify-independent --data examples/sample_multi_asset_panel.csv --benchmark BMK

# 4. Run the full deterministic loop with ANY swappable agent component
#    (workswarm-ws | workswarm-process | workswarm-cli | copilot | codex | claude | openai | deterministic)
python -m ats_kit.cli propose-and-test \
  --adapter workswarm-ws \
  --data examples/sample_multi_asset_panel.csv \
  --benchmark BMK \
  --ledger-dir outputs/my_run/ledger \
  --family my_family \
  --output outputs/my_run/result.json
```

**Framework-Agnostic Skill Invocation (WorkSwarm / Codex / Claude Code / Copilot)**:
Load `skills/quant-research-gate/SKILL.md` in a fresh session and provide a CSV path, benchmark ticker, and fresh output directory.

---

## Verified Cross-Harness Evaluation (Fresh Runs, Dec 6, 2026)

All runs below used the exact same deterministic gatekeeper (`quant-toolkit-v4`, 10 bps fee + 5 bps slippage, 2x cost stress, 5% turnover buffer, prefix causality tolerance `1e-12`):

| Case & Input | Adapter | Factor / Horizon | Net Return | 2x Stress Return | EW Benchmark | Prefix Causality Diff | CPCV PBO / DSR / SPA p | Gate Verdict |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | :---: | :---: |
| **9-ETF Public (`yfinance`, 626 sessions, `2024-06-03..2026-11-30`)** | `deterministic` | `vol_scaled_excess_mom_20d` (5d) | +26.69% | +22.88% | +27.49% | `0.0` | 60.7% / 0.360 / 0.523 | **REJECT** |
| **9-ETF Public** (same frozen CSV) | `copilot` (1.0.88) | `risk_scaled_relative_momentum` (5d) | +26.69% | +22.88% | +27.49% | `0.0` | 60.7% / 0.360 / 0.523 | **REJECT** |
| **9-ETF Public** (same frozen CSV) | **`workswarm-ws`** (live Gateway) | `risk_adj_momentum_60` (10d) | +23.71% | +21.49% | +26.37% | `0.0` | 32.1% / 0.361 / 0.590 | **REJECT** |
| **Synthetic Offline (`sample_multi_asset_panel.csv`, 240 sessions)** | **`workswarm-ws`** (live Gateway) | `vol_adj_rel_momentum_20` (5d) | +13.01% | +12.00% | +22.29% | `0.0` | 0.0% / 0.018 / 0.464 | **REJECT** |

- **Independent checks (`verify-independent`)**: **4/4 PASSED** (`DEMO.HK` exact `Decimal` buy-and-hold `HK$10,264.9058035` and momentum `HK$10,077.7812620`, `abs_diff = 0E-7`; planted `adjusted_close` and negative `delay` rejected; planted `sign_flip_alpha` placebo blocked; 538-period equal-weight compounding `abs_diff = 0.0`).
- **Key finding**: Strategies that appear superficially profitable (+13% to +27% net) fail statistical and equal-weight controls—and both WorkSwarm and Copilot honestly report the negative verdict when bound to deterministic gate outputs.

---

## Output Files and What They Mean

- `result.json`: Auditable end-to-end record containing `input_sha256`, `proposal_step` (agent output + deterministic AST/schema validation), `experiment_step` (walk-forward metrics, equal-weight & market benchmarks, 2x cost-stress return, turnover-buffer binding rate, `prefix_causality` diff, `ledger.cumulative_k_eff`, and `promotion_gate`), and `review_step`.
- `ledger/experiment_ledger.db`: Append-only SQLite trial ledger recording every executed experiment so cumulative effective trials ($N_{\text{eff}}$) cannot be hidden by selective reporting.
- `independent_check.json`: Independent pure-Python `Decimal` verification (`DEMO.HK` buy-and-hold `HK$10,264.9058035`, momentum `HK$10,077.7812620`, `abs_diff = 0`) plus negative-control proofs (`adjusted_close` rejected, negative `delay` rejected, `sign_flip_alpha` placebo blocked).

---

## Known Failures and Limitations

- **Historical OHLCV replay is not live execution**: Free daily Yahoo Finance panels lack point-in-time historical index membership (survivorship bias), delisting cash-in-lieu proceeds, and intraday bid/ask quote depth.
- **Statistical power on short samples**: Small windows yield wide confidence intervals and low DSR/SPA power; negative or inconclusive verdicts (`promotion_gate.passed = false`) are expected and scientifically honest outcomes.
- **External CLI reliability**: Third-party agent CLIs can return prose-wrapped JSON, violate array bounds, or fail on local auth/model errors; `ats_kit/adapters.py` validates every output deterministically and fails closed rather than silently accepting malformed proposals.

---

## Architecture, Attribution, AI Assistance, and License

- **Architecture & 284-Commit Lessons**: See [docs/ARCHITECTURE_AND_LESSONS.md](docs/ARCHITECTURE_AND_LESSONS.md).
- **openJiuwen / JiuwenSwarm Community**: Built for and tested with [https://github.com/openJiuwen-ai/jiuwenswarm](https://github.com/openJiuwen-ai/jiuwenswarm) (`workswarm` / `jiuwenswarm-process`).
- **Third-Party Libraries & Attribution**: Uses open-source libraries including `ml4t-diagnostic` (MIT), `skfolio` (BSD-3-Clause), `arch` (NCSA), `statsmodels` (BSD-3-Clause), `scikit-learn` (BSD-3-Clause), `numpy`/`pandas`/`scipy` (BSD-3-Clause), and `yfinance` (Apache-2.0). Methodological inspiration from Stefan Jansen's ML4T, Hansen (2005) SPA, Bailey & López de Prado (2014) DSR/CSCV-PBO, and Spinu (2013) ERC risk parity.
- **AI Assistance Disclosure**: Core system design, architectural philosophy, requirements, and verification decisions are author-owned. AI coding assistants (Codex, Antigravity, MiniMax, and WorkSwarm) assisted with code authoring, refactoring, test generation, and documentation review; all financial calculations, causality invariants, and execution outputs were independently verified by deterministic code and tests.
- **License**: [MIT License](LICENSE).
