---
name: quant-research-gate
description: |
  Run a deterministic quantitative factor research, causality audit, and statistical promotion gate workflow.
  Use when evaluating a stock or ETF trading hypothesis with purged walk-forward validation, transaction costs, trial accounting, and independent verification.
  Do NOT use for live real-money order execution, investment advice, or unverified single-prompt stock picking.
---

# Quant Research Gate (Framework-Agnostic Skill)

A thin, harness-agnostic Agent Skill built on the **"Intelligence as a Component, Deterministic Code as Gatekeeper"** architecture from Autonomous Trading System (ATS). It works identically in **WorkSwarm (JiuwenSwarm)**, **Codex**, **Claude Code**, or **GitHub Copilot**.

## Core Principle

The agent handles ONLY hypothesis formulation, mechanism critique, and honest interpretation of measured results. **Deterministic Python code** owns data validation, AST causality checks, purged/embargoed walk-forward CV, transaction-cost stress, append-only trial accounting (preventing p-hacking), statistical gates (DSR, CSCV/PBO, Hansen SPA, placebo blocking), and independent arithmetic checks.

## Inputs

- A validated multi-asset daily OHLCV CSV (columns: `date,symbol,open,high,low,close,adjusted_close,volume,dividend,split`) with an explicit `--benchmark` symbol, OR fresh public market data retrieved via `prepare-data --yfinance`.
- A fresh output directory and SQLite ledger directory (`--ledger-dir`) so every attempted trial is recorded.

## Procedure

1. **Validate inputs before modeling**:
   ```bash
   python -m ats_kit.cli prepare-data --csv <DATA_CSV> --benchmark <BENCH> --output <DATA_CSV> --meta-output <OUT>/data_meta.json
   ```
   Confirm dates, symbols, SHA-256 hash, price basis, and zero missing/duplicate rows. Stop on invalid data.

2. **Pre-register a causal hypothesis and AST expression BEFORE inspecting test returns**:
   - Use ONLY causal fields (`close, open, high, low, volume, tr_close, ret, rel_ret, mkt_ret, distribution`).
   - NEVER use `adjusted_close` (backward-adjustment look-ahead) or negative delays.
   - Check factor causality and rank IC:
     ```bash
     python -m ats_kit.cli eval-factor --data <DATA_CSV> --benchmark <BENCH> --expression "<EXPR>" --output <OUT>/factor_eval.json
     ```

3. **Run purged/embargoed walk-forward CV, prefix causality check, and statistical gate**:
   ```bash
   python -m ats_kit.cli run-experiment --data <DATA_CSV> --benchmark <BENCH> \
     --factor-name <NAME> --expression "<EXPR>" --hypothesis "<HYPOTHESIS>" \
     --ledger-dir <OUT>/ledger --family <FAMILY> --output <OUT>/experiment.json
   ```
   Every run automatically logs into `<OUT>/ledger` so cumulative effective trials ($N_{\text{eff}}$) cannot be hidden.

4. **Run independent second-implementation & negative-control checks**:
   ```bash
   python -m ats_kit.cli verify-independent --data <DATA_CSV> --benchmark <BENCH> --output <OUT>/independent_check.json
   ```

5. **Report measured results honestly**:
   - Report strategy net return, drawdown, stressed-cost return, equal-weight & market benchmarks, prefix causality diff, `cumulative_k_eff`, and `promotion_gate.passed` / `reasons`.
   - Treat negative or inconclusive results as valid scientific outcomes. Never override a failed gate or authorize live trading.
