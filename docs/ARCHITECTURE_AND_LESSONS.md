# Architecture & Engineering Lessons from Autonomous Trading System (ATS)

This note distills the key architectural principles and hard-won empirical lessons from the **284-commit, 700-test development** of the Autonomous Trading System (ATS) into a reusable blueprint for the [openJiuwen / JiuwenSwarm](https://github.com/openJiuwen-ai/jiuwenswarm) community.

---

## 1. First-Principle Split: Intelligence as a Component, Deterministic Code as Gatekeeper

A common failure mode in AI-agent finance projects is placing an LLM chat loop (or a token-heavy multi-persona swarm) in charge of the entire workflow—data cleaning, backtesting, performance evaluation, and self-grading. Across 284 commits of real quantitative and paper-trading engineering, we found that **inverting the control loop** is strictly more reliable, auditable, and cost-effective:

```mermaid
flowchart LR
    H["Deterministic Host<br/>(Clocks, Validation, Ledger, Gates)"] -->|"Strict JSON context<br/>(no future data, no secrets)"| A["Replaceable Agent Component<br/>(WorkSwarm / Copilot / Codex / Claude / API)"]
    A -->|"Untrusted JSON proposal"| V["Deterministic Schema & AST Guard<br/>(forbids adjusted_close, neg delay, placebo)"]
    V -->|"Valid causal AST"| E["Purged Walk-Forward CV v4<br/>+ Prefix Causality Check<br/>+ Cost Stress & Turnover Buffer"]
    E -->|"Append-only record"| L["SQLite Experiment Ledger<br/>(Cumulative Effective Trials N_eff)"]
    L --> G["Statistical Promotion Gate<br/>(CSCV/PBO, DSR, Hansen SPA)"]
    G -->|"Measured facts only"| A2["Optional Skeptical Review<br/>(cannot override failed gates)"]
```

| Responsibility | Owner | Why |
| :--- | :--- | :--- |
| Hypothesis formulation, mechanism critique, diagnostic interpretation | **Replaceable Agent CLI** (`WorkSwarm`, `Copilot`, `Codex`, `Claude`, API) | Reasoning and synthesis genuinely benefit from LLM intelligence. |
| Data clocks, corporate-action checks, AST causality, walk-forward CV, transaction costs, accounting, risk & order limits | **Deterministic Python** | Must be 100% repeatable, unit-testable, immune to prompt injection, and verifiable to `1e-12` / exact `Decimal`. |
| Trial history & multiple-testing correction | **Append-only SQLite Experiment Ledger** | LLMs forget failed prompts; silent selective reporting destroys statistical validity. |
| Live real-money authorization | **Explicit human operator boundary outside agent control** | Never implemented or authorized inside agent-writable code/config. |

---

## 2. Why Replaceable CLI Components Beat Chat-Orchestrated Swarms in Finance

1. **Zero framework lock-in**: By defining a minimal `stdin JSON -> stdout schema-validated JSON` contract (`ats_kit/adapters.py`), `jiuwenswarm-process --run-json`, `jiuwenswarm chat --json`, `copilot`, `codex`, `claude`, and OpenAI-compatible endpoints become **drop-in interchangeable components**.
2. **Hard security boundary ("Brain-Hand Separation")**: Passing `permissions.tools: {"run_shell": "deny", "write_file": "deny"}` and `output_schema` to `jiuwenswarm-process` guarantees the reasoning turn cannot touch broker credentials, mutate ledgers, or alter evaluation thresholds.
3. **Predictable cost and failure isolation**: One-shot bounded turns (`max_turns: 2`, explicit timeout) eliminate runaway token loops and make cross-harness benchmarking (schema pass rate, latency, downstream determinism) trivial to measure.


---

## 3. Hard-Won Quantitative & Operational Lessons (From 284 Commits)

1. **Retroactive `adjusted_close` is silent look-ahead leakage**: Yahoo Finance's `Adj Close` divides historical closes by *future* dividends and splits. `ats_kit/factor_factory.py` explicitly forbids `adj_close` / `adjusted_close` in factor ASTs and uses forward-compounded causal total-return `tr_close` instead.
2. **End-to-end prefix causality verification catches subtle bugs**: Truncating the panel at interior historical cutoffs and re-running the entire walk-forward pipeline from scratch (`verify_experiment_causality`, tolerance `<= 1e-12`) proves zero leakage across feature computation, cross-sectional scaling, and portfolio weights.
3. **Negative findings are the most important proof that a gate works**:
   - In ATS's 9-arm US position-limit study (12 vs 15 slots), Hansen's Superior Predictive Ability (SPA) test yielded `p = 0.9926` (bootstrap block length 5; sensitivity `0.9892` at 3 and `0.9950` at 8), showing no statistical superiority over the 12-slot control.
   - In ATS's legacy exit economics audit (3,065 test episodes), adding exit overlays reduced net proceeds by `-76` to `-284 bps` at 15 bps/side (family `p = 0.49`), preventing an unprofitable policy change from reaching paper execution.
4. **Corporate actions break naive paper/simulation accounting**: A real 1-for-16 reverse split (`INLF`, November 27, 2026) with delayed broker split records forced explicit split-basis validation (`quant_toolkit.py` rejects unverified split ratios) and exclusion of corporate-action simulation artifacts from strategy realized P&L.
5. **Independent second implementations catch circular self-checks**: Repeating the same script (or asking a second LLM to agree with the first) does not verify financial math. `ats_kit/independent_check.py` verifies exact `Decimal` fills independently and runs planted look-ahead and placebo negative controls on every release.

---

## 4. Mapping to JiuwenSwarm (`openJiuwen-ai/jiuwenswarm`)

This design aligns directly with JiuwenSwarm's **One-shot Process CLI (`jiuwenswarm-process`)**, **Process SDK (`sdks/python/src/jiuwenswarm_sdk`)**, and **Brain-Hand Separation** architecture. Any JiuwenSwarm user can either:
- **Embed WorkSwarm as a headless component** via `python -m ats_kit.cli propose-and-test --adapter workswarm-process ...`, or
- **Load the thin skill** (`skills/quant-research-gate/SKILL.md`) inside an interactive WorkSwarm session to run the exact same deterministic checks.
