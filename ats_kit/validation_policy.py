"""Centralized statistical validation, benchmark-control, and exposure safety policy."""
from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any


PLACEBO_PATTERN = re.compile(
    r'placebo|control|sign[_-]?ctl|sign[_-]?flip|null[_-]?signal|random[_-]?signal',
    re.IGNORECASE,
)


@dataclass(frozen=True)
class VerificationPolicy:
    """Parameterized statistical, benchmark, and risk thresholds for Paper promotion."""

    min_dsr: float = 0.95
    max_pbo: float = 0.25
    min_cpcv_q25_sharpe: float = 0.0
    min_ew_excess_ir: float = 0.0
    max_drawdown_long_only: float = 0.25
    max_drawdown_long_short: float = 0.20
    cpcv_n_groups: int = 8
    cpcv_n_test_groups: int = 2
    min_observations: int = 24
    require_ew_excess_for_long_only: bool = True
    require_ew_excess_for_long_short: bool = True
    allow_short_live_default: bool = False

    def max_drawdown_for(self, exposure_mode: str) -> float:
        if exposure_mode == 'long_short':
            return float(self.max_drawdown_long_short)
        return float(self.max_drawdown_long_only)


DEFAULT_POLICY = VerificationPolicy()


def detect_placebo(spec: dict[str, Any], *, candidate_name: str | None = None) -> tuple[bool, list[str]]:
    """Return (is_placebo, matched_tokens) when active features or recipe names indicate a placebo/control/sign-flip."""
    candidates: list[tuple[str, str]] = []
    if isinstance(candidate_name, str) and candidate_name.strip():
        candidates.append(('candidate_name', candidate_name.strip()))
    for key in ('name', 'strategy_name', 'label', 'variant'):
        val = spec.get(key)
        if isinstance(val, str) and val.strip():
            candidates.append((key, val.strip()))
    for feat in spec.get('features') or ():
        if isinstance(feat, str) and feat.strip():
            candidates.append(('feature', feat.strip()))
    for mapping_key in ('factor_expressions', 'feature_formulas'):
        mapping = spec.get(mapping_key)
        if isinstance(mapping, dict):
            for fname in mapping:
                if isinstance(fname, str) and fname.strip():
                    candidates.append((mapping_key, fname.strip()))

    matches: list[str] = []
    for source, text in candidates:
        if PLACEBO_PATTERN.search(text):
            label = f'{source}:{text}'
            if label not in matches:
                matches.append(label)
    return bool(matches), matches


def short_execution_allowed(scope: dict[str, Any] | None, *, policy: VerificationPolicy = DEFAULT_POLICY) -> bool:
    """Strictly gate live/paper Alpaca short order submission behind explicit operator scope authorization."""
    if not isinstance(scope, dict):
        return bool(policy.allow_short_live_default)
    return scope.get('allow_short_live') is True
