"""Scoring profiles (YAML presets with `extends` inheritance)."""
from __future__ import annotations

import copy
import hashlib
import json
import re
from pathlib import Path

import yaml

from .dictionary import PKG_DIR, SCORING_HORIZONS

PROFILE_DIR = PKG_DIR / "profiles"


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if k == "metrics":                      # a pillar's metric list is replaced, not merged
            out[k] = copy.deepcopy(v)
        elif isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def list_profiles() -> list[dict]:
    out = []
    for p in sorted(PROFILE_DIR.glob("*.yaml")):
        prof = load_profile(p.stem)
        out.append({"id": prof["id"], "name": prof["name"], "description": prof.get("description", "").strip()})
    return out


def load_profile(ref: str | Path | dict) -> dict:
    """Load by id ('us_equity_style'), by path, or from an already-parsed dict."""
    if isinstance(ref, dict):
        raw = copy.deepcopy(ref)
    else:
        p = Path(ref)
        if not p.suffix:
            p = PROFILE_DIR / f"{ref}.yaml"
        raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    parent = raw.pop("extends", None)
    prof = _merge(load_profile(parent), raw) if parent else raw
    return normalise(prof)


def normalise(prof: dict) -> dict:
    prof.pop("shortlists", None)        # saved alongside a profile in .yaml downloads; never part of scoring
    prof.setdefault("overrides", {})
    prof.setdefault("screens", {})
    prof.setdefault("lenses", [])
    prof.setdefault("display_metrics", [])
    prof.setdefault("relative_metrics_basis", "standard_index")
    rc = prof.setdefault("recency", {})
    rc.setdefault("mode", "off")
    rc.setdefault("surge_flag", 35)
    rc.setdefault("theme_gap", 5.0)
    rc.setdefault("theme_skew", 15.0)
    sc = prof.setdefault("scoring", {})
    sc.setdefault("min_funds_per_metric", 5)
    sc.setdefault("shrinkage_k", 1.0)
    sc.setdefault("breadth_threshold", 60)
    sc.setdefault("stress_year", 2020)
    sc.setdefault("calendar_years", 10)
    sc.setdefault("low_evidence_coverage", 0.25)
    hw = prof.setdefault("horizon_weights", {h: 0.25 for h in SCORING_HORIZONS})
    prof["horizon_weights"] = {h: float(hw.get(h, 0) or 0) for h in SCORING_HORIZONS}
    for pid, p in prof["pillars"].items():
        p.setdefault("label", pid.replace("_", " ").title())
        p["weight"] = float(p.get("weight", 0) or 0)
        p["metrics"] = {m: float(w) for m, w in (p.get("metrics") or {}).items()}
    return prof


DEFAULT_PROFILE = "us_equity_style"
BOND_PROFILE = "fixed_income"
# Morningstar fixed-income categories, e.g. 'US Fund Multisector Bond', 'Muni National Interm', 'Bank Loan',
# 'Inflation-Protected Bond', 'Short Government', 'Miscellaneous Fixed Income', 'Ultrashort Bond'.
BOND_CATEGORY_RX = re.compile(r"\b(bond|fixed income|muni|government|treasury|bank loan|inflation-protected"
                              r"|securitized|target maturity)\b", re.I)


def suggest_profile(df) -> tuple[str, str]:
    """(profile id, reason) for an uploaded list: the bond profile when most funds are fixed income.

    Uses the Morningstar Category; without categories, falls back to bond portfolio data (duration or
    credit quality) being reported for most funds. (Equity Style Box is no evidence either way: Morningstar
    fills it in for some bond funds too.)"""
    n = len(df)
    if not n:
        return DEFAULT_PROFILE, ""
    cats = df["category"].dropna().astype(str) if "category" in df else None
    if cats is not None and len(cats):
        k = int(cats.map(lambda c: bool(BOND_CATEGORY_RX.search(c))).sum())
        if 2 * k > len(cats):
            return BOND_PROFILE, f"{k} of {len(cats)} funds are in fixed-income Morningstar categories"
        return DEFAULT_PROFILE, ""
    fi = [c for c in ("eff_duration", "avg_credit_quality") if c in df]
    if fi:
        k = int(df[fi].notna().any(axis=1).sum())
        if 2 * k > n:
            return BOND_PROFILE, f"{k} of {n} funds report bond portfolio data (duration / credit quality)"
    return DEFAULT_PROFILE, ""


def profile_hash(prof: dict) -> str:
    return hashlib.sha256(json.dumps(prof, sort_keys=True, default=str).encode()).hexdigest()[:12]


def to_yaml(prof: dict) -> str:
    return yaml.safe_dump(prof, sort_keys=False, allow_unicode=True, width=110)
