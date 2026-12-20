"""Rolling returns from monthly return series (Morningstar Hypothetical exports).

Input: Morningstar *Hypothetical* "Returns" exports - one sheet per fund, the fund name above a header row
``Month | Mo Return % | | Quarter | Qtr Return % | | Calendar Year | Yr Return %``. Several files can be
uploaded together (Morningstar exports up to 10 funds at a time). A plain grid (a Date/Month column plus
one column of monthly % returns per fund) is also accepted.

Accuracy guard: the monthly returns are compounded back into each calendar year and quarter and compared
with the figures Morningstar printed in the same file. Any difference over ``TOLERANCE`` percentage points
is logged as an error naming the fund and period.

Everything here is descriptive: rolling statistics are shown on their own tabs and never enter the
composite score.
"""
from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .dictionary import norm_label
from .ingest import Grid, is_missing, read_grids, to_date, to_number
from .quality import QualityLog
from .rolling_stats import (align_rf, correlation, drawdown_path, head_to_head, period_stats, relative_stats,
                            window_stats)

TOLERANCE = 0.01                 # pct points allowed between compounded months and Morningstar's own figure
DEFAULT_WINDOWS = (12, 36, 60)
_MO = "mo return %"
_DATE_HEADS = {"month", "date", "period", "month end", "as of"}
_QTR = re.compile(r"^Q([1-4])\s+(\d{4})$")


@dataclass
class FundSeries:
    name: str
    file: str
    monthly: pd.Series                         # PeriodIndex (M) -> monthly return, in percent
    years: dict[int, float] = field(default_factory=dict)       # Morningstar calendar-year returns (%)
    quarters: dict[str, float] = field(default_factory=dict)    # 'Q3 2022' -> % (Morningstar)
    ticker: str | None = None

    @property
    def label(self) -> str:
        """Ticker, else the fund name without a trailing '(Market Return)' / '(NAV Return)' basis tag."""
        return self.ticker or _BASIS_SUFFIX.sub("", self.name).strip() or self.name


@dataclass
class Hypo:
    funds: list[FundSeries]
    log: QualityLog
    files: dict[str, str]                      # file name -> sha (first 12)
    checks: pd.DataFrame                       # one row per fund: periods checked, max abs diff, ok


# --------------------------------------------------------------------------- parsing
def _row_text(row) -> list[str]:
    return [norm_label(v) if isinstance(v, str) else "" for v in row]


def _title_above(rows: list[list], h: int) -> str | None:
    """Nearest row above the header with exactly one non-empty text cell that is not a copyright line."""
    for r in range(h - 1, -1, -1):
        vals = [v for v in rows[r] if not is_missing(v)]
        if len(vals) == 1 and isinstance(vals[0], str):
            t = re.sub(r"\s+", " ", vals[0]).strip()
            if "morningstar" in t.lower() and ("rights" in t.lower() or "©" in t or "(c)" in t.lower()):
                continue
            return t
    return None


def _column(rows: list[list], start: int, col: int, key) -> list[tuple]:
    out = []
    for r in range(start, len(rows)):
        row = rows[r]
        k = row[col] if col < len(row) else None
        if is_missing(k):
            break
        v = to_number(row[col + 1]) if col + 1 < len(row) else None
        kk = key(k)
        if kk is None:
            break
        out.append((kk, v))
    return out


def _month(v) -> pd.Period | None:
    d = to_date(v)
    return pd.Period(d, "M") if d else None


def _parse_hypo_grid(g: Grid, log: QualityLog) -> list[FundSeries]:
    rows = g.rows
    out = []
    for h, row in enumerate(rows):
        txt = _row_text(row)
        if _MO not in txt:
            continue
        j = txt.index(_MO)
        name = _title_above(rows, h) or f"{g.file} / {g.sheet}"
        months = _column(rows, h + 1, j - 1, _month) if j >= 1 else []
        s = pd.Series({p: v for p, v in months}, dtype=float).sort_index()
        s.index = pd.PeriodIndex(s.index, freq="M")
        years, quarters = {}, {}
        if "yr return %" in txt and txt.index("yr return %") >= 1:
            y = txt.index("yr return %")
            years = {int(k): v for k, v in _column(rows, h + 1, y - 1, lambda x: int(to_number(x))
                                                   if to_number(x) and 1900 < to_number(x) < 2200 else None)
                     if v is not None}
        if "qtr return %" in txt and txt.index("qtr return %") >= 1:
            q = txt.index("qtr return %")
            quarters = {k: v for k, v in _column(rows, h + 1, q - 1, lambda x: str(x).strip()
                                                 if _QTR.match(str(x).strip()) else None) if v is not None}
        if s.dropna().empty:
            log.add("warning", "Rolling returns", f"'{name}' ({g.file}) has a Mo Return % header but no monthly values")
            continue
        out.append(FundSeries(name, g.file, s, years, quarters))
    return out


def _parse_plain_grid(g: Grid, log: QualityLog) -> list[FundSeries]:
    """Date/Month column + one numeric column per fund (header = fund name or ticker)."""
    rows = g.rows
    for h, row in enumerate(rows[:30]):
        txt = _row_text(row)
        dcol = next((k for k, t in enumerate(txt) if t in _DATE_HEADS), None)
        if dcol is None:
            continue
        heads = {k: str(v).strip() for k, v in enumerate(row) if k != dcol and isinstance(v, str) and v.strip()}
        if not heads:
            continue
        data = {k: {} for k in heads}
        for r in rows[h + 1:]:
            p = _month(r[dcol]) if dcol < len(r) else None
            if p is None:
                continue
            for k in heads:
                v = to_number(r[k]) if k < len(r) else None
                if v is not None:
                    data[k][p] = v
        out = []
        for k, name in heads.items():
            if len(data[k]) >= 2:
                s = pd.Series(data[k], dtype=float).sort_index()
                s.index = pd.PeriodIndex(s.index, freq="M")
                out.append(FundSeries(name, g.file, s))
        if out:
            log.add("info", "Rolling returns", f"{g.file}: read {len(out)} monthly series from a Date-by-fund grid")
            return out
    return []


def load_hypo(paths: list[str | Path], log: QualityLog | None = None) -> Hypo:
    log = log or QualityLog()
    funds: list[FundSeries] = []
    files = {}
    for p in paths:
        p = Path(p)
        files[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()[:12]
        found = []
        for g in read_grids(p):
            found += _parse_hypo_grid(g, log)
        if not found:
            for g in read_grids(p):
                found += _parse_plain_grid(g, log)
        if not found:
            log.add("error", "Rolling returns", f"{p.name}: no monthly return series found (expected Morningstar "
                                                "Hypothetical 'Month | Mo Return %' sheets or a Date-by-fund grid)")
        funds += found
    funds = _dedupe(funds, log)
    for f in funds:
        _check_gaps(f, log)
    checks = pd.DataFrame([validate(f, log) for f in funds])
    return Hypo(funds, log, files, checks)


def _dedupe(funds: list[FundSeries], log: QualityLog) -> list[FundSeries]:
    seen: dict[str, FundSeries] = {}
    for f in funds:
        k = norm_label(f.name)
        if k not in seen:
            seen[k] = f
            continue
        a, b = seen[k].monthly, f.monthly
        both = a.index.intersection(b.index)
        if len(both) and (a[both] - b[both]).abs().max() > 1e-9:
            log.add("error", "Rolling returns", f"'{f.name}' appears twice with different monthly returns "
                                                f"({seen[k].file} vs {f.file}); the first was kept")
        else:
            log.add("info", "Rolling returns", f"'{f.name}' appears in more than one file; merged")
            seen[k].monthly = a.combine_first(b).sort_index()
            seen[k].years = {**f.years, **seen[k].years}
            seen[k].quarters = {**f.quarters, **seen[k].quarters}
    return list(seen.values())


def _check_gaps(f: FundSeries, log: QualityLog) -> None:
    s = f.monthly.dropna()
    full = pd.period_range(s.index.min(), s.index.max(), freq="M")
    missing = full.difference(s.index)
    if len(missing):
        log.add("warning", "Rolling returns", f"'{f.name}': {len(missing)} month(s) missing between "
                                              f"{s.index.min()} and {s.index.max()} (e.g. {missing[0]}); rolling "
                                              "windows that span a gap are not computed")


# --------------------------------------------------------------------------- accuracy guard
def compound(pcts) -> float:
    """Percent returns -> compounded percent return."""
    return (float(np.prod([1 + x / 100.0 for x in pcts])) - 1.0) * 100.0


def validate(f: FundSeries, log: QualityLog) -> dict:
    """Re-compound months into every calendar year / quarter Morningstar printed; compare."""
    s = f.monthly.dropna()
    diffs = []
    for y, ms_val in f.years.items():
        m = s[s.index.year == y]
        if len(m):
            diffs.append((str(y), abs(compound(m.values) - ms_val)))
    for q, ms_val in f.quarters.items():
        mt = _QTR.match(q)
        qn, yr = int(mt.group(1)), int(mt.group(2))
        m = s[(s.index.year == yr) & (s.index.quarter == qn)]
        if len(m):
            diffs.append((q, abs(compound(m.values) - ms_val)))
    bad = [(p, d) for p, d in diffs if d > TOLERANCE]
    for p, d in bad:
        log.add("error", "Rolling returns", f"'{f.name}' {p}: compounded monthly returns differ from Morningstar's "
                                            f"figure by {d:.3f} pts - check the export before relying on it")
    return {"fund": f.name, "periods_checked": len(diffs), "max_diff_pts": max((d for _, d in diffs), default=None),
            "ok": not bad if diffs else None}


# --------------------------------------------------------------------------- tickers
def match_tickers(funds: list[FundSeries], names: pd.Series) -> dict[str, str | None]:
    """{fund name: ticker or None}. ``names`` = comparison fund names indexed by ticker. Exact (normalised) match
    on the fund name, or the series header already being one of the tickers."""
    by_name: dict[str, list[str]] = {}
    for t, n in names.dropna().items():
        by_name.setdefault(_norm_name(n), []).append(t)
    out = {}
    for f in funds:
        if f.name.strip().upper() in names.index:
            out[f.name] = f.name.strip().upper()
            continue
        hits = by_name.get(_norm_name(f.name), [])
        out[f.name] = hits[0] if len(hits) == 1 else None
    return out


# Hypothetical exports label each series with its return basis, e.g. 'Fund X ETF (Market Return)' or
# 'Fund Y Fund (NAV Return)'; the comparison export names the same fund without it.
_BASIS_SUFFIX = re.compile(r"\s*\((?:market|nav|total|price|load[- ]adjusted)\s+returns?\)\s*$", re.I)


def _norm_name(s) -> str:
    s = _BASIS_SUFFIX.sub("", str(s))
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


# --------------------------------------------------------------------------- analytics
@dataclass
class Rolling:
    labels: list[str]                          # column labels (ticker or name), in input order
    names: dict[str, str]                      # label -> fund name
    monthly: pd.DataFrame                      # PeriodIndex x label, % (restricted to the analysed period)
    windows: tuple[int, ...]
    period: str                                # 'common' | 'own'
    start: pd.Period | None
    end: pd.Period | None
    series: dict[int, pd.DataFrame]            # window -> PeriodIndex x label, rolling (annualised for W > 12) %
    stats: pd.DataFrame                        # stat key x label
    notes: list[str]
    log: QualityLog | None = None              # parse + accuracy-check log (for the Data Quality tab)
    checks: pd.DataFrame | None = None         # per fund: periods re-compounded, max difference, ok
    rf: pd.Series | None = None                # risk-free monthly % used, PeriodIndex (M)
    rf_source: str = ""                        # e.g. 'FRED TB3MS (3-month T-bill)' or 'fixed 2.00% a year'
    bench: str | None = None                   # label of the series used as the benchmark, if any
    corr: pd.DataFrame | None = None           # correlation of monthly returns (label x label)
    h2h: dict[int, pd.DataFrame] = field(default_factory=dict)   # window -> % of shared windows row beat column
    drawdown: pd.DataFrame | None = None       # PeriodIndex x label, drawdown from running peak (%)
    focus: list[str] | None = None             # fund names kept when the user focused on a subset, else None

    @property
    def peers(self) -> list[str]:
        """Labels compared with each other (every series except the benchmark)."""
        return [k for k in self.labels if k != self.bench]


def rolling_window(s: pd.Series, w: int) -> pd.Series:
    """Compounded return over each trailing w-month window (annualised when w > 12), in %. Windows need w
    consecutive months with data."""
    s = s.astype(float)
    full = s.reindex(pd.period_range(s.index.min(), s.index.max(), freq="M"))
    lg = np.log1p(full / 100.0)
    tot = np.expm1(lg.rolling(w, min_periods=w).sum())
    if w > 12:
        tot = (1.0 + tot) ** (12.0 / w) - 1.0
    return (tot * 100.0).dropna()


def max_drawdown(s: pd.Series) -> float | None:
    if s.dropna().empty:
        return None
    wealth = (1 + s.dropna() / 100.0).cumprod()
    wealth = pd.concat([pd.Series([1.0]), wealth.reset_index(drop=True)])
    return float((wealth / wealth.cummax() - 1.0).min() * 100.0)


def compute_rolling(funds: list[FundSeries], windows=DEFAULT_WINDOWS, period: str = "common",
                    rf: pd.Series | None = None, rf_fixed: float = 0.0, rf_source: str = "",
                    bench: str | None = None) -> Rolling:
    """Rolling analysis. ``rf``: risk-free monthly % (e.g. ``rolling_stats.tbill_monthly``); months it does not
    cover use ``rf_fixed`` (annual %). ``bench``: the fund *name* of the series to use as the benchmark."""
    labels, names, cols = [], {}, {}
    for f in funds:
        lab = f.label
        k = 2
        while lab in cols:
            lab = f"{f.label} ({k})"
            k += 1
        labels.append(lab)
        names[lab] = f.name
        cols[lab] = f.monthly.dropna()
    notes: list[str] = []
    start = end = None
    if period == "common" and cols:
        start = max(s.index.min() for s in cols.values())
        end = min(s.index.max() for s in cols.values())
        if start > end:
            notes.append("These funds share no common months - showing each fund's full history instead.")
            period = "own"
        else:
            cols = {k: s[(s.index >= start) & (s.index <= end)] for k, s in cols.items()}
            first = max(funds, key=lambda f: f.monthly.dropna().index.min())
            notes.append(f"Common period {start.strftime('%b %Y')} - {end.strftime('%b %Y')} "
                         f"({(end - start).n + 1} months), set by the shortest history ({first.label}).")
    if period == "own" and cols:
        start = min(s.index.min() for s in cols.values())
        end = max(s.index.max() for s in cols.values())
        notes.append("Each fund over its own full history - periods differ, so compare with care.")
    monthly = pd.DataFrame(cols).sort_index()
    bench_lab = next((lab for lab in labels if names[lab] == bench), None) if bench else None
    peers = [k for k in labels if k != bench_lab]
    rf_m, rf_notes = align_rf(rf, monthly.index, rf_fixed)
    if not rf_source:
        rf_source = "3-month T-bill" if rf is not None and not rf.dropna().empty else f"fixed {rf_fixed:.2f}% a year"
    notes += rf_notes

    series = {}
    h2h = {}
    stats: dict[str, dict[str, float | None]] = {}
    for w in windows:
        roll = pd.DataFrame({k: rolling_window(s, w) for k, s in cols.items() if len(s) >= w}).sort_index()
        roll = roll.reindex(columns=[k for k in labels if k in roll.columns])
        series[w] = roll
        h2h[w] = head_to_head(roll) if roll.shape[1] >= 2 else pd.DataFrame()
        cash = rolling_window(rf_m, w) if len(rf_m) >= w else None
        broll = roll[bench_lab] if bench_lab and bench_lab in roll else None
        short = [k for k in labels if len(cols[k]) < w]
        if short:
            notes.append(f"{w}-month windows need {w} months: not available for {', '.join(short)}.")
        proll = roll[[k for k in peers if k in roll.columns]]
        multi = proll[proll.notna().sum(axis=1) >= 2]
        best = multi.idxmax(axis=1) if not multi.empty else pd.Series(dtype=object)
        med = multi.median(axis=1)
        for k in labels:
            r = roll[k].dropna() if k in roll else pd.Series(dtype=float)
            n = len(r)
            st = {}
            st[f"r{w}_n"] = n or None
            st[f"r{w}_mean"] = float(r.mean()) if n else None
            st[f"r{w}_median"] = float(r.median()) if n else None
            st[f"r{w}_min"] = float(r.min()) if n else None
            st[f"r{w}_max"] = float(r.max()) if n else None
            st[f"r{w}_pos"] = float((r > 0).mean() * 100) if n else None
            st[f"r{w}_std"] = float(r.std(ddof=1)) if n > 1 else None
            st[f"r{w}_latest"] = float(r.iloc[-1]) if n else None
            st.update(window_stats(r, w, len(cols[k]), cash, broll if k != bench_lab else None))
            if k in multi and multi[k].notna().any():
                m = multi[k].notna()
                st[f"r{w}_first"] = float((best[m] == k).mean() * 100)
                st[f"r{w}_above"] = float((multi.loc[m, k] > med[m]).mean() * 100)
            else:
                st[f"r{w}_first"] = st[f"r{w}_above"] = None
            for key, v in st.items():
                stats.setdefault(key, {})[k] = v
    for k in labels:
        s = cols[k]
        n = len(s)
        st = {"p_months": n or None,
              "p_ann_ret": ((1 + s / 100).prod() ** (12.0 / n) - 1) * 100 if n else None,
              "p_ann_vol": float(s.std(ddof=1) * math.sqrt(12)) if n > 1 else None,
              "p_max_dd": max_drawdown(s),
              "p_pos": float((s > 0).mean() * 100) if n else None,
              "p_worst": float(s.min()) if n else None,
              "p_best": float(s.max()) if n else None}
        st.update(period_stats(s, rf_m))
        st.update(relative_stats(s, cols[bench_lab], rf_m) if bench_lab and k != bench_lab
                  else relative_stats(pd.Series(dtype=float), pd.Series(dtype=float), rf_m))
        for key, v in st.items():
            stats.setdefault(key, {})[k] = None if v is None or (isinstance(v, float) and math.isnan(v)) else float(v)
    stats_df = pd.DataFrame(stats).T.reindex(columns=labels)
    if bench_lab:
        notes.append(f"Benchmark: {bench_lab}. Peer rankings (% ranked 1st, % above group median) leave it out.")
    dd = pd.DataFrame({k: drawdown_path(s) for k, s in cols.items()}).sort_index() if cols else pd.DataFrame()
    return Rolling(labels, names, monthly, tuple(windows), period, start, end, series, stats_df, notes,
                   rf=rf_m, rf_source=rf_source, bench=bench_lab, corr=correlation(monthly), h2h=h2h, drawdown=dd)


# --------------------------------------------------------------------------- presentation spec
def stat_rows(windows, bench: str | None = None) -> list[tuple[str, str, str, str, str]]:
    """(key, label, format, good direction, band) in display order. Formats follow render_xlsx.FORMATS.
    Benchmark-relative rows appear only when ``bench`` (the benchmark's label) is given."""
    out = []
    for w in windows:
        band = f"{w}-month rolling return" + (" (annualised)" if w > 12 else "")
        out += [(f"r{w}_mean", "Average", "pct", "higher", band),
                (f"r{w}_median", "Median", "pct", "higher", band),
                (f"r{w}_min", "Worst window", "pct", "higher", band),
                (f"r{w}_p5", "5th percentile", "pct", "higher", band),
                (f"r{w}_p25", "25th percentile", "pct", "higher", band),
                (f"r{w}_p75", "75th percentile", "pct", "higher", band),
                (f"r{w}_p95", "95th percentile", "pct", "higher", band),
                (f"r{w}_max", "Best window", "pct", "higher", band),
                (f"r{w}_es5", "Average of worst 5% of windows", "pct", "higher", band),
                (f"r{w}_width", "Tail width: 95th - 5th percentile (pts)", "ratio", "lower", band),
                (f"r{w}_std", "Std dev of rolling returns (pts)", "ratio", "lower", band),
                (f"r{w}_skew", "Skewness of rolling returns", "ratio", "higher", band),
                (f"r{w}_kurt", "Excess kurtosis of rolling returns", "ratio", "lower", band),
                (f"r{w}_pos", "% of windows positive", "pct", "higher", band),
                (f"r{w}_cash", "% of windows beating T-bills", "pct", "higher", band),
                (f"r{w}_first", "% of windows ranked 1st", "pct", "higher", band),
                (f"r{w}_above", "% of windows above group median", "pct", "higher", band)]
        if bench:
            out += [(f"r{w}_beat", f"% of windows beating {bench}", "pct", "higher", band),
                    (f"r{w}_xs_mean", f"Average excess vs {bench} (pts)", "ratio", "higher", band),
                    (f"r{w}_xs_min", f"Worst excess vs {bench} (pts)", "ratio", "higher", band)]
        out += [(f"r{w}_latest", "Latest window", "pct", "higher", band),
                (f"r{w}_n", "Windows", "int", "none", band),
                (f"r{w}_indep", "Non-overlapping windows", "int", "none", band)]
    band = "Monthly returns over the period"
    out += [("p_ann_ret", "Annualised return", "pct", "higher", band),
            ("p_ann_vol", "Annualised volatility", "pct", "lower", band),
            ("p_max_dd", "Max drawdown", "pct", "higher", band),
            ("p_underwater", "Longest drawdown (months below a prior peak)", "int", "lower", band),
            ("p_ulcer", "Ulcer index", "ratio", "lower", band),
            ("p_pos", "% of months positive", "pct", "higher", band),
            ("p_worst", "Worst month", "pct", "higher", band),
            ("p_best", "Best month", "pct", "higher", band),
            ("p_months", "Months", "int", "none", band)]
    band = "Risk-adjusted (monthly, vs 3-month T-bills)"
    out += [("p_sharpe", "Sharpe ratio", "ratio", "higher", band),
            ("p_sortino", "Sortino ratio", "ratio", "higher", band),
            ("p_omega", "Omega ratio", "ratio", "higher", band),
            ("p_calmar", "Calmar ratio", "ratio", "higher", band),
            ("p_martin", "Martin ratio (return over Ulcer index)", "ratio", "higher", band),
            ("p_mrar", "Risk-adjusted return (MRAR, gamma 2)", "pct", "higher", band),
            ("p_psr", "Probability Sharpe > 0 (PSR)", "pct", "higher", band),
            ("p_downdev", "Downside deviation (annualised)", "pct", "lower", band),
            ("p_rf_ann", "T-bill return over the period (annualised)", "pct", "none", band)]
    band = "Tails and shape (monthly returns)"
    out += [("p_skew", "Skewness", "ratio", "higher", band),
            ("p_kurt", "Excess kurtosis", "ratio", "lower", band),
            ("p_var95", "VaR 95%, 1 month (historical)", "pct", "higher", band),
            ("p_cvar95", "CVaR 95%, 1 month (expected shortfall)", "pct", "higher", band),
            ("p_mvar95", "Modified VaR 95% (Cornish-Fisher)", "pct", "higher", band),
            ("p_ac1", "Lag-1 autocorrelation", "ratio", "none", band)]
    if bench:
        band = f"Relative to {bench} (monthly returns)"
        out += [("b_excess", "Excess return, annualised (pts)", "ratio", "higher", band),
                ("b_corr", "Correlation", "ratio", "none", band),
                ("b_beta", "Beta", "ratio", "none", band),
                ("b_alpha", "Alpha (annualised)", "pct", "higher", band),
                ("b_r2", "R-squared", "ratio", "none", band),
                ("b_te", "Tracking error (annualised)", "pct", "none", band),
                ("b_ir", "Information ratio", "ratio", "higher", band),
                ("b_up", "Up capture", "ratio", "higher", band),
                ("b_down", "Down capture", "ratio", "lower", band),
                ("b_capratio", "Capture ratio (up / down)", "ratio", "higher", band),
                ("b_bat", "Batting average (% of months ahead)", "pct", "higher", band),
                ("b_months", "Months compared", "int", "none", band)]
    return out


def analyse(h: Hypo, tickers: dict[str, str | None] | None = None, windows=DEFAULT_WINDOWS,
            period: str = "common", rf: pd.Series | None = None, rf_fixed: float = 0.0, rf_source: str = "",
            bench: str | None = None, only: list[str] | None = None) -> Rolling:
    """Rolling statistics for a parsed export, labelled by ticker where one is assigned. ``bench`` is a fund name
    from the export (see ``compute_rolling`` for ``rf``). ``only``: fund names to focus on - the analysis is then
    recomputed as if just those funds (plus the benchmark) had been uploaded, so ranks, head-to-head and the
    common period cover only them."""
    keep = set(only or []) | ({bench} if bench else set())
    pick = [f for f in h.funds if not only or f.name in keep]
    funds = [FundSeries(f.name, f.file, f.monthly, f.years, f.quarters, (tickers or {}).get(f.name) or None)
             for f in pick]
    r = compute_rolling(funds, windows, period, rf, rf_fixed, rf_source, bench)
    r.log, r.checks = h.log, h.checks
    if only and len(pick) < len(h.funds):
        r.focus = [f.name for f in pick]
        r.notes.insert(0, f"Focused on {len(pick)} of {len(h.funds)} uploaded series - every figure is recomputed "
                          "for just these, as if only they had been uploaded.")
    return r
