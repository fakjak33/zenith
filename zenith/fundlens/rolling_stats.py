"""Statistics FUNDLENS calculates from monthly and rolling returns (none of them are printed by Morningstar).

Every figure here is computed from the monthly total returns in a Morningstar Hypothetical export, a risk-free
series (3-month US Treasury bill, FRED series TB3MS, or a fixed rate the user enters) and, optionally, one of the
uploaded series chosen as the benchmark. Inputs and outputs are in percent unless stated.

Conventions (documented again on the workbook's Rolling Methodology tab, with references):

* Monthly statistics use sample moments (ddof = 1) and are annualised with x12 (means) and sqrt(12) (deviations).
* Risk-free: an annual T-bill yield y (in %) becomes a monthly return (1 + y/100)^(1/12) - 1.
* Excess return = fund return - risk-free return for the same month.
* Period statistics need ``MIN_MONTHS`` months; tail statistics (VaR, CVaR) need ``MIN_TAIL_MONTHS``.
* Rolling windows overlap (a 36-month window moves one month at a time), so consecutive windows share most of their
  months. Rolling-window statistics describe the path the fund took; they are not independent observations and
  no significance test is run on them. 'Non-overlapping windows' reports how much independent evidence there is.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats as sps

MIN_MONTHS = 12            # months needed for any period statistic below
MIN_TAIL_MONTHS = 24       # months needed for 95% VaR / CVaR (fewer than ~1 observation in the tail otherwise)
TAIL = 0.05
Z95 = float(sps.norm.ppf(TAIL))      # -1.6449
MRAR_GAMMA = 2.0                     # Morningstar Risk-Adjusted Return risk-aversion parameter


def _f(v) -> float | None:
    """float, or None for missing / non-finite values."""
    if v is None:
        return None
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


# --------------------------------------------------------------------------- risk-free
def tbill_monthly(points) -> pd.Series:
    """FRED TB3MS observations (``[{'date': 'YYYY-MM-DD', 'value': annual %}]`` or a Series indexed by date) ->
    monthly risk-free return in %, PeriodIndex (M)."""
    if isinstance(points, pd.Series):
        ser = points.astype(float)
        idx = pd.PeriodIndex(pd.to_datetime(ser.index.astype(str)), freq="M")
        ser = pd.Series(ser.values, index=idx)
    else:
        rows = [(p["date"], p["value"]) for p in points or [] if _f(p.get("value")) is not None]
        if not rows:
            return pd.Series(dtype=float)
        ser = pd.Series([v for _, v in rows], index=pd.PeriodIndex(pd.to_datetime([d for d, _ in rows]), freq="M"),
                        dtype=float)
    ser = ser[~ser.index.duplicated(keep="last")].sort_index()
    return ((1.0 + ser / 100.0) ** (1.0 / 12.0) - 1.0) * 100.0


def fixed_monthly(annual_pct: float, idx: pd.PeriodIndex) -> pd.Series:
    return pd.Series(((1.0 + annual_pct / 100.0) ** (1.0 / 12.0) - 1.0) * 100.0, index=idx, dtype=float)


def align_rf(rf: pd.Series | None, idx: pd.PeriodIndex, fixed_annual: float = 0.0) -> tuple[pd.Series, list[str]]:
    """Risk-free monthly % for every month in ``idx``. Months after the last published T-bill value reuse it (FRED
    publishes a month after month-end); months with no rate at all use ``fixed_annual``."""
    notes = []
    if len(idx) == 0:
        return pd.Series(dtype=float), notes
    if rf is None or rf.dropna().empty:
        return fixed_monthly(fixed_annual, idx), notes
    rf = rf.dropna().sort_index()
    out = rf.reindex(idx)
    late = out.index[(out.isna()) & (out.index > rf.index.max())]
    if len(late):
        out.loc[late] = float(rf.iloc[-1])
        notes.append(f"T-bill rate for {len(late)} recent month(s) after {rf.index.max()} not yet published: "
                     f"the last published rate ({rf.index.max()}) is used.")
    if out.isna().any():
        k = int(out.isna().sum())
        out = out.fillna(fixed_monthly(fixed_annual, idx))
        notes.append(f"{k} month(s) had no T-bill rate: a fixed {fixed_annual:.2f}% a year is used for them.")
    return out.astype(float), notes


def annualise(pcts: pd.Series) -> float | None:
    """Geometric annualised return (%) of monthly % returns."""
    s = pd.Series(pcts, dtype=float).dropna()
    if s.empty:
        return None
    return _f(((1 + s / 100.0).prod() ** (12.0 / len(s)) - 1.0) * 100.0)


# --------------------------------------------------------------------------- drawdowns
def drawdown_path(s: pd.Series) -> pd.Series:
    """Drawdown (%) at each month-end from the running peak of growth of 1 (the starting value counts as a peak)."""
    s = s.dropna()
    if s.empty:
        return pd.Series(dtype=float)
    wealth = (1 + s / 100.0).cumprod()
    peak = np.maximum.accumulate(np.concatenate([[1.0], wealth.values]))[1:]
    return pd.Series((wealth.values / peak - 1.0) * 100.0, index=s.index)


def longest_underwater(dd: pd.Series) -> int | None:
    """Most consecutive month-ends below a previous peak (still-open drawdowns count up to the last month)."""
    if dd.empty:
        return None
    best = run = 0
    for v in dd.values:
        run = run + 1 if v < -1e-12 else 0
        best = max(best, run)
    return best


# --------------------------------------------------------------------------- period statistics
def period_stats(s: pd.Series, rf: pd.Series) -> dict[str, float | None]:
    """Risk-adjusted, tail and drawdown statistics from one fund's monthly % returns (``rf`` aligned, monthly %)."""
    s = s.dropna().astype(float)
    n = len(s)
    keys = ("p_sharpe", "p_sortino", "p_omega", "p_calmar", "p_martin", "p_mrar", "p_psr", "p_downdev", "p_rf_ann",
            "p_skew", "p_kurt", "p_var95", "p_cvar95", "p_mvar95", "p_ac1", "p_ulcer", "p_underwater")
    out: dict[str, float | None] = dict.fromkeys(keys)
    if n == 0:
        return out
    f = rf.reindex(s.index).astype(float)
    r, rr = s.values / 100.0, f.values / 100.0
    ex = r - rr
    dd = drawdown_path(s)
    out["p_underwater"] = longest_underwater(dd)
    out["p_rf_ann"] = annualise(f)
    if n < MIN_MONTHS:
        return out
    ann_ret = annualise(s)
    rf_ann = out["p_rf_ann"]
    sd_ex = float(np.std(ex, ddof=1))
    out["p_sharpe"] = _f(ex.mean() / sd_ex * math.sqrt(12)) if sd_ex > 0 else None
    dside = math.sqrt(float(np.mean(np.minimum(ex, 0.0) ** 2)))          # target semideviation, all n months
    out["p_downdev"] = _f(dside * math.sqrt(12) * 100.0)
    out["p_sortino"] = _f(ex.mean() * 12 / (dside * math.sqrt(12))) if dside > 0 else None
    loss = float(np.sum(np.maximum(-ex, 0.0)))
    out["p_omega"] = _f(float(np.sum(np.maximum(ex, 0.0))) / loss) if loss > 0 else None
    mdd = float(dd.min()) if not dd.empty else None
    out["p_calmar"] = _f(ann_ret / abs(mdd)) if mdd is not None and mdd < -1e-9 and ann_ret is not None else None
    ulcer = math.sqrt(float(np.mean(dd.values ** 2)))
    out["p_ulcer"] = _f(ulcer)
    out["p_martin"] = (_f((ann_ret - rf_ann) / ulcer) if ulcer > 1e-9 and ann_ret is not None and rf_ann is not None
                       else None)
    er = (1 + r) / (1 + rr) - 1
    out["p_mrar"] = _f((np.mean((1 + er) ** -MRAR_GAMMA) ** (-12.0 / MRAR_GAMMA) - 1.0) * 100.0)
    sd = float(np.std(r, ddof=1))
    if sd > 1e-9:                                          # flat series: shape statistics are undefined
        g3 = float(sps.skew(r, bias=False))
        g4x = float(sps.kurtosis(r, fisher=True, bias=False))
        out["p_skew"], out["p_kurt"] = _f(g3), _f(g4x)
        z = Z95
        zcf = z + (z ** 2 - 1) * g3 / 6 + (z ** 3 - 3 * z) * g4x / 24 - (2 * z ** 3 - 5 * z) * g3 ** 2 / 36
        out["p_mvar95"] = _f((r.mean() + zcf * sd) * 100.0)
        if sd_ex > 0:
            sr = ex.mean() / sd_ex                                      # monthly, not annualised
            g3e = float(sps.skew(ex, bias=False))
            g4e = float(sps.kurtosis(ex, fisher=False, bias=False))     # raw kurtosis (normal = 3)
            den = 1 - g3e * sr + (g4e - 1) / 4 * sr ** 2
            out["p_psr"] = _f(sps.norm.cdf(sr * math.sqrt(n - 1) / math.sqrt(den)) * 100.0) if den > 0 else None
        out["p_ac1"] = _f(pd.Series(r).autocorr(1))
    if n >= MIN_TAIL_MONTHS:
        q = float(np.quantile(r, TAIL))
        out["p_var95"] = _f(q * 100.0)
        out["p_cvar95"] = _f(float(r[r <= q].mean()) * 100.0)
    return out


def capture(s: pd.Series, b: pd.Series, up: bool) -> float | None:
    """Morningstar-style up / down capture (%): annualised geometric return of the fund over the benchmark's up
    (down) months divided by the benchmark's own over the same months."""
    m = b > 0 if up else b < 0
    k = int(m.sum())
    if k == 0:
        return None
    fa = (1 + s[m] / 100.0).prod() ** (12.0 / k) - 1
    ba = (1 + b[m] / 100.0).prod() ** (12.0 / k) - 1
    return _f(fa / ba * 100.0) if abs(ba) > 1e-12 else None


def relative_stats(s: pd.Series, b: pd.Series, rf: pd.Series) -> dict[str, float | None]:
    """Benchmark-relative statistics over the months both series have."""
    keys = ("b_excess", "b_corr", "b_beta", "b_alpha", "b_r2", "b_te", "b_ir", "b_up", "b_down", "b_capratio", "b_bat",
            "b_months")
    out: dict[str, float | None] = dict.fromkeys(keys)
    both = s.dropna().index.intersection(b.dropna().index)
    n = len(both)
    out["b_months"] = n or None
    if n < MIN_MONTHS:
        return out
    fs, bs = s[both].astype(float), b[both].astype(float)
    f = rf.reindex(both).astype(float)
    r, rb, rr = fs.values / 100.0, bs.values / 100.0, f.values / 100.0
    a_f, a_b = annualise(fs), annualise(bs)
    out["b_excess"] = _f(a_f - a_b) if a_f is not None and a_b is not None else None
    if np.std(r) > 0 and np.std(rb) > 0:
        out["b_corr"] = _f(np.corrcoef(r, rb)[0, 1])
    xf, xb = r - rr, rb - rr
    vb = float(np.var(xb, ddof=1))
    if vb > 0:
        beta = float(np.cov(xf, xb, ddof=1)[0, 1] / vb)
        a_m = xf.mean() - beta * xb.mean()
        out["b_beta"] = _f(beta)
        out["b_alpha"] = _f(((1 + a_m) ** 12 - 1) * 100.0)
        if np.var(xf) > 0:
            out["b_r2"] = _f(np.corrcoef(xf, xb)[0, 1] ** 2 * 100.0)
    act = r - rb
    te = float(np.std(act, ddof=1))
    out["b_te"] = _f(te * math.sqrt(12) * 100.0)
    out["b_ir"] = _f(act.mean() * 12 / (te * math.sqrt(12))) if te > 0 else None
    out["b_up"], out["b_down"] = capture(fs, bs, True), capture(fs, bs, False)
    if out["b_up"] is not None and out["b_down"] is not None and out["b_down"] > 0:   # undefined if it rose in down months
        out["b_capratio"] = _f(out["b_up"] / out["b_down"])
    out["b_bat"] = _f(float(np.mean(r > rb)) * 100.0)
    return out


# --------------------------------------------------------------------------- rolling-window distributions
def window_stats(roll: pd.Series, w: int, months: int, cash: pd.Series | None = None,
                 bench: pd.Series | None = None) -> dict[str, float | None]:
    """Distribution of one fund's rolling w-month returns (``roll``, %, indexed by window end)."""
    r = roll.dropna().astype(float)
    n = len(r)
    p = f"r{w}_"
    out: dict[str, float | None] = {p + k: None for k in ("p5", "p25", "p75", "p95", "width", "es5", "skew", "kurt",
                                                           "cash", "indep", "beat", "xs_mean", "xs_min")}
    out[p + "indep"] = (months // w) if months >= w else None
    if n == 0:
        return out
    q = np.quantile(r.values, [TAIL, 0.25, 0.75, 1 - TAIL])
    out[p + "p5"], out[p + "p25"], out[p + "p75"], out[p + "p95"] = (_f(x) for x in q)
    out[p + "width"] = _f(q[3] - q[0])
    out[p + "es5"] = _f(r[r <= q[0]].mean())
    if n >= 3 and r.std(ddof=1) > 1e-9:
        out[p + "skew"] = _f(sps.skew(r.values, bias=False))
        if n >= 4:
            out[p + "kurt"] = _f(sps.kurtosis(r.values, fisher=True, bias=False))
    if cash is not None:
        c = cash.reindex(r.index)
        m = c.notna()
        if m.any():
            out[p + "cash"] = _f(float((r[m] > c[m]).mean()) * 100.0)
    if bench is not None:
        bb = bench.reindex(r.index)
        m = bb.notna()
        if m.any():
            d = r[m] - bb[m]
            out[p + "beat"] = _f(float((d > 0).mean()) * 100.0)
            out[p + "xs_mean"] = _f(d.mean())
            out[p + "xs_min"] = _f(d.min())
    return out


def head_to_head(roll: pd.DataFrame, min_windows: int = 1) -> pd.DataFrame:
    """% of the windows two funds share in which the row fund's return beat the column fund's."""
    labs = list(roll.columns)
    out = pd.DataFrame(np.nan, index=labs, columns=labs)
    for a in labs:
        for b in labs:
            if a == b:
                continue
            m = roll[a].notna() & roll[b].notna()
            if int(m.sum()) >= min_windows:
                out.at[a, b] = float((roll.loc[m, a] > roll.loc[m, b]).mean() * 100.0)
    return out


def correlation(monthly: pd.DataFrame, min_months: int = MIN_MONTHS) -> pd.DataFrame:
    """Pearson correlation of monthly returns, pairwise over shared months (needs ``min_months``)."""
    if monthly.empty:
        return pd.DataFrame()
    return monthly.astype(float).corr(min_periods=min_months)


# --------------------------------------------------------------------------- chart helpers
def bin_edges(values: np.ndarray, lo_bins: int = 18, hi_bins: int = 48) -> np.ndarray:
    """Shared histogram edges: Freedman-Diaconis width, clamped to a readable number of bins."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return np.array([0.0, 1.0])
    lo, hi = float(v.min()), float(v.max())
    if hi - lo < 1e-9:
        return np.array([lo - 0.5, lo + 0.5])
    iqr = float(np.subtract(*np.percentile(v, [75, 25])))
    width = 2 * iqr / v.size ** (1 / 3) if iqr > 0 else (hi - lo) / lo_bins
    k = int(min(hi_bins, max(lo_bins, math.ceil((hi - lo) / width))))
    return np.linspace(lo, hi, k + 1)


def histogram(values, edges: np.ndarray) -> pd.DataFrame:
    """Share of windows (%) in each bin."""
    v = pd.Series(values, dtype=float).dropna().values
    cnt, _ = np.histogram(v, bins=edges)
    share = cnt / cnt.sum() * 100.0 if cnt.sum() else cnt.astype(float)
    return pd.DataFrame({"lo": edges[:-1], "hi": edges[1:], "share": share, "count": cnt})


def density(values, grid: np.ndarray) -> np.ndarray | None:
    """Gaussian kernel density (Silverman bandwidth) on ``grid``, scaled to % of windows per unit, or None."""
    v = pd.Series(values, dtype=float).dropna().values
    if v.size < 5 or float(np.std(v)) <= 0:
        return None
    try:
        return sps.gaussian_kde(v, bw_method="silverman")(grid) * 100.0
    except (np.linalg.LinAlgError, ValueError):
        return None


# --------------------------------------------------------------------------- documentation (workbook + app)
METHOD: list[tuple[str, str, str]] = [
    ("Inputs", "Monthly total returns from the uploaded Morningstar Hypothetical export(s); nothing else from "
               "Morningstar is used. Every statistic on the rolling tabs is calculated by FUNDLENS (marked ƒ).", ""),
    ("Risk-free rate", "3-month US Treasury bill, FRED series TB3MS (monthly average of the secondary-market rate), "
                       "or a fixed rate you enter. Annual yield y becomes a monthly return (1 + y)^(1/12) - 1. Months "
                       "not yet published reuse the latest rate.", "Board of Governors of the Federal Reserve System, "
                                                                     "via FRED (St. Louis Fed)"),
    ("Rolling window return", "Product of (1 + monthly return) over the window, minus 1. Windows longer than 12 "
                              "months are annualised: (1 + R)^(12 / months) - 1. A window needs every month.", ""),
    ("Percentiles", "5th / 25th / 75th / 95th percentile of the window returns, linear interpolation (same as "
                    "Excel PERCENTILE.INC).", "Hyndman & Fan (1996), definition 7"),
    ("Average of worst 5% of windows", "Mean of the window returns at or below the 5th percentile: the expected "
                                       "shortfall of the rolling distribution.", "Acerbi & Tasche (2002)"),
    ("Tail width", "95th minus 5th percentile, in percentage points: how wide the range of typical outcomes is.", ""),
    ("Skewness / excess kurtosis", "Adjusted Fisher-Pearson skewness and bias-corrected excess kurtosis (Excel SKEW "
                                   "and KURT). Negative skew = a longer left tail; positive excess kurtosis = fatter "
                                   "tails than a normal distribution.", "Joanes & Gill (1998)"),
    ("Overlapping windows", "Consecutive windows share all but one month, so rolling statistics describe the path "
                            "a fund took; they are not independent observations and no significance test is run on "
                            "them. 'Non-overlapping windows' = months / window length shows how much independent "
                            "evidence sits behind them.", "Hansen & Hodrick (1980); Valkanov (2003)"),
    ("% of windows beating T-bills", "Share of windows whose return beat T-bills compounded (and annualised) over "
                                     "the same months.", ""),
    ("% ranked 1st / above group median", "At each window end, compared with the other funds that have a window "
                                          "there (the benchmark is left out).", ""),
    ("Benchmark windows", "% of windows beating the benchmark, and the average and worst difference (fund minus "
                          "benchmark window return, percentage points), over the window ends both share.", ""),
    ("Sharpe ratio", "Mean monthly excess return over T-bills / its standard deviation x sqrt(12).",
     "Sharpe (1966, 1994)"),
    ("Sortino ratio", "Annualised mean excess return / annualised downside deviation, where downside deviation = "
                      "sqrt(mean over all months of min(excess, 0)^2): T-bills are the target.",
     "Sortino & Price (1994)"),
    ("Omega ratio", "Sum of monthly gains above T-bills / sum of shortfalls below them (uses the whole "
                    "distribution, not just mean and variance).", "Keating & Shadwick (2002)"),
    ("Calmar ratio", "Annualised return / |maximum drawdown| over the period analysed.", "Young (1991)"),
    ("Ulcer index / Martin ratio", "Ulcer index = root-mean-square of the monthly drawdowns from the running peak "
                                   "(depth and duration of losses). Martin ratio = (annualised return - T-bill "
                                   "return) / Ulcer index.", "Martin & McCann (1989)"),
    ("Longest drawdown", "Most consecutive month-ends below a previous peak (an open drawdown counts to the last "
                         "month).", ""),
    ("Risk-adjusted return (MRAR)", "Morningstar's expected-utility measure with gamma = 2: "
                                    "[mean((1 + ER)^-2)]^(-6) - 1, ER = monthly return in excess of T-bills "
                                    "(geometric). Calculated by FUNDLENS from the export's monthly returns, so it "
                                    "can differ from Morningstar's published figure (load adjustments, its own "
                                    "T-bill series).", "Morningstar Rating Methodology (2009)"),
    ("Probability Sharpe > 0 (PSR)", "Probability that the true Sharpe ratio is above zero given the sample "
                                     "length, skewness and kurtosis of the excess returns: "
                                     "Phi(SR x sqrt(n-1) / sqrt(1 - skew x SR + (kurt - 1)/4 x SR^2)), SR monthly. "
                                     "Short or fat-tailed records earn less confidence.",
     "Bailey & Lopez de Prado (2012)"),
    ("VaR / CVaR 95%", "Historical 1-month value at risk = 5th percentile of monthly returns; CVaR (expected "
                       "shortfall) = mean of the months at or below it. Shown with 24+ months.",
     "Jorion (2007); Rockafellar & Uryasev (2000)"),
    ("Modified VaR 95%", "Cornish-Fisher VaR: the normal 5% quantile adjusted for skewness and excess kurtosis, "
                         "mean + z_cf x standard deviation.", "Favre & Galeano (2002)"),
    ("Lag-1 autocorrelation", "Correlation of each month's return with the previous month's. Values well above "
                              "~0.2 suggest smoothed or stale pricing (common in illiquid holdings), which "
                              "understates volatility and overstates the Sharpe ratio.",
     "Getmansky, Lo & Makarov (2004); Lo (2002)"),
    ("Correlation / beta / alpha / R-squared", "Correlation of monthly total returns. Beta, alpha and R-squared "
                                               "from a regression of the fund's excess returns on the benchmark's; "
                                               "alpha annualised as (1 + monthly alpha)^12 - 1.", "Jensen (1968)"),
    ("Tracking error / information ratio", "Tracking error = standard deviation of monthly (fund - benchmark) "
                                           "returns x sqrt(12); information ratio = annualised mean difference / "
                                           "tracking error.", "Grinold & Kahn (2000)"),
    ("Up / down capture", "Annualised geometric return of the fund over the benchmark's up (down) months divided "
                          "by the benchmark's own over the same months, x 100. Capture ratio = up / down (blank if "
                          "the fund rose in down months).", "Morningstar methodology"),
    ("Batting average", "% of months the fund's return beat the benchmark's.", ""),
    ("Head-to-head", "For each pair of funds, % of the window ends both share at which the row fund's window "
                     "return was higher.", ""),
    ("Histograms and curves", "Bins: Freedman-Diaconis width on all funds' windows together (18-48 bins), so bars "
                              "are comparable across funds; heights = % of that fund's windows. Curves: Gaussian "
                              "kernel density, Silverman bandwidth.", "Freedman & Diaconis (1981); Silverman (1986)"),
    ("Sample size", f"Period statistics need {MIN_MONTHS}+ months; VaR and CVaR need {MIN_TAIL_MONTHS}+. Fewer "
                    "months leave the cell blank rather than show a fragile number.", ""),
]
