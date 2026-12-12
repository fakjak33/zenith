"""FUNDLENS rolling statistics: each figure re-derived independently (plain loops, textbook formulas)."""
import math
import random
import statistics as stx

import numpy as np
import pandas as pd
import pytest

from zenith.fundlens.demo import hypo_funds, hypo_spreadsheetml
from zenith.fundlens.rolling import FundSeries, compute_rolling, load_hypo, rolling_window, stat_rows
from zenith.fundlens.rolling_stats import (align_rf, bin_edges, capture, correlation, density, drawdown_path,
                                           fixed_monthly, head_to_head, histogram, longest_underwater,
                                           period_stats, relative_stats, tbill_monthly, window_stats)


def _series(vals, start="2015-01"):
    return pd.Series(vals, index=pd.period_range(start, periods=len(vals), freq="M"), dtype=float)


@pytest.fixture
def bench():
    rng = random.Random(9)
    return _series([round(rng.gauss(0.6, 4.0), 4) for _ in range(60)])


@pytest.fixture
def fund(bench):
    rng = random.Random(3)
    return _series([round(0.15 + 0.8 * b + rng.gauss(0, 1.5), 4) for b in bench])     # beta ~0.8 to the bench


@pytest.fixture
def rf(fund):
    return fixed_monthly(3.0, fund.index)


# --------------------------------------------------------------------------- risk-free
def test_tbill_conversion_and_alignment():
    rf = tbill_monthly([{"date": "2024-01-01", "value": 5.0}, {"date": "2024-02-01", "value": 4.8}])
    assert rf.index[0] == pd.Period("2024-01", "M")
    assert rf.iloc[0] == pytest.approx((1.05 ** (1 / 12) - 1) * 100)
    idx = pd.period_range("2023-12", "2024-04", freq="M")
    out, notes = align_rf(rf, idx, fixed_annual=2.0)
    assert out[pd.Period("2024-04", "M")] == pytest.approx(rf.iloc[-1])           # not yet published -> last rate
    assert out[pd.Period("2023-12", "M")] == pytest.approx((1.02 ** (1 / 12) - 1) * 100)   # no rate -> fixed
    assert len(notes) == 2
    fixed, n2 = align_rf(None, idx, 0.0)
    assert (fixed == 0).all() and not n2


# --------------------------------------------------------------------------- period statistics
def test_sharpe_sortino_omega_by_hand(fund, rf):
    st = period_stats(fund, rf)
    ex = [(a - b) / 100 for a, b in zip(fund, rf)]
    n = len(ex)
    mean = sum(ex) / n
    sd = math.sqrt(sum((x - mean) ** 2 for x in ex) / (n - 1))
    assert st["p_sharpe"] == pytest.approx(mean / sd * math.sqrt(12))
    dd = math.sqrt(sum(min(x, 0) ** 2 for x in ex) / n)
    assert st["p_downdev"] == pytest.approx(dd * math.sqrt(12) * 100)
    assert st["p_sortino"] == pytest.approx(mean * 12 / (dd * math.sqrt(12)))
    assert st["p_omega"] == pytest.approx(sum(x for x in ex if x > 0) / -sum(x for x in ex if x < 0))


def test_drawdown_family(fund, rf):
    st = period_stats(fund, rf)
    w, peak, dds = 1.0, 1.0, []
    for x in fund:
        w *= 1 + x / 100
        peak = max(peak, w)
        dds.append((w / peak - 1) * 100)
    assert list(drawdown_path(fund)) == pytest.approx(dds)
    assert st["p_ulcer"] == pytest.approx(math.sqrt(sum(d * d for d in dds) / len(dds)))
    ann = (math.prod(1 + x / 100 for x in fund) ** (12 / len(fund)) - 1) * 100
    assert st["p_calmar"] == pytest.approx(ann / abs(min(dds)))
    rf_ann = (math.prod(1 + x / 100 for x in rf) ** (12 / len(rf)) - 1) * 100
    assert st["p_martin"] == pytest.approx((ann - rf_ann) / st["p_ulcer"])
    assert longest_underwater(drawdown_path(_series([5, -1, -1, 1, -2, 1, 10]))) == 5     # below the first peak until the +10
    assert longest_underwater(drawdown_path(_series([1, 2, 3]))) == 0


def test_mrar_matches_morningstar_formula(fund, rf):
    st = period_stats(fund, rf)
    er = [(1 + a / 100) / (1 + b / 100) - 1 for a, b in zip(fund, rf)]
    want = (sum((1 + x) ** -2 for x in er) / len(er)) ** (-12 / 2) - 1
    assert st["p_mrar"] == pytest.approx(want * 100)
    # MRAR is below the geometric excess return whenever returns vary (it penalises volatility)
    geo = (math.prod(1 + x for x in er) ** (12 / len(er)) - 1) * 100
    assert st["p_mrar"] < geo


def test_moments_tails_and_psr(fund, rf):
    st = period_stats(fund, rf)
    r = [x / 100 for x in fund]
    n, m = len(r), sum(r) / len(r)
    m2 = sum((x - m) ** 2 for x in r) / n
    m3 = sum((x - m) ** 3 for x in r) / n
    m4 = sum((x - m) ** 4 for x in r) / n
    g1 = m3 / m2 ** 1.5
    G1 = g1 * math.sqrt(n * (n - 1)) / (n - 2)                                    # adjusted Fisher-Pearson
    G2 = (n - 1) / ((n - 2) * (n - 3)) * ((n + 1) * (m4 / m2 ** 2 - 3) + 6)       # bias-corrected excess kurtosis
    assert st["p_skew"] == pytest.approx(G1) and st["p_kurt"] == pytest.approx(G2)
    s = sorted(r)
    h = (n - 1) * 0.05
    q = s[int(h)] + (h - int(h)) * (s[int(h) + 1] - s[int(h)])                   # linear-interpolated 5th pctile
    assert st["p_var95"] == pytest.approx(q * 100)
    assert st["p_cvar95"] == pytest.approx(stx.mean([x for x in r if x <= q]) * 100)
    z = -1.6448536269514722
    zc = z + (z * z - 1) * G1 / 6 + (z ** 3 - 3 * z) * G2 / 24 - (2 * z ** 3 - 5 * z) * G1 ** 2 / 36
    assert st["p_mvar95"] == pytest.approx((m + zc * stx.stdev(r)) * 100)
    assert -100 < st["p_cvar95"] <= st["p_var95"] < 0
    assert 0 <= st["p_psr"] <= 100
    assert st["p_ac1"] == pytest.approx(np.corrcoef(r[:-1], r[1:])[0, 1], abs=0.02)


def test_short_or_flat_series_give_blanks_not_errors(rf):
    short = period_stats(_series([1.0] * 8), rf)
    assert short["p_sharpe"] is None and short["p_underwater"] == 0
    flat = period_stats(_series([0.25] * 30), fixed_monthly(3.0, _series([0] * 30).index))
    assert flat["p_skew"] is None and flat["p_psr"] is None
    up_only = period_stats(_series([2.0, 1.0] * 15), fixed_monthly(0.0, _series([0] * 30).index))
    assert up_only["p_sortino"] is None and up_only["p_calmar"] is None and up_only["p_omega"] is None
    assert all(v is None or math.isfinite(v) for v in up_only.values())
    assert all(v is None for k, v in period_stats(pd.Series(dtype=float), rf).items())


# --------------------------------------------------------------------------- benchmark-relative
def test_relative_statistics_by_hand(fund, bench, rf):
    st = relative_stats(fund, bench, rf)
    r, b, f = (np.array(x) / 100 for x in (fund, bench, rf))
    xf, xb = r - f, b - f
    beta = sum((p - xf.mean()) * (q - xb.mean()) for p, q in zip(xf, xb)) / sum((q - xb.mean()) ** 2 for q in xb)
    assert st["b_beta"] == pytest.approx(beta)
    assert st["b_alpha"] == pytest.approx(((1 + xf.mean() - beta * xb.mean()) ** 12 - 1) * 100)
    act = r - b
    te = stx.stdev(act) * math.sqrt(12)
    assert st["b_te"] == pytest.approx(te * 100)
    assert st["b_ir"] == pytest.approx(act.mean() * 12 / te)
    assert st["b_bat"] == pytest.approx(sum(p > q for p, q in zip(r, b)) / len(r) * 100)
    up = [(p, q) for p, q in zip(r, b) if q > 0]
    fu = math.prod(1 + p for p, _ in up) ** (12 / len(up)) - 1
    bu = math.prod(1 + q for _, q in up) ** (12 / len(up)) - 1
    assert st["b_up"] == pytest.approx(fu / bu * 100)
    assert st["b_capratio"] == pytest.approx(st["b_up"] / st["b_down"])
    assert 0 <= st["b_r2"] <= 100 and 0.5 < st["b_corr"] <= 1 and 0.5 < st["b_beta"] < 1.1
    same = relative_stats(bench, bench, rf)
    assert same["b_beta"] == pytest.approx(1) and same["b_up"] == pytest.approx(100) and same["b_te"] == 0
    assert same["b_ir"] is None and same["b_corr"] == pytest.approx(1)


def test_capture_needs_down_months():
    s = _series([1.0, 2.0, 3.0])
    assert capture(s, s, up=False) is None


# --------------------------------------------------------------------------- rolling distributions
def test_window_stats(fund, bench, rf):
    w = 12
    roll, broll, cash = rolling_window(fund, w), rolling_window(bench, w), rolling_window(rf, w)
    st = window_stats(roll, w, len(fund), cash, broll)
    v = sorted(roll)
    assert st["r12_p5"] == pytest.approx(np.percentile(v, 5)) and st["r12_p95"] == pytest.approx(np.percentile(v, 95))
    assert st["r12_width"] == pytest.approx(st["r12_p95"] - st["r12_p5"])
    assert st["r12_es5"] == pytest.approx(stx.mean([x for x in v if x <= st["r12_p5"]]))
    assert st["r12_beat"] == pytest.approx(sum(a > b for a, b in zip(roll, broll)) / len(roll) * 100)
    assert st["r12_xs_min"] == pytest.approx(min(a - b for a, b in zip(roll, broll)))
    assert st["r12_cash"] == pytest.approx(sum(a > c for a, c in zip(roll, cash)) / len(roll) * 100)
    assert st["r12_indep"] == 5
    empty = window_stats(pd.Series(dtype=float), 60, 46)
    assert empty["r60_indep"] is None and empty["r60_p5"] is None


def test_head_to_head_and_correlation(fund, bench):
    roll = pd.DataFrame({"A": rolling_window(fund, 12), "B": rolling_window(bench, 12)})
    h = head_to_head(roll)
    assert h.at["A", "B"] + h.at["B", "A"] == pytest.approx(100)
    assert pd.isna(h.at["A", "A"])
    c = correlation(pd.DataFrame({"A": fund, "B": bench}))
    assert c.at["A", "B"] == pytest.approx(np.corrcoef(fund, bench)[0, 1])
    assert correlation(pd.DataFrame({"A": fund[:6], "B": bench[:6]})).isna().all().all()     # < 12 months


def test_chart_helpers_are_robust():
    edges = bin_edges(np.array([1.0, 2.0, 2.5, 3.0, 8.0]))
    hist = histogram([1.0, 2.0, 2.5, 3.0, 8.0], edges)
    assert hist["share"].sum() == pytest.approx(100) and hist["count"].sum() == 5
    assert len(bin_edges(np.array([4.0, 4.0]))) == 2                 # constant series -> one bin, no crash
    assert density([1.0, 1.0, 1.0, 1.0, 1.0], np.linspace(0, 2, 5)) is None
    grid = np.linspace(-20, 20, 801)
    d = density(list(np.random.default_rng(1).normal(0, 3, 200)), grid)
    assert np.trapezoid(d, grid) == pytest.approx(100, rel=0.01)    # integrates to 100% of windows


# --------------------------------------------------------------------------- whole analysis
def test_benchmark_is_left_out_of_peer_rankings(tmp_path):
    p = tmp_path / "h.xls"
    p.write_bytes(hypo_spreadsheetml())
    h = load_hypo([p])
    base = compute_rolling(h.funds, windows=(12,))
    names = [f.name for f in h.funds]
    r = compute_rolling(h.funds, windows=(12,), rf=fixed_monthly(2.0, base.monthly.index), bench=names[0])
    assert r.bench == names[0] and r.peers == names[1:]
    assert r.stats.at["r12_first", names[0]] is None or pd.isna(r.stats.at["r12_first", names[0]])
    assert r.stats.loc["r12_first", names[1:]].sum() == pytest.approx(100)
    assert pd.isna(r.stats.at["b_beta", names[0]]) and pd.notna(r.stats.at["b_beta", names[1]])
    keys = {k for k, *_ in stat_rows((12,), bench=names[0])}
    assert keys <= set(r.stats.index)
    # values that existed before this feature are unchanged by adding a benchmark and a risk-free rate
    for k in ("r12_mean", "r12_median", "r12_min", "r12_max", "r12_pos", "r12_std", "p_ann_ret", "p_max_dd"):
        pd.testing.assert_series_equal(r.stats.loc[k].astype(float), base.stats.loc[k].astype(float))
    assert set(r.h2h[12].columns) == set(names) and r.corr.shape == (3, 3)
    assert r.drawdown.shape[1] == 3 and (r.drawdown.fillna(0) <= 1e-12).all().all()


def test_single_fund_analysis_has_no_errors(tmp_path):
    p = tmp_path / "one.xls"
    p.write_bytes(hypo_spreadsheetml(hypo_funds()[:1]))
    r = compute_rolling(load_hypo([p]).funds, windows=(12, 36, 60))
    assert r.h2h[12].empty and r.stats.loc["r12_first"].isna().all()
    assert r.stats.at["p_sharpe", r.labels[0]] is not None
