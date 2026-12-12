"""Rolling returns from Morningstar Hypothetical exports (synthetic fixtures only - real exports are licensed)."""
import math

import pandas as pd
import pytest

from zenith.fundlens.demo import hypo_funds, hypo_spreadsheetml, hypo_workbook
from zenith.fundlens.rolling import (FundSeries, compound, compute_rolling, load_hypo, match_tickers, max_drawdown,
                                     rolling_window, stat_rows)


@pytest.fixture
def hypo_xls(tmp_path):
    p = tmp_path / "Hypo_Export.xls"                   # SpreadsheetML saved as .xls, like Morningstar
    p.write_bytes(hypo_spreadsheetml())
    return p


def test_parses_names_months_and_morningstar_figures(hypo_xls):
    h = load_hypo([hypo_xls])
    assert [f.name for f in h.funds] == [n for n, _, _ in hypo_funds()]
    core = h.funds[0]
    assert len(core.monthly) == 95 and str(core.monthly.index.min()) == "2019-01"
    assert core.years and core.quarters
    assert core.monthly.iloc[0] == hypo_funds()[0][2][0]


def test_xlsx_and_xls_give_identical_series(tmp_path, hypo_xls):
    p = tmp_path / "h.xlsx"
    hypo_workbook().save(p)
    a, b = load_hypo([p]), load_hypo([hypo_xls])
    for x, y in zip(a.funds, b.funds):
        pd.testing.assert_series_equal(x.monthly, y.monthly)


def test_compounding_reproduces_morningstar_years_and_quarters(hypo_xls):
    h = load_hypo([hypo_xls])
    assert h.checks["ok"].all() and h.checks["max_diff_pts"].max() < 1e-9
    assert not [e for e in h.log.sorted() if e.severity == "error"]


def test_corrupted_value_is_flagged(tmp_path):
    funds = hypo_funds()
    name, start, rets = funds[1]
    wb = hypo_workbook([(name, start, rets)])
    ws = wb.active
    ws.cell(10, 2).value = ws.cell(10, 2).value + 0.5        # one month edited after export
    p = tmp_path / "bad.xlsx"
    wb.save(p)
    h = load_hypo([p])
    assert h.checks["ok"].tolist() == [False]
    assert any(e.severity == "error" and "differ from Morningstar" in e.message for e in h.log.sorted())


def test_rolling_window_matches_hand_calculation():
    idx = pd.period_range("2020-01", periods=14, freq="M")
    s = pd.Series([1.0, -2.0, 0.5, 3.0, 0.0, 1.2, -0.7, 2.2, 0.4, -1.1, 0.9, 1.5, 2.0, -0.3], index=idx)
    r12 = rolling_window(s, 12)
    assert len(r12) == 3 and str(r12.index[0]) == "2020-12"
    assert r12.iloc[0] == pytest.approx(compound(s.iloc[:12]))
    assert r12.iloc[-1] == pytest.approx(compound(s.iloc[2:14]))
    r13 = rolling_window(s, 13)                          # > 12 months: annualised
    assert r13.iloc[0] == pytest.approx(((1 + compound(s.iloc[:13]) / 100) ** (12 / 13) - 1) * 100)


def test_windows_do_not_span_a_gap():
    gap = pd.Period("2020-06", "M")
    s = pd.Series(1.0, index=pd.period_range("2020-01", periods=30, freq="M")).drop(gap)
    r = rolling_window(s, 12)
    assert len(r) and all(not (p - 11 <= gap <= p) for p in r.index)


def test_common_period_and_short_histories(hypo_xls):
    h = load_hypo([hypo_xls])
    r = compute_rolling(h.funds, windows=(12, 36, 60))
    assert str(r.start) == "2023-02" and r.period == "common"
    assert (r.monthly.notna().sum() == len(r.monthly)).all()          # every fund has every month
    assert r.stats.loc["r60_n"].isna().all()                          # 46 common months < 60
    assert any("60-month windows need 60 months" in n for n in r.notes)
    own = compute_rolling(h.funds, windows=(60,), period="own")
    assert own.stats.loc["r60_n", h.funds[0].name] == 95 - 59
    assert pd.isna(own.stats.loc["r60_n", h.funds[2].name])


def test_period_stats(hypo_xls):
    h = load_hypo([hypo_xls])
    r = compute_rolling(h.funds, windows=(12,))
    k = h.funds[2].name
    s = r.monthly[k]
    assert r.stats.at["p_ann_ret", k] == pytest.approx(((1 + s / 100).prod() ** (12 / len(s)) - 1) * 100)
    assert r.stats.at["p_ann_vol", k] == pytest.approx(s.std(ddof=1) * math.sqrt(12))
    assert r.stats.at["p_worst", k] == s.min()
    assert max_drawdown(pd.Series([10.0, -50.0, 20.0])) == pytest.approx(-50.0)
    assert r.stats.loc["r12_first"].sum() == pytest.approx(100.0)     # exactly one leader per window
    assert {row[0] for row in stat_rows((12,))} <= set(r.stats.index)


def test_ticker_matching():
    h_names = pd.Series({"SCBIX": "Synthetic Core Bond I", "SIFYX": "Synthetic  Income Fund-Y", "ZZZ": None})
    fs = [FundSeries(n, "f", pd.Series(dtype=float)) for n in
          ("Synthetic Core Bond I", "Synthetic Income Fund Y", "Unknown Fund", "SCBIX")]
    assert match_tickers(fs, h_names) == {"Synthetic Core Bond I": "SCBIX", "Synthetic Income Fund Y": "SIFYX",
                                          "Unknown Fund": None, "SCBIX": "SCBIX"}


def test_duplicate_fund_across_files_is_merged(tmp_path, hypo_xls):
    p2 = tmp_path / "again.xls"
    p2.write_bytes(hypo_spreadsheetml(hypo_funds()[:1]))
    h = load_hypo([hypo_xls, p2])
    assert len(h.funds) == 3
    assert any("more than one file" in e.message for e in h.log.sorted())


def test_plain_date_grid(tmp_path):
    p = tmp_path / "grid.csv"
    p.write_text("Date,AAA,BBB\n2024-01-31,1.0,0.5\n2024-02-29,-0.5,0.25\n2024-03-31,2.0,\n", encoding="utf-8")
    h = load_hypo([p])
    assert [f.name for f in h.funds] == ["AAA", "BBB"] and len(h.funds[0].monthly) == 3


def test_workbook_tabs(tmp_path, hypo_xls):
    import openpyxl
    from zenith.fundlens.demo import write_transposed
    from zenith.fundlens.engine import run
    from zenith.fundlens.render_xlsx import write_shortlist_workbook, write_workbook
    from zenith.fundlens.rolling import analyse

    c = run([write_transposed(tmp_path / "x.xlsx", n=8)])[0]
    h = load_hypo([hypo_xls])
    r = analyse(h, {h.funds[0].name: "AAA"}, windows=(12, 36))
    wb = openpyxl.load_workbook(write_workbook(c, tmp_path / "full", rolling=r))
    assert {"Rolling Returns", "Rolling Series", "Monthly Returns (input)"} <= set(wb.sheetnames)
    ws = wb["Rolling Returns"]
    hdr = next(i for i in range(1, 6) if ws.cell(i, 2).value == "Ticker")
    assert [ws.cell(hdr, k).value for k in range(3, 6)] == ["AAA", h.funds[1].name, h.funds[2].name]
    labels = [ws.cell(i, 2).value for i in range(hdr + 1, ws.max_row + 1)]
    avg = hdr + 1 + labels.index("Average ƒ")                         # calculated by FundLens -> marked
    assert ws.cell(avg, 3).value == pytest.approx(r.stats.at["r12_mean", "AAA"])
    mr = wb["Monthly Returns (input)"]
    assert mr.cell(3, 1).value == "2023-02" and mr.cell(3, 2).value == pytest.approx(r.monthly.iloc[0, 0])
    assert "Rolling returns" in [wb["Methodology"].cell(i, 1).value for i in range(1, 40)]
    slim = openpyxl.load_workbook(write_shortlist_workbook(c, tmp_path / "slim", [{"name": "x", "tickers": ["AAA"]}],
                                                           rolling=r))
    assert "Rolling Returns" in slim.sheetnames
    assert {"Rolling Comparison", "Rolling Methodology"} <= set(wb.sheetnames)
