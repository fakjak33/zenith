"""Rolling returns end to end for ETF, mutual-fund and mixed Hypothetical exports (synthetic data only):
parse -> statistics -> every chart -> every workbook -> the Streamlit tab, with no errors anywhere."""
import math

import openpyxl
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from zenith.fundlens import view_rolling_charts as ch
from zenith.fundlens.demo import hypo_etf_funds, hypo_mf_funds, hypo_spreadsheetml, hypo_workbook, write_transposed
from zenith.fundlens.engine import run
from zenith.fundlens.render_xlsx import CALC_MARK, write_rolling_workbook, write_shortlist_workbook, write_workbook
from zenith.fundlens.rolling import analyse, load_hypo, match_tickers, stat_rows
from zenith.fundlens.rolling_stats import tbill_monthly
from zenith.fundlens.view import TABS

from .conftest import SYNTH_TBILL

SETS = {"etf": [("Hypo_ETF.xls", hypo_etf_funds)], "mf": [("Hypo_MF.xls", hypo_mf_funds)],
        "mixed": [("Hypo_ETF.xls", hypo_etf_funds), ("Hypo_MF.xls", hypo_mf_funds)]}
BENCH = "Synthetic Total Market Index ETF (Market Return)"


def _files(kind: str) -> tuple:
    return tuple((n, hypo_spreadsheetml(f())) for n, f in SETS[kind])


def _paths(kind, tmp_path):
    out = []
    for n, b in _files(kind):
        p = tmp_path / n
        p.write_bytes(b)
        out.append(p)
    return out


def _bench(kind):
    return BENCH if kind != "mf" else "Synthetic Growth Fund Inst (NAV Return)"


@pytest.mark.parametrize("kind", list(SETS))
@pytest.mark.parametrize("period", ["common", "own"])
@pytest.mark.parametrize("with_bench", [False, True])
def test_statistics_charts_and_workbooks(kind, period, with_bench, tmp_path):
    h = load_hypo(_paths(kind, tmp_path))
    assert not [e for e in h.log.sorted() if e.severity == "error"]
    assert h.checks["ok"].all()
    windows = (12, 24, 36, 60, 120)
    r = analyse(h, windows=windows, period=period, rf=tbill_monthly(SYNTH_TBILL), rf_source="test T-bill",
                bench=_bench(kind) if with_bench else None)
    assert (r.bench is not None) == with_bench
    # every listed statistic exists and is a finite number or blank
    for key, *_ in stat_rows(r.windows, r.bench):
        for v in r.stats.loc[key]:
            assert v is None or pd.isna(v) or math.isfinite(float(v)), key
    assert all(" (Market Return)" not in k and " (NAV Return)" not in k for k in r.labels)
    # every chart builds into a valid Vega-Lite spec
    for w in r.windows:
        for how in ch.ORDERS:
            for c in (ch.ridgeline(r, w, how), ch.ladder(r, w, how)):
                assert c is None or c.to_dict()
        assert ch.overlay(r, w, r.labels[:4]) is None or ch.overlay(r, w, r.labels[:4]).to_dict()
        for order, top in (("input", 0), ("score", 0), ("score", 3), ("input", 5)):
            assert ch.h2h_chart(r, w, order, top) is None or ch.h2h_chart(r, w, order, top).to_dict()
        for mode in ("blocks", "monthly"):
            for color in ("fund", "return"):
                q = ch.quilt_parts(r, w, mode, "calendar", color, r.peers[0])
                assert q is None or (q[0].to_dict() and q[1].to_dict())
            assert ch.scoreboard_chart(r, w, mode) is None or ch.scoreboard_chart(r, w, mode).to_dict()
        assert ch.path_chart(r, w, "path") is None or ch.path_chart(r, w, "path").to_dict()
    assert ch.grid(r, r.labels).to_dict() and ch.correlation_chart(r).to_dict()
    assert ch.path_chart(r, None, "drawdown").to_dict()
    # rolling-only workbook
    wb = openpyxl.load_workbook(write_rolling_workbook(r, tmp_path / "roll"))
    assert {"Rolling Returns", "Rolling Series", "Monthly Returns (input)", "Rolling Comparison", "Rolling Rankings",
            "Rolling Methodology", "Data Quality"} == set(wb.sheetnames)
    labels = [wb["Rolling Returns"].cell(i, 2).value for i in range(1, wb["Rolling Returns"].max_row + 1)]
    assert f"Sharpe ratio {CALC_MARK}" in labels
    assert (f"Beta {CALC_MARK}" in labels) == with_bench


def test_full_workbooks_carry_the_new_rolling_tabs(tmp_path):
    c = run([write_transposed(tmp_path / "x.xlsx", n=8)])[0]
    r = analyse(load_hypo(_paths("mixed", tmp_path)), windows=(12, 36), rf=tbill_monthly(SYNTH_TBILL), bench=BENCH)
    for path in (write_workbook(c, tmp_path / "full", rolling=r),
                 write_shortlist_workbook(c, tmp_path / "slim", [{"name": "x", "tickers": ["AAA"]}], rolling=r)):
        names = openpyxl.load_workbook(path).sheetnames
        assert {"Rolling Returns", "Rolling Comparison", "Rolling Methodology"} <= set(names)


def test_market_and_nav_names_match_tickers():
    from zenith.fundlens.rolling import FundSeries
    comp = pd.Series({"STMX": "Synthetic Total Market Index ETF", "SGFIX": "Synthetic Growth Fund Inst"})
    fs = [FundSeries(n, "f", pd.Series(dtype=float)) for n in (BENCH, "Synthetic Growth Fund Inst (NAV Return)")]
    assert list(match_tickers(fs, comp).values()) == ["STMX", "SGFIX"]


def test_xlsx_export_parses_like_xls(tmp_path):
    p = tmp_path / "etf.xlsx"
    hypo_workbook(hypo_etf_funds()).save(p)
    a, b = load_hypo([p]), load_hypo(_paths("etf", tmp_path))
    assert [f.name for f in a.funds] == [f.name for f in b.funds]


# --------------------------------------------------------------------------- the Streamlit tab
def _rolling_app(files, demo: bool = True, extra: str = "") -> AppTest:
    at = AppTest.from_string("\n".join(["from zenith.fundlens import demo, view",
                                        "view.demo_files = lambda: demo.demo_files(n=8)", extra, "view.render()"]),
                             default_timeout=240)
    at.session_state["fl_tab"] = TABS[4]
    at.session_state["fl_demo"] = demo
    at.session_state["fl_roll_files"] = files
    return at


def _clean(at):
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]


@pytest.mark.parametrize("kind", list(SETS))
def test_tab_renders_every_view_without_errors(kind):
    at = _rolling_app(_files(kind))
    at.session_state["fl_roll_bench"] = _bench(kind)
    at.session_state["fl_roll_b"] = _bench(kind)
    at.run()
    _clean(at)
    assert any("Accuracy check passed" in s.value for s in at.success)
    stats = next(df.value for df in at.dataframe if {"Group", "Metric"} <= set(df.value.columns))
    assert f"Beta {CALC_MARK}" in list(stats["Metric"])                      # benchmark group shown
    assert any("Benchmark: " in c.value for c in at.caption)
    for view_ in ("Overlay", "Grid", "Ridgeline"):
        at.session_state["fl_roll_dv"] = view_
        at.run()
        _clean(at)
    at.session_state["fl_roll_path"] = "drawdown"
    at.session_state["fl_roll_do"] = "std"
    at.session_state["fl_roll_ro"] = "width"
    at.session_state["fl_roll_ho"] = "input"
    at.session_state["fl_roll_ht"] = 5
    at.session_state["fl_roll_rm"] = "monthly"
    at.session_state["fl_roll_rc"] = "return"
    at.run()
    _clean(at)
    assert any("Rankings through time" in m.value for m in at.markdown)
    if kind == "mixed":
        assert any("Return bases differ" in c.value for c in at.caption)


def test_fixed_rate_and_fred_failure_fall_back_quietly():
    at = _rolling_app(_files("etf"), extra="from zenith.fundlens import view_rolling\n"
                                           "def _boom():\n    raise OSError('offline')\n"
                                           "view_rolling._fred_tbill = _boom")
    at.session_state["fl_roll_rfx"] = at.session_state["fl_roll_rf_fixed"] = 1.5
    at.run()
    _clean(at)
    assert any("could not be fetched from FRED" in w.value for w in at.warning)
    assert any("fixed 1.50% a year" in c.value for c in at.caption)
    at.radio(key="fl_roll_rfm").set_value("fixed").run()
    _clean(at)
    assert not any("FRED" in w.value for w in at.warning)


def test_rolling_works_without_a_comparison_export():
    at = _rolling_app(_files("mixed"), demo=False)
    at.run()
    _clean(at)
    assert any("Rolling returns work on their own" in i.value for i in at.info)
    assert any(df.value.shape[0] > 50 for df in at.dataframe if {"Group", "Metric"} <= set(df.value.columns))
    assert [b for b in at.get("download_button")]
