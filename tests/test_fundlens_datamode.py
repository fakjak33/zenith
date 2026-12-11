"""Unescaped '&' in Morningstar SpreadsheetML exports, and the 'Data only - no scoring' mode (synthetic data only)."""
import io

import openpyxl
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from zenith.fundlens.datamode import (DATA_ONLY, EXCLUDED_FAMILIES, FAMILY_ORDER, data_columns, family_of,
                                      neutral_profile)
from zenith.fundlens.demo import demo_files, hypo_funds, hypo_spreadsheetml
from zenith.fundlens.engine import run
from zenith.fundlens.ingest import UnreadableFile, load_dataset
from zenith.fundlens.profile import load_profile
from zenith.fundlens.quality import QualityLog
from zenith.fundlens.render_xlsx import NEUTRAL, PALETTES, _interp, data_output_name, write_data_workbook
from zenith.fundlens.rolling import load_hypo, match_tickers
from zenith.fundlens.view import TABS

NS = 'xmlns="urn:schemas-microsoft-com:office:spreadsheet" xmlns:ss="urn:schemas-microsoft-com:office:spreadsheet"'


def _sml(rows: list[list]) -> bytes:
    """Excel-2003 XML exactly as Morningstar writes it: cell text NOT escaped (so 'S&P' stays a bare '&')."""
    cell = lambda v: (f'<Cell><Data ss:Type="Number">{v}</Data></Cell>' if isinstance(v, (int, float)) else
                      f'<Cell><Data ss:Type="String">{v}</Data></Cell>')
    body = "".join("<Row>" + "".join(cell(v) for v in r) + "</Row>" for r in rows)
    return (f'<?xml version="1.0"?>\n<Workbook {NS}><Worksheet ss:Name="Sheet1"><Table>{body}</Table>'
            "</Worksheet></Workbook>").encode("utf-8")


# --------------------------------------------------------------------------- bare '&' in exports
def test_main_export_with_bare_ampersand_loads(tmp_path):
    p = tmp_path / "export.xls"
    p.write_bytes(_sml([["Name", "Ticker", "Tot Ret 12 Mo"],
                        ["Invesco S&P 500® Pure Value ETF", "RPV", 12.5],
                        ["Fund B & Co", "BBBX", 9.0], ["Fund C &amp; Sons", "CCCX", 7.0]]))
    ds = load_dataset([p], QualityLog())
    assert ds.df.loc["RPV", "name"] == "Invesco S&P 500® Pure Value ETF"
    assert ds.df.loc["BBBX", "name"] == "Fund B & Co"
    assert ds.df.loc["CCCX", "name"] == "Fund C & Sons"            # a proper entity is left as it is
    assert p.read_bytes().count(b"S&P") == 1                        # the file itself is never rewritten


def test_truly_broken_xml_gives_a_readable_error(tmp_path):
    p = tmp_path / "broken.xls"
    p.write_bytes(f'<?xml version="1.0"?>\n<Workbook {NS}><Worksheet><Table><Row><Cell>'.encode())
    with pytest.raises(UnreadableFile, match="broken.xls could not be read.*line"):
        load_dataset([p], QualityLog())


def test_hypothetical_export_with_bare_ampersand_and_return_basis_suffix(tmp_path):
    funds = hypo_funds()
    names = ["Invesco S&P 500® Pure Value ETF (Market Return)", "Synthetic Income Fund Y (NAV Return)",
             funds[2][0]]
    data = hypo_spreadsheetml([(n, s, r) for n, (_, s, r) in zip(names, funds)]).replace(b"&amp;", b"&")
    assert b"S&P" in data
    p = tmp_path / "Hypo_Export (9).xls"
    p.write_bytes(data)
    h = load_hypo([p])
    assert [f.name for f in h.funds] == names
    assert h.checks["ok"].all()
    comp = pd.Series({"RPV": "Invesco S&P 500® Pure Value ETF", "SIFYX": "Synthetic Income Fund Y",
                      "SCBIX": funds[2][0]})
    assert match_tickers(h.funds, comp) == {names[0]: "RPV", names[1]: "SIFYX", names[2]: "SCBIX"}


# --------------------------------------------------------------------------- data-only engine + workbook
@pytest.fixture(scope="module")
def demo_path(tmp_path_factory):
    d = tmp_path_factory.mktemp("demo")
    (n, b), _ = demo_files()
    p = d / n
    p.write_bytes(b)
    return p


def test_neutral_profile_keeps_every_fund_and_drops_overrides(demo_path):
    strict = load_profile("us_equity_style")
    strict["screens"] = {"min_aum_mm": 10 ** 9}                      # would screen out every fund
    assert len(run([demo_path], profile=strict)[0].excluded) == 16
    prof = neutral_profile(strict)
    assert prof["overrides"] == {} and prof["recency"]["mode"] == "off" and not prof["screens"]
    c = run([demo_path], profile=prof)[0]
    assert len(c.df) == 16 and not c.excluded


def test_data_columns_are_grouped_and_exclude_scoring_diagnostics(demo_path):
    c = run([demo_path], profile=neutral_profile(load_profile("us_equity_style")))[0]
    cols = data_columns(c)
    fams = [f for f, _ in cols]
    assert fams == sorted(fams, key=FAMILY_ORDER.index)               # one contiguous block per family
    assert not {f for f in fams} & EXCLUDED_FAMILIES
    names = [col for _, col in cols]
    assert "ticker" not in names and "name" not in names and not any(x.startswith("_") for x in names)
    assert family_of("net_er") == "Basics & Cost" and family_of("sharpe") == "Risk"
    assert family_of("nav_annual") == "Calendar Years" and family_of("recency_skew") in EXCLUDED_FAMILIES
    rets = [col for f, col in cols if col.startswith("nav_ret_")]
    assert rets == sorted(rets, key=lambda x: ["3y", "5y", "10y", "15y"].index(x.rsplit("_", 1)[1]))


def test_data_workbook_has_no_scores_and_uses_dictionary_colours(tmp_path, demo_path):
    c = run([demo_path], profile=neutral_profile(load_profile("us_equity_style")))[0]
    path = write_data_workbook(c, tmp_path, shortlists=[{"name": "Picks", "tickers": ["CCC", "AAA"],
                                                         "metrics": ["score:composite", "col:net_er"]}])
    assert path.name == data_output_name(c) and path.name.endswith(" - Data.xlsx")
    wb = openpyxl.load_workbook(path)
    assert wb.sheetnames[:2] == ["Data", "SL - Picks"]
    assert not {"Summary", "Master Ranking", "Pillar Scorecard", "Sensitivity"} & set(wb.sheetnames)
    ws = wb["Data"]
    hdr = {str(ws.cell(3, k).value).replace("\n", " "): k for k in range(1, ws.max_column + 1)}
    assert ws.auto_filter.ref == f"A3:{openpyxl.utils.get_column_letter(ws.max_column)}{3 + 16}"
    assert not any(h.startswith(("Rank", "Composite", "Tier", "Raw Score")) for h in hdr)
    rows = range(4, 4 + 16)

    def fill_of_extreme(header, pick):
        k = hdr[header]
        vals = {r: ws.cell(r, k).value for r in rows if isinstance(ws.cell(r, k).value, (int, float))}
        return ws.cell(pick(vals, key=vals.get), k).fill.start_color.rgb[-6:]

    green = _interp(PALETTES["standard"], 100)
    assert fill_of_extreme("Net Expense Ratio", min) == green           # lower is better
    assert fill_of_extreme("Sharpe 3Y", max) == green                   # higher is better
    beta = next(h for h in hdr if h.startswith("Beta "))
    assert fill_of_extreme(beta, max) == _interp(NEUTRAL, 100)          # no override in data-only: neutral
    # shortlist tab: score keys are ignored, data columns kept, no rank rows
    sl = wb["SL - Picks"]
    labels = [sl.cell(r, 2).value for r in range(3, sl.max_row + 1)]
    assert "Net Expense Ratio" in labels and not any(str(x).startswith(("Rank", "Composite")) for x in labels)


# --------------------------------------------------------------------------- app
def _app(tab: str, **state) -> AppTest:
    at = AppTest.from_string("from zenith.fundlens import demo, view\n"
                             "view.demo_files = lambda: demo.demo_files(n=16)\n"
                             "view.render()", default_timeout=180)
    at.session_state["fl_profile_id"] = DATA_ONLY
    at.session_state["fl_tab"] = tab
    for k, v in state.items():
        at.session_state[k] = v
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


@pytest.mark.parametrize("tab", TABS)
def test_every_tab_renders_in_data_only_mode(tab):
    _app(tab)


def test_data_only_results_show_data_not_scores():
    at = _app(TABS[1])
    grid = next(df.value for df in at.dataframe if {"Ticker", "Fund"} <= set(df.value.columns))
    assert len(grid) == 16
    assert "Net Expense Ratio" in grid.columns
    assert not any(str(c).startswith(("Composite", "Rank", "Tier", "Raw")) for c in grid.columns)
    assert not [b for b in at.button if b.label.startswith("+ Top")]
    # search narrows the rows and offers them as a shortlist
    at.text_input(key="fl_dv_q").set_value("AAA").run()
    grid = next(df.value for df in at.dataframe if {"Ticker", "Fund"} <= set(df.value.columns))
    assert list(grid["Ticker"]) == ["AAA"]
    at.button(key="fl_dv_sl").click().run()
    assert at.session_state["fl_lists"][-1]["tickers"] == ["AAA"]


def test_switching_to_data_only_drops_score_focus_metrics():
    lists = [{"id": 1, "name": "Mixed", "tickers": ["AAA", "BBB"], "metrics": ["score:composite", "col:net_er"]}]
    at = _app(TABS[1], fl_lists=lists, fl_lists_next=2)
    assert at.multiselect(key="fl_sl:1:metrics").value == ["col:net_er"]


def test_data_only_export_builds_the_data_workbook():
    at = _app(TABS[3], fl_lists=[{"id": 1, "name": "Requested", "tickers": ["CCC", "AAA"], "metrics": []}],
              fl_lists_next=2)
    at.button(key="fl_build_data").click().run()
    assert not at.exception
    files = dict(at.session_state["fl_export_data"])           # demo has an approved list: all funds + approved
    assert len(files) == 2 and all(n.endswith(" - Data.xlsx") for n in files)
    data = next(b for n, b in files.items() if "Approved" not in n)
    wb = openpyxl.load_workbook(io.BytesIO(data))
    assert wb.sheetnames[:2] == ["Data", "SL - Requested"] and "Master Ranking" not in wb.sheetnames


def test_broken_rolling_upload_shows_an_error_and_the_page_survives():
    at = AppTest.from_string("from zenith.fundlens import demo, view\n"
                             "view.demo_files = lambda: demo.demo_files(n=16)\n"
                             "view.render()", default_timeout=180)
    at.session_state["fl_tab"] = TABS[4]
    at.session_state["fl_roll_files"] = (("bad.xls", f'<?xml version="1.0"?>\n<Workbook {NS}><Row>'.encode()),)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("could not be read" in e.value for e in at.error)
    at.session_state["fl_tab"] = TABS[3]                     # Export still works without the rolling data
    at.run()
    assert not at.exception
