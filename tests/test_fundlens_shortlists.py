"""Named shortlists with focused metrics (synthetic demo data only)."""
import openpyxl
import pytest

from zenith.fundlens.demo import write_transposed
from zenith.fundlens.engine import run
from zenith.fundlens.render_xlsx import shortlist_output_name, write_shortlist_workbook, write_workbook
from zenith.fundlens.shortlists import focus_options, normalise, parse_cli, sheet_title

from .test_fundlens_layout import funds_down, metrics_down

FOCUS = ["score:composite", "score:tier", "pillar:risk_adjusted", "col:sharpe_3y", "mscore:sharpe", "col:net_er"]


@pytest.fixture(scope="module")
def comp(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("sl")
    return run([write_transposed(tmp / "x.xlsx", n=14)])[0], tmp


def test_normalise_names_tickers_and_legacy_list():
    out = normalise([{"name": "Peer: picks?", "tickers": ["aaa", "AAA", " bbb ", "ZZZ"]},
                     {"name": "Peer: picks?", "tickers": ["CCC"]}, {"name": "empty", "tickers": []}],
                    known={"AAA", "BBB", "CCC"})
    assert [s.tickers for s in out] == [["AAA", "BBB"], ["CCC"]]
    assert out[0].name == "Peer- picks-" and out[1].name != out[0].name          # sheet-safe and unique
    assert len({sheet_title(s.name) for s in out}) == 2
    assert normalise(["AAA", "BBB"])[0].name == "Shortlist"                       # CLI / legacy single list
    long = normalise([{"name": "x" * 40, "tickers": ["A"]}, {"name": "x" * 40, "tickers": ["B"]}])
    assert len({sheet_title(s.name) for s in long}) == 2 and all(len(sheet_title(s.name)) <= 31 for s in long)


def test_parse_cli():
    assert parse_cli(["Requested=AAA,BBB", "CCC"]) == [{"name": "Requested", "tickers": ["AAA", "BBB"]},
                                                       {"name": "Shortlist 2", "tickers": ["CCC"]}]
    assert parse_cli(["AAA,BBB"]) == [{"name": "Shortlist", "tickers": ["AAA", "BBB"]}]


def test_focus_options_cover_scores_pillars_metrics_and_data(comp):
    c, _ = comp
    opts = focus_options(c)
    assert set(FOCUS) <= set(opts)
    assert any(k.startswith("col:") and v.endswith(" · data") for k, v in opts.items())
    assert opts["col:sharpe_3y"].startswith("Sharpe 3Y")          # metric name first: what chips show


def test_focused_tabs_show_only_chosen_metrics_with_master_values(comp):
    c, tmp = comp
    lists = [{"name": "Requested", "tickers": ["CCC", "AAA", "HHH"], "metrics": FOCUS},
             {"name": "Standouts", "tickers": c.ranked[:4], "metrics": FOCUS[:2]}]
    wb = openpyxl.load_workbook(write_workbook(c, tmp / "full", layout="funds_down", shortlists=lists, combined=True))
    assert {"SL - Requested", "SL - Standouts", "SL - Combined"} <= set(wb.sheetnames)
    master, m_tick, m_heads = funds_down(wb["Master Ranking"])
    cells, tick, heads = metrics_down(wb["SL - Requested"])
    assert tick == [t for t in c.ranked if t in {"CCC", "AAA", "HHH"}]
    assert heads == ["Rank (all funds)", "Rank in this list", "Fund", "Composite (Adjusted)", "Tier", "Risk-Adjusted",
                     "Sharpe 3Y", "Sharpe (score)", "Net Expense Ratio"]
    for i, t in enumerate(tick):
        mi = m_tick.index(t)
        for h in ("Composite (Adjusted)", "Tier", "Risk-Adjusted"):
            assert cells[(i, heads.index(h))][0] == master[(mi, m_heads.index(h))][0]
        assert cells[(i, heads.index("Sharpe (score)"))][0] == pytest.approx(c.scores.metric_scores.at[t, "sharpe"])
        assert cells[(i, heads.index("Sharpe 3Y"))][0] == pytest.approx(c.df.at[t, "sharpe_3y"])
    comb, ctick, cheads = metrics_down(wb["SL - Combined"])
    assert set(ctick) == {"CCC", "AAA", "HHH"} | set(c.ranked[:4]) and "In lists" in cheads
    both = next(t for t in ctick if t in {"CCC", "AAA", "HHH"} and t in c.ranked[:4]) if \
        {"CCC", "AAA", "HHH"} & set(c.ranked[:4]) else None
    if both:
        assert comb[(ctick.index(both), cheads.index("In lists"))][0] == "Requested, Standouts"


def test_shortlist_workbook_is_slim(comp):
    c, tmp = comp
    p = write_shortlist_workbook(c, tmp / "slim", [{"name": "Requested", "tickers": ["CCC", "AAA"], "metrics": FOCUS}])
    assert p.name == shortlist_output_name(c) and p.name.endswith(" - Shortlists.xlsx")
    wb = openpyxl.load_workbook(p)
    assert wb.sheetnames == ["Shortlists", "SL - Requested", "Metric Guide", "Methodology", "Data Quality"]
    assert "CCC" in str(wb["Shortlists"]["C6"].value)
