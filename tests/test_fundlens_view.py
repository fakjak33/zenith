"""Headless render checks for RESEARCH / FUNDLENS (synthetic demo data only)."""
import re

import pytest
from streamlit.testing.v1 import AppTest

from zenith.fundlens.view import TABS


def _app(n: int, tab: str | None = None) -> AppTest:
    """Render the page with the demo toggle on, but the demo export cut down to ``n`` funds."""
    at = AppTest.from_string("\n".join([
        "from zenith.fundlens import demo, view",
        f"view.demo_files = lambda: demo.demo_files(n={n})",
        "view.render()",
    ]), default_timeout=180)
    if tab:
        at.session_state["fl_tab"] = tab
    at.run()
    _ok(at)
    return at


def _ok(at: AppTest) -> None:
    assert not at.exception, [e.value for e in at.exception]


@pytest.mark.parametrize("n", [16, 3, 1])
@pytest.mark.parametrize("tab", TABS)
def test_every_tab_renders_for_large_and_small_lists(n, tab):
    _app(n, tab)


def _picked(at: AppTest) -> dict[str, list]:
    state = at.session_state.filtered_state
    return {k.rsplit(":", 1)[1]: list(v) for k, v in state.items() if isinstance(k, str) and ":ms:" in k}


def _n_scored(at: AppTest) -> int:
    txt = next(m.value for m in at.markdown if "will be scored" in m.value)
    return int(re.search(r"\*\*(\d+)\*\* metric", txt).group(1))


def _button(at: AppTest, label: str):
    return next(b for b in at.button if b.label == label)


def test_metric_picker_bulk_actions_and_single_picks():
    at = _app(16)
    default = _picked(at)
    n_default = _n_scored(at)

    _button(at, "Clear all").click().run()
    _ok(at)
    assert not any(_picked(at).values()) and _n_scored(at) == 0
    assert any("No metrics selected" in w.value for w in at.warning)

    _button(at, "Select all available").click().run()
    _ok(at)
    full = _picked(at)
    assert _n_scored(at) >= n_default > 0

    # single pick: clear one pillar, then add metrics back one by one - each pick sticks
    ms = next(m for m in at.multiselect if m.key.endswith(":ms:risk_adjusted"))
    ms.set_value([]).run()
    for mid in full["risk_adjusted"][:3]:
        ms = next(m for m in at.multiselect if m.key.endswith(":ms:risk_adjusted"))
        ms.select(mid).run()
        _ok(at)
    assert _picked(at)["risk_adjusted"] == full["risk_adjusted"][:3]

    _button(at, "Reset all to profile").click().run()
    _ok(at)
    assert _picked(at) == default


def test_metric_selection_reaches_scoring():
    """Picking a single metric in one pillar is what the Results tab scores."""
    at = _app(16)
    _button(at, "Clear all").click().run()
    ms = next(m for m in at.multiselect if m.key.endswith(":ms:risk_adjusted"))
    ms.select("sharpe").run()
    at.session_state["fl_tab"] = TABS[1]
    at.run()
    _ok(at)
    ranking = next(df.value for df in at.dataframe if "Composite" in df.value.columns)
    pillar_cols = list(ranking.columns[ranking.columns.get_loc("Coverage") + 1:ranking.columns.get_loc("Breadth")])
    assert pillar_cols == ["Risk-Adjusted"]


# --------------------------------------------------------------------------- shortlists
def _results(n: int = 16) -> AppTest:
    return _app(n, TABS[1])


def test_shortlists_create_focus_preview_and_export():
    import io
    import openpyxl

    at = _results()
    _button(at, "+ Top 10 by composite").click().run()
    _ok(at)
    _button(at, "+ New shortlist").click().run()
    _ok(at)
    lists = at.session_state["fl_lists"]
    assert [len(x["tickers"]) for x in lists] == [10, 0]
    first, second = lists[0]["id"], lists[1]["id"]

    # second list: three funds, five focus metrics, a name
    at.text_input(key=f"fl_sl:{second}:name").set_value("Requested").run()
    at.multiselect(key=f"fl_sl:{second}:tickers").set_value(["CCC", "AAA", "HHH"]).run()
    focus = ["score:composite", "score:tier", "pillar:risk_adjusted", "col:net_er", "col:sharpe_3y"]
    at.multiselect(key=f"fl_sl:{second}:metrics").set_value(focus).run()
    _ok(at)
    req = next(x for x in at.session_state["fl_lists"] if x["id"] == second)
    assert req == {"id": second, "name": "Requested", "tickers": ["CCC", "AAA", "HHH"], "metrics": focus}
    preview = [df.value for df in at.dataframe if set(df.value.columns) == {"Group", "Metric", "CCC", "AAA", "HHH"}]
    assert preview and list(preview[0]["Metric"])[3:] == ["Composite (Adjusted)", "Tier", "Risk-Adjusted",
                                                          "Net Expense Ratio", "Sharpe 3Y"]

    # lists survive a trip to another tab (and back)
    at.session_state["fl_tab"] = TABS[0]
    at.run()
    _ok(at)
    assert [x["name"] for x in at.session_state["fl_lists"]] == ["Top 10 composite", "Requested"]
    assert first != second


def test_export_builds_full_and_shortlist_workbooks():
    """(AppTest cannot click a tab, so this run opens on Export with lists already in state.)"""
    import io
    import openpyxl

    at = AppTest.from_string("from zenith.fundlens import demo, view\n"
                             "view.demo_files = lambda: demo.demo_files(n=16)\n"
                             "view.render()", default_timeout=180)
    at.session_state["fl_tab"] = TABS[3]
    at.session_state["fl_lists"] = [
        {"id": 1, "name": "Requested", "tickers": ["CCC", "AAA", "HHH"],
         "metrics": ["score:composite", "pillar:risk_adjusted", "col:net_er"]},
        {"id": 2, "name": "Standouts", "tickers": ["GGG", "CCC"], "metrics": []}]
    at.session_state["fl_lists_next"] = 3
    at.run()
    _ok(at)
    at.toggle(key="fl_combined").set_value(True).run()
    at.button(key="fl_build_sl").click().run()
    _ok(at)
    name, data = at.session_state["fl_export_sl"]
    assert name.endswith(" - Shortlists.xlsx")
    wb = openpyxl.load_workbook(io.BytesIO(data))
    assert wb.sheetnames == ["Shortlists", "SL - Requested", "SL - Standouts", "SL - Combined", "Metric Guide",
                             "Methodology", "Data Quality"]
    at.button(key="fl_build").click().run()
    _ok(at)
    files = dict(at.session_state["fl_export"]["files"])
    full = openpyxl.load_workbook(io.BytesIO(next(b for n, b in files.items() if not n.endswith("Approved.xlsx"))))
    assert {"SL - Requested", "SL - Standouts", "SL - Combined"} <= set(full.sheetnames)


def test_profile_yaml_restores_shortlists():
    import yaml
    from zenith.fundlens.profile import load_profile, to_yaml
    txt = to_yaml(dict(load_profile("us_equity_style"),
                       shortlists=[{"name": "Peers", "tickers": ["AAA", "BBB"], "metrics": ["score:composite"]}]))
    raw = yaml.safe_load(txt)
    assert raw["shortlists"][0]["name"] == "Peers"
    assert "shortlists" not in load_profile(raw)          # never part of the scoring profile


# --------------------------------------------------------------------------- rolling returns
def test_rolling_tab_upload_flow():
    """Rolling tab with a synthetic Hypothetical export already loaded into the session."""
    from zenith.fundlens.demo import hypo_spreadsheetml

    at = AppTest.from_string("from zenith.fundlens import demo, view\n"
                             "view.demo_files = lambda: demo.demo_files(n=16)\n"
                             "view.render()", default_timeout=180)
    at.session_state["fl_tab"] = TABS[4]
    at.session_state["fl_roll_files"] = (("Hypo_Export.xls", hypo_spreadsheetml()),)
    at.run()
    _ok(at)
    assert any("Accuracy check passed" in s.value for s in at.success)
    stats = next(df.value for df in at.dataframe if "Metric" in df.value.columns and "Weight" not in df.value.columns)
    assert "Average" in list(stats["Metric"]) and len(stats.columns) == 2 + 3
    assert list(stats["Group"])[1] == "12-month rolling return"
    at.multiselect(key="fl_roll_w").set_value([12]).run()
    _ok(at)
    assert at.session_state["fl_roll_windows"] == [12]
    at.radio(key="fl_roll_p").set_value("own").run()
    _ok(at)
    assert any("own full history" in c.value for c in at.caption)
