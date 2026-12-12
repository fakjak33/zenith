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
    assert preview and list(preview[0]["Metric"])[3:] == ["Composite (Adjusted) ƒ", "Tier ƒ", "Risk-Adjusted ƒ",
                                                          "Net Expense Ratio", "Sharpe 3Y"]   # ƒ = FundLens-calculated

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
    assert "Average ƒ" in list(stats["Metric"]) and len(stats.columns) == 2 + 3
    assert list(stats["Group"])[1] == "12-month rolling return"
    at.multiselect(key="fl_roll_w").set_value([12]).run()
    _ok(at)
    assert at.session_state["fl_roll_windows"] == [12]
    at.radio(key="fl_roll_p").set_value("own").run()
    _ok(at)
    assert any("own full history" in c.value for c in at.caption)


# --------------------------------------------------------------------------- automatic profile
def test_suggest_profile_from_categories():
    import pandas as pd
    from zenith.fundlens.profile import suggest_profile
    bond = pd.DataFrame({"category": ["US Fund Multisector Bond", "US Fund Miscellaneous Fixed Income",
                                      "US Fund Muni National Interm", "US Fund Large Value"]})
    assert suggest_profile(bond)[0] == "fixed_income" and "3 of 4" in suggest_profile(bond)[1]
    eq = pd.DataFrame({"category": ["US Fund Large Value", "US Fund Mid-Cap Blend", "US Fund Intermediate Core Bond"]})
    assert suggest_profile(eq)[0] == "us_equity_style"
    no_cat = pd.DataFrame({"eff_duration": [4.1, 5.0, None], "equity_style_box": ["Large Cap Core", None, None]})
    assert suggest_profile(no_cat)[0] == "fixed_income"          # style box is no evidence either way
    assert suggest_profile(pd.DataFrame({"nav_ret_3y": [1.0]}))[0] == "us_equity_style"


def _upload_app(tmp_path, groups: dict[str, list]) -> AppTest:
    """Page with the export uploader returning the files in session_state['_files'] (AppTest cannot upload)."""
    import pickle
    store = tmp_path / "uploads.pkl"
    store.write_bytes(pickle.dumps({k: [(p.name, p.read_bytes()) for p in v] for k, v in groups.items()}))
    return AppTest.from_string(f"""
import pickle
import streamlit as st
from streamlit.delta_generator import DeltaGenerator
class F:
    def __init__(s, n, b): s.name, s._b = n, b
    def getvalue(s): return s._b
groups = pickle.loads(open({str(store)!r}, "rb").read())
cur = st.session_state.get("_files", "bond")
def fake(self, label, *a, **k):
    return [F(n, b) for n, b in groups[cur]] if label == "Morningstar export(s)" else None
DeltaGenerator.file_uploader = fake
from zenith.fundlens import view
view.render()
""", default_timeout=180)


def test_bond_uploads_select_fixed_income_and_respect_manual_choice(tmp_path):
    from zenith.fundlens.demo import write_transposed
    from .test_fundlens_multifile import all_securities_files
    bond = all_securities_files(tmp_path / "bond")
    for p in bond:                                    # categories, as in the 'All Securities' exports
        import openpyxl
        wb = openpyxl.load_workbook(p)
        ws = wb.active
        ws.cell(4, ws.max_column + 1, "Morningstar Category")
        for r in range(5, 9):
            ws.cell(r, ws.max_column, "US Fund Multisector Bond")
        wb.save(p)
    equity = [write_transposed(tmp_path / "eq.xlsx", n=8)]
    at = _upload_app(tmp_path, {"bond": bond, "equity": equity})
    at.session_state["fl_tab"] = TABS[0]
    at.run()
    _ok(at)
    assert at.session_state["fl_profile_id"] == "fixed_income"
    assert any("Selected automatically: 4 of 4 funds" in c.value for c in at.caption)
    # a manual change sticks while the same files are loaded
    at.selectbox(key="fl_profile_id").set_value("us_equity_core").run()
    _ok(at)
    assert at.session_state["fl_profile_id"] == "us_equity_core"
    at.selectbox(key="fl_profile_id").set_value("fixed_income").run()      # back to it by hand: no auto label
    assert not any("Selected automatically" in c.value for c in at.caption)
    # new bond upload re-applies; then an equity upload reverts the automatic pick
    at.selectbox(key="fl_profile_id").set_value("us_equity_style").run()
    at.session_state["_files"] = "equity"
    at.run()
    _ok(at)
    assert at.session_state["fl_profile_id"] == "us_equity_style"
    at.session_state["_files"] = "bond"
    at.run()
    assert at.session_state["fl_profile_id"] == "fixed_income"
    at.session_state["_files"] = "equity"
    at.run()
    _ok(at)
    assert at.session_state["fl_profile_id"] == "us_equity_style"
