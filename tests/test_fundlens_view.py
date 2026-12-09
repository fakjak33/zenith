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
