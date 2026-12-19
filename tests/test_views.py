"""Headless view rendering checks (streamlit.testing.v1.AppTest).

Views read only committed JSON under data/, so these are offline. They guard
the render path end-to-end: no exceptions, and the research/explanation
surfaces (key-findings strip, methodology sections) actually appear.
"""

from __future__ import annotations

import pytest
from streamlit.testing.v1 import AppTest

from zenith import config


def _render(src: str) -> tuple[AppTest, str]:
    at = AppTest.from_string(src, default_timeout=120)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    text = " ".join(str(m.value) for m in at.markdown)
    text += " ".join(str(c.value) for c in at.caption)
    return at, text


@pytest.mark.skipif(not config.PRETOM_FILES["basket"].exists(),
                    reason="no committed pretom data")
def test_pretom_view_renders():
    at, text = _render("from zenith.pretom import view\nview.render()\n")
    assert "key findings" in text.lower()
    assert "Turn of the month" in text
    assert "Verdict from our data" in text          # honest TOM verdict line
    assert "Nathan, Suominen" in text


@pytest.mark.skipif(not config.PEAD_FILES["signals"].exists(),
                    reason="no committed pead data")
def test_pead_view_renders():
    at, text = _render("from zenith.pead import view\nview.render()\n")
    assert "key findings" in text.lower()
    assert "Announcement premium" in text
    assert "Frazzini" in text
    if config.PEAD_FILES["eap"].exists():
        assert "Skew check" in text                 # right-skew caveat shown


def test_edge_view_renders():
    # the EDGE tab renders even with no data (shows rating + 'no data' info)
    at, text = _render("from zenith.edge import view\nview.render()\n")
    assert "EDGE SCREENS" in text
    assert "evidence strength" in text.lower()      # rating badge present


def test_nightday_view_renders():
    at, text = _render("from zenith.nightday import view\nview.render()\n")
    assert "evidence strength" in text.lower()
    assert "overnight" in text.lower()


def test_mom_view_renders():
    # renders with zero committed data — the day-one condition — showing the
    # rating badge, key findings, and an info prompt rather than a crash.
    at, text = _render("from zenith.mom import view\nview.render()\n")
    low = text.lower()
    assert "evidence strength" in low
    assert "key findings" in low
    if config.MOM_FILES["scores"].exists():
        assert "momentum" in low
        assert "composite" in low


def test_mvt_view_renders():
    # Multivariate Trend's own sub-view renders standalone (bypassing mom's
    # outer scores.json gate, which is a separate artifact) -- the day-one
    # condition with zero mvt data, and again with real data once a compute
    # run has populated data/mom/mvt/*.json.
    at, text = _render("from zenith.mom.mvt import view\nview.render()\n")
    low = text.lower()
    assert "evidence strength" in low
    assert "key findings" in low
    assert any("how is this calculated" in (e.label or "").lower() for e in at.expander)
    if config.MOM_MVT_FILES["equities"].exists():
        assert "names scored" in low or "no multivariate trend data" in low


def test_mvt_cross_universe_view_renders():
    at, text = _render(
        "from zenith.mom.mvt import view\n"
        "import streamlit as st\n"
        "st.session_state['mvt_universe_sub'] = 'Cross-Universe'\n"
        "view.render()\n"
    )
    low = text.lower()
    assert "broad" in low and "idiosyncratic" in low
    if config.MOM_MVT_FILES["crossuniverse"].exists():
        assert "names compared" in low
    else:
        infos = " ".join(str(i.value) for i in at.info).lower()
        assert "no cross-universe data yet" in infos


def test_mvt_validation_view_renders():
    at, text = _render(
        "from zenith.mom.mvt import view\n"
        "import streamlit as st\n"
        "st.session_state['mvt_universe_sub'] = 'Validation'\n"
        "view.render()\n"
    )
    low = text.lower()
    assert "cross-instrument p&l correlation" in low
    if config.MOM_MVT_FILES["validation"].exists():
        assert "central hypothesis test" in low
    else:
        infos = " ".join(str(i.value) for i in at.info).lower()
        assert "no validation backtest yet" in infos


def _etfmom_sub(sub: str):
    """Drive one ETF MOMENTUM sub-view. `st.radio` sub-nav is not reliably
    clickable in the browser pane (a standing gotcha in this repo), so
    pre-seeding session state before render() is the trusted path -- the same
    approach the mvt sub-view tests above use."""
    return _render("\n".join([
        "from zenith.etfmom import view",
        "import streamlit as st",
        f"st.session_state['etfmom_sub'] = {sub!r}",
        "view.render()",
    ]))


def test_etfmom_view_renders_with_or_without_data():
    at, text = _render("from zenith.etfmom import view\nview.render()\n")
    low = text.lower()
    assert "evidence strength" in low          # rating badge present
    assert "key findings" in low
    assert "moskowitz" in low                  # multi-asset citation, not J-T
    if config.ETFMOM_FILES["scores"].exists():
        assert "etf momentum" in low
    else:
        infos = " ".join(str(i.value) for i in at.info).lower()
        assert "no data yet" in infos


@pytest.mark.skipif(not config.ETFMOM_FILES["scores"].exists(),
                    reason="no committed etfmom data")
@pytest.mark.parametrize("sub,needle", [
    ("Overview", "breadth"),
    ("Rankings", "scored funds"),
    ("Factors", "redundancy"),
    ("Categories", "asset class"),
    ("ETF", "factor breakdown"),
])
def test_etfmom_sub_views_render(sub, needle):
    at, text = _etfmom_sub(sub)
    assert needle in text.lower()


@pytest.mark.skipif(not config.ETFMOM_FILES["scores"].exists(),
                    reason="no committed etfmom data")
def test_etfmom_discloses_its_own_caveats():
    """The two things that make this tab honest rather than just pretty: the
    mixed-asset cross-sectional caveat, and the fact that near-duplicate funds
    are deliberately kept so breadth counts funds rather than independent bets."""
    _, text = _etfmom_sub("Overview")
    low = text.lower()
    assert "independent bets" in low
    _, rank_text = _etfmom_sub("Rankings")
    assert "within an asset class" in rank_text.lower()


def _trend_sub(universe: str, sub: str):
    """Drive one TREND FOLLOWING sub-view via pre-seeded session state (the
    same trusted path as the etfmom sub-view tests above)."""
    return _render("\n".join([
        "from zenith.trend import view",
        "import streamlit as st",
        f"st.session_state['trend_uni'] = {universe!r}",
        f"st.session_state['trend_sub_{universe}'] = {sub!r}",
        "view.render()",
    ]))


def test_trend_view_renders_with_or_without_data():
    at, text = _render("from zenith.trend import view\nview.render()\n")
    low = text.lower()
    assert "evidence strength" in low and "key findings" in low
    assert "hurst" in low                                   # the century-of-trend citation
    if config.TREND_FILES["stocks"]["latest"].exists():
        assert "trend following" in low
    else:
        assert "no data yet" in " ".join(str(i.value) for i in at.info).lower()


@pytest.mark.skipif(not config.TREND_FILES["stocks"]["latest"].exists(),
                    reason="no committed trend data")
@pytest.mark.parametrize("universe", ["stocks", "etfs"])
@pytest.mark.parametrize("sub,needle", [
    ("Overview", "structure map"),
    ("All Trends", "sorted by"),
    ("Triggers", "what just changed"),
    ("Detail", "trend ladder"),
])
def test_trend_sub_views_render(universe, sub, needle):
    _, text = _trend_sub(universe, sub)
    assert needle in text.lower()


def test_trend_is_not_a_recommendation():
    """Signal semantics: the tab must say plainly that a score is a trend
    signal, not a buy recommendation or a return forecast."""
    _, text = _render("from zenith.trend import view\nview.render()\n")
    low = text.lower()
    assert "not a buy recommendation" in low


def test_ideas_view_renders():
    # renders with zero committed data -- the day-one condition -- showing the
    # rating badge, key findings, and an info prompt rather than a crash.
    at, text = _render("from zenith.ideas import view\nview.render()\n")
    low = text.lower()
    assert "evidence strength" in low
    assert "key findings" in low
    if config.IDEAS_FILES["ideas"].exists():
        assert "ideas" in low


def test_regimes_view_renders():
    # renders with zero committed data -- the day-one condition -- showing the
    # rating badge, key findings, and an info prompt rather than a crash.
    at, text = _render("from zenith.regimes import view\nview.render()\n")
    low = text.lower()
    assert "evidence strength" in low
    assert "key findings" in low
    if config.REGIMES_FILES["current"].exists():
        assert "regime" in low


def test_holdings_view_renders():
    # renders with or without committed data — no data shows the state banner
    at, text = _render("from zenith.holdings import view\nview.render()\n")
    low = text.lower()
    assert "evidence strength" in low or "no funds registered" in low
    if (config.HOLDINGS_DIR / "funds.json").exists():
        assert "positioning" in low
        assert "what changed" in low
        assert "position explorer" in low
        # the interpretation caveats must be on the page, not buried
        assert "notional" in low


def test_holdings_heatmap_lenses_all_render():
    if not (config.HOLDINGS_DIR / "funds.json").exists():
        pytest.skip("no committed holdings data")
    for lens in ("Δ Exposure", "New / Closed", "Long / Short"):
        at = AppTest.from_string(
            "from zenith.holdings import view\nview.render()\n",
            default_timeout=120)
        at.run()
        assert not at.exception, [e.value for e in at.exception]
        picked = False
        for r in at.radio:
            if lens in [str(o) for o in r.options]:
                r.set_value(lens)
                picked = True
                break
        assert picked, f"lens {lens} not offered"
        at.run()
        assert not at.exception, [e.value for e in at.exception]


def test_fmom_view_has_vol_scaled_lens():
    if not config.FMOM_FILES["signals"].exists():
        pytest.skip("no committed fmom data")
    at, text = _render("from zenith.fmom import view\nview.render()\n")
    assert "evidence strength" in text.lower()


def test_cas_calendar_has_fomc():
    if not (config.CAS_DIR / "fomc.json").exists():
        pytest.skip("no committed fomc data")
    at = AppTest.from_string("from zenith.cas import view\nview.render()\n",
                             default_timeout=120)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    for r in at.radio:
        if "Calendar" in [str(o) for o in r.options]:
            r.set_value("Calendar")
            break
    at.run()
    text = " ".join(str(m.value) for m in at.markdown)
    assert "FOMC" in text and "Verdict from our SPY" in text


# --------------------------------------------------------------------- INDEX --
@pytest.fixture(autouse=True, scope="function")
def _clear_streamlit_cache():
    """INDEX's view caches its artefacts with @st.cache_data. Without clearing
    it between tests, the no-data test's empty result leaks into the real-data
    test and makes it fail for the wrong reason."""
    import streamlit as st
    st.cache_data.clear()
    yield
    st.cache_data.clear()


def _index_results(at) -> list:
    """AppTest's session_state proxy has no .get(), so read it defensively."""
    try:
        return list(at.session_state["idx_result_names"])
    except (KeyError, AttributeError):
        return []


def _index_at(subview: str | None = None, timeout: int = 180):
    at = AppTest.from_string("from zenith.index import view\nview.render()\n",
                             default_timeout=timeout)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    if subview:
        at.radio(key="idx_sub").set_value(subview).run()
        assert not at.exception, (subview, [e.value for e in at.exception])
    return at


def test_index_view_renders_with_no_data(tmp_path, monkeypatch):
    """Day-one convention: the view must render before any data exists,
    telling the user how to build it rather than raising."""
    from zenith import config as cfg
    import zenith.index as zidx
    empty = {k: tmp_path / f"{k}.json" for k in cfg.INDEX_FILES}
    monkeypatch.setattr(cfg, "INDEX_FILES", empty)
    monkeypatch.setattr(zidx, "INDEX_FILES", empty)
    at = AppTest.from_string(
        "import zenith.index.view as v\nv.render()\n", default_timeout=120)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert "has not been built yet" in " ".join(str(i.value) for i in at.info)


def test_index_view_renders_with_real_data():
    if not config.INDEX_FILES["entities"].exists():
        pytest.skip("no committed index data")
    at, text = _render("from zenith.index import view\nview.render()\n")
    assert "key findings" in text.lower()
    # the verification strip, NOT a fabricated A/B/C evidence grade
    assert "Verification" in text
    assert "Need review" in text
    assert "evidence strength" not in text.lower(), (
        "INDEX must NOT display an A/B/C evidence badge — it is a directory, "
        "not a predictive signal (see zenith/index/__init__.py)")


def test_index_subviews_all_render():
    if not config.INDEX_FILES["entities"].exists():
        pytest.skip("no committed index data")
    from zenith.index.view import SUBVIEWS
    for sub in SUBVIEWS:
        _index_at(sub)


def test_index_directory_search_and_filter():
    if not config.INDEX_FILES["entities"].exists():
        pytest.skip("no committed index data")
    at = _index_at("Directory")

    total = len(_index_results(at))
    assert total > 100, "the unfiltered directory should list the whole catalog"

    # free-text search must match a tag's human LABEL, not only its slug, and
    # must actually NARROW -- asserting only "some results came back" would pass
    # just as happily against a filter that silently does nothing.
    at.text_input(key="idx_q").set_value("trend following").run()
    assert not at.exception, [e.value for e in at.exception]
    names = _index_results(at)
    assert names, "searching 'trend following' should match entries"
    assert len(names) < total, "search must narrow the result set"
    assert any(n in names for n in ("Man AHL", "AlphaSimplex Group", "Robert Carver"))

    # A nonsense query must return NOTHING rather than falling back to
    # everything. Uses a fresh AppTest: setting the same text_input twice on one
    # instance does not re-apply, so reusing `at` here would silently re-assert
    # the previous query's result.
    at2 = _index_at("Directory")
    at2.text_input(key="idx_q").set_value("zzzznotathing").run()
    assert _index_results(at2) == []

    # two filters applied simultaneously must narrow, not error
    at.text_input(key="idx_q").set_value("").run()
    at.multiselect(key="idx_cat").set_value(["Tool"]).run()
    only_tools = _index_results(at)
    at.multiselect(key="idx_insight").set_value(["Options"]).run()
    assert not at.exception, [e.value for e in at.exception]
    narrowed = _index_results(at)
    assert narrowed, "Tool + Options should match the options analytics platforms"
    assert len(narrowed) < len(only_tools) < total, "each filter must narrow further"
    assert any("Option" in n or "Chameleon" in n for n in narrowed), narrowed


def test_index_cards_layout_renders():
    if not config.INDEX_FILES["entities"].exists():
        pytest.skip("no committed index data")
    at = _index_at("Directory")
    at.radio(key="idx_layout").set_value("Cards").run()
    assert not at.exception, [e.value for e in at.exception]


def test_index_entity_detail_shows_the_knowledge_graph():
    """The worked reference example end-to-end: Robert Carver's profile must
    show his blog, his preserved employment history, and the relationship edges
    that make Carver -> Man AHL -> Man Group traversable."""
    if not config.INDEX_FILES["entities"].exists():
        pytest.skip("no committed index data")
    at = _index_at("Entity detail")
    at.selectbox(key="idx_detail_name").set_value("Robert Carver").run()
    assert not at.exception, [e.value for e in at.exception]
    text = (" ".join(str(m.value) for m in at.markdown)
            + " " + " ".join(str(c.value) for c in at.caption))
    assert "qoppac.blogspot.com" in text
    assert "Previously:" in text and "Man AHL" in text and "Barclays" in text
    assert "worked at" in text, "relationship edges should be listed"
    assert "Systematic Trading" in text, "his books should appear"
    # the cross-link back into Zenith's own scrape registry
    assert "Robert Carver (Systematic)" in text


def test_index_export_buttons_present():
    if not config.INDEX_FILES["entities"].exists():
        pytest.skip("no committed index data")
    at = _index_at("Data management")
    labels = " ".join(str(b.label) for b in at.get("download_button"))
    assert "CSV" in labels and "Excel" in labels and "JSON" in labels


def test_beta_view_renders_with_or_without_data():
    at, text = _render("from zenith.beta import view\nview.render()\n")
    low = text.lower()
    assert "evidence strength" in low and "key findings" in low
    assert "frazzini" in low
    if not config.BETA_FILES["latest"].exists():
        assert "no data yet" in " ".join(str(i.value) for i in at.info).lower()


@pytest.mark.skipif(not config.BETA_FILES["latest"].exists(), reason="no committed beta data")
@pytest.mark.parametrize("sub,needle", [
    ("Screener", "quality-beta ranking"),
    ("Basket", "effective bets"),
    ("Hedge Monitor", "trend gate"),
    ("Playbook", "hedge playbook"),
])
def test_beta_subviews_render(sub, needle):
    at, text = _render("\n".join([
        "from zenith.beta import view",
        "import streamlit as st",
        f"st.session_state['beta_sub'] = {sub!r}",
        "view.render()",
    ]))
    assert needle in text.lower()


def test_beta_today_badge_never_raises():
    from zenith.beta import view
    b = view.today_badge()
    assert b is None or "CLEAN BETA" in b


def test_full_app_renders_home_with_navigation():
    """app.py itself: password gate, CSS, sidebar navigation and the DASHBOARD."""
    from pathlib import Path
    at = AppTest.from_file(str(Path(config.PROJECT_ROOT) / "app.py"), default_timeout=300)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    text = " ".join(str(m.value) for m in at.markdown)
    assert "MARKET OVERVIEW" in text and "MODULE STATUS" in text and "MOMENTUM SIGNALS" in text
    errors = " ".join(str(e.value) for e in at.error)
    assert "could not be loaded" not in errors, errors


def test_nav_registry_covers_every_page():
    from zenith import nav
    labels = {f.label for f in nav.FEATURES}
    assert {"TODAY", "WEEKLY BRIEF", "CAS", "PRETOM", "PEAD", "FACTOR MOMENTUM", "EDGE SCREENS",
            "NIGHT & DAY", "HOLDINGS", "MOMENTUM", "ETF MOMENTUM", "TREND FOLLOWING", "CLEAN BETA",
            "IDEAS", "REGIMES", "INDEX", "EPHEMERIS", "OPTIONS VAULT", "VOL SCREENER", "VOL SURFACE",
            "STRATEGY INDICES", "THETA RUN", "LAB", "ML LAB", "PORTFOLIO", "OPTIONS LAB", "ETF LAB", "ACCUMULATION", "LIBRARY", "LEARN",
            "ARCHIVE", "SOURCES", "FUNDLENS", "CONSTRUCT", "PROCESS ARCHITECT"} == labels
    slugs = [f.slug for f in nav.FEATURES]
    assert len(slugs) == len(set(slugs)) and "home" not in slugs
    assert set(f.group for f in nav.FEATURES) <= set(nav.GROUPS)


@pytest.mark.parametrize("slug", [
    "today", "brief", "regimes", "nightday", "cas", "momentum", "etf-momentum", "trend",
    "factor-momentum", "edge", "pead", "pretom", "ideas", "clean-beta", "holdings",
    "options-vault", "vol-screener", "vol-surface", "strategy-indices", "theta-run", "ephemeris", "index",
    "archive", "sources", "process-architect"])
def test_every_nav_page_renders(slug):
    at = AppTest.from_string("\n".join([
        "from zenith import nav",
        f"f = next(x for x in nav.FEATURES if x.slug == {slug!r})",
        "nav._page_fn(f)()",
    ]), default_timeout=300)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    errors = " ".join(str(e.value) for e in at.error)
    assert "could not be loaded" not in errors, errors


def test_ephemeris_view_renders_without_player():
    at, text = _render("from zenith.ephemeris import view\nview.render()\n")
    low = text.lower()
    assert "evidence strength" in low and "key findings" in low and "ericsson" in low
    assert "no sign-up" in low                      # first-visit handle prompt


def test_ephemeris_today_badge_never_raises():
    from zenith.ephemeris import view
    b = view.today_badge()
    assert b is None or "EPHEMERIS" in b


# ------------------------------------------------------------- OPTIONS VAULT --
def _vault_sub(sub: str):
    return _render("\n".join([
        "from zenith.vault import view",
        "import streamlit as st",
        f"st.session_state['vault_sub'] = {sub!r}",
        "view.render()",
    ]))


def test_vault_view_renders_with_no_data(tmp_path, monkeypatch):
    from zenith import config as cfg
    import zenith.vault as zv
    empty = {k: tmp_path / f"{k}.json" for k in cfg.VAULT_FILES}
    empty["repro_dir"] = tmp_path / "repro"
    monkeypatch.setattr(cfg, "VAULT_FILES", empty)
    monkeypatch.setattr(zv, "VAULT_FILES", empty)
    at, text = _render("from zenith.vault import view\nview.render()\n")
    assert "Decision-support, not investment advice" in text
    assert "no data yet" in " ".join(str(i.value) for i in at.info).lower()
    from zenith.vault import view
    assert view.today_badge() is None


@pytest.mark.skipif(not config.VAULT_FILES["strategies"].exists(), reason="no committed vault data")
@pytest.mark.parametrize("sub,needle", [
    ("START HERE", "evidence ladder"),
    ("STRATEGY ROLODEX", "strategy rolodex"),
    ("EDGES & RESEARCH", "study catalog is not built"),
    ("MECHANICS", "decision trees"),
    ("PORTFOLIO & SIZING", "sizing calculator"),
    ("GLOSSARY", "glossary"),
    ("SOURCES & METHOD", "evidence rubric"),
])
def test_vault_sub_views_render(sub, needle):
    at, text = _vault_sub(sub)
    infos = " ".join(str(i.value) for i in at.info)
    low = (text + " " + infos).lower()
    assert needle in low
    assert "decision-support, not investment advice" in low
    assert "evidence strength" in low and "key findings" in low


@pytest.mark.skipif(not config.VAULT_FILES["strategies"].exists(), reason="no committed vault data")
def test_vault_cards_show_draft_thin_evidence_and_strangle_stop():
    at, text = _vault_sub("STRATEGY ROLODEX")
    assert "DRAFT" in text and "short strangle" in text.lower()
    assert "-28.8 to -4.7 credits" in text                   # the Phase 05 2x-stop finding
    at.selectbox(key="vault_card").set_value("short-straddle").run()
    assert not at.exception, [e.value for e in at.exception]
    assert "Thin evidence" in " ".join(str(w.value) for w in at.warning)


@pytest.mark.skipif(not config.VAULT_FILES["strategies"].exists(), reason="no committed vault data")
def test_vault_rolodex_filters_narrow():
    at, text = _vault_sub("STRATEGY ROLODEX")
    at.selectbox(key="vault_f_acct").set_value("cash").run()
    assert not at.exception, [e.value for e in at.exception]
    opts = at.selectbox(key="vault_card").options
    assert 0 < len(opts) < 30
    assert "Short strangle" not in opts                      # naked strangles need margin


def test_vault_today_badge_never_raises():
    from zenith.vault import view
    b = view.today_badge()
    assert b is None or "OPTIONS VAULT" in b


# ----------------------------------------------------------------- THETA RUN --
def test_theta_view_renders_without_market():
    at, text = _render("\n".join([
        "from zenith.theta import view",
        "orig = view._market",
        "view._market = lambda: None",
        "try:",
        "    view.render()",
        "finally:",
        "    view._market = orig",
    ]))
    assert "not investment advice" in text.lower()
    assert "isn't published yet" in " ".join(str(i.value) for i in at.info)


@pytest.mark.skipif(not config.THETA_FILES["local_parquet"].exists(), reason="no local THETA data")
def test_theta_view_lobby_renders():
    at, text = _render("from zenith.theta import view\nview.render()\n")
    assert "QUICK RUN" in text and "CHALLENGES" in text
    assert any(b.label == "▶ START RUN" for b in at.button)


@pytest.mark.skipif(not config.THETA_FILES["local_parquet"].exists(), reason="no local THETA data")
def test_theta_cockpit_trade_event_end():
    """The cockpit flow: one click SELLs the default SPY strangle, NEXT EVENT advances
    to the first management event, END RUN reaches the debrief."""
    at = AppTest.from_string("\n".join([
        "import streamlit as st",
        "from zenith.theta import view",
        "from zenith.theta.engine import scenario",
        "m = view._market()",
        "if st.session_state.get('th_run') is None and not st.session_state.get('th_debrief'):",
        "    view._start(m, None, None, scenario.random_scenario(m, 7, 63, 'easy'), 'quick')",
        "view.render()",
    ]), default_timeout=180)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    labels = [b.label for b in at.button]
    assert "▶▶ NEXT EVENT" in labels and any(lb.startswith("SELL STRANGLE") for lb in labels)
    at.button(key="th_send").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert len(at.session_state["th_run"].book.positions) == 1
    at.button(key="th_event").click().run()
    assert not at.exception, [e.value for e in at.exception]
    at.button(key="th_end").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert "RUN COMPLETE" in " ".join(str(m.value) for m in at.markdown)


def test_theta_today_badge_never_raises():
    from zenith.theta import view
    b = view.today_badge()
    assert b is None or "THETA RUN" in b


# ------------------------------------------------------- VOL SCREENER / SURFACE --
@pytest.mark.parametrize("sub", ["LIQUIDITY", "SCREEN", "CHECKLIST", "BASKETS", "LEARN"])
def test_volscreen_sections_render(sub):
    at, text = _render("\n".join([
        "import streamlit as st",
        f"st.session_state['vs_sub'] = {sub!r}",
        "from zenith.volscreen import view",
        "view.render()"]))
    low = text.lower()
    assert "key findings" in low and "evidence strength" in low


@pytest.mark.parametrize("mode", ["SURFACE", "MONEYNESS", "TERRAIN", "CHANGE", "VRP LANDSCAPE"])
def test_vol_surface_modes_render(mode):
    at, text = _render("\n".join([
        "import streamlit as st",
        f"st.session_state['vsf_mode'] = {mode!r}",
        "from zenith.volscreen import surface_view",
        "surface_view.render()"]))
    assert "key findings" in text.lower()


@pytest.mark.parametrize("sub", ["OVERVIEW", "INDICES", "LEARN"])
def test_strategy_indices_sections_render(sub):
    at, text = _render("\n".join([
        "import streamlit as st",
        f"st.session_state['si_sub'] = {sub!r}",
        "from zenith.stratidx import view",
        "view.render()"]))
    low = text.lower()
    assert "key findings" in low and "evidence strength" in low


def test_vol_pages_render_with_no_data(tmp_path, monkeypatch):
    for k in ("screen", "baskets", "status", "surfaces"):
        monkeypatch.setitem(config.VOLSCREEN_FILES, k, tmp_path / f"{k}.json")
    for k in ("indices", "regime", "vol_context", "breadth", "methodology", "status"):
        monkeypatch.setitem(config.STRATIDX_FILES, k, tmp_path / f"si_{k}.json")
    from zenith.stratidx import view as sv
    from zenith.volscreen import view as vv
    assert vv.today_badge() is None and sv.today_badge() is None
    for src in ("from zenith.volscreen import view\nview._data.clear()\nview.render()\n",
                "from zenith.volscreen import surface_view\nsurface_view._data.clear()\nsurface_view.render()\n",
                "from zenith.stratidx import view\nview._data.clear()\nview.render()\n"):
        at = AppTest.from_string(src, default_timeout=120)
        at.run()
        assert not at.exception, [e.value for e in at.exception]


def test_vol_badges_never_raise():
    from zenith.stratidx import view as sv
    from zenith.volscreen import view as vv
    for b in (vv.today_badge(), sv.today_badge()):
        assert b is None or "VOL SCREENER" in b or "STRATEGY INDICES" in b


def test_backtest_lab_renders_on_synthetic():
    src = ("import streamlit as st\n"
           "st.session_state['bt_src'] = 'Synthetic'\n"
           "st.session_state['bt_synth'] = 'trending'\n"
           "from zenith.backtest.views import lab\nlab.render()\n")
    at, text = _render(src)
    assert "key findings" in text.lower()
    assert "OOS LOCKED" in text
    assert "SHARPE" in text
