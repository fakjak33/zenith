"""RESEARCH / FUNDLENS — deterministic, committee-ready fund comparisons.

Ported from the standalone FundLens app. Upload Morningstar Advisor Workstation
exports (licensed data: they are parsed in a temp folder that is deleted at once
and never stored), set priorities, explore the ranking and export colour-scaled
comparison workbooks. ``demo.py`` provides a synthetic export for trying it out.
"""
from __future__ import annotations

import copy
import hashlib
import io
import json
import re
import tempfile
import zipfile
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
import yaml

from ..config import THEME as T
from ..ui_kit import rgba
from . import __version__
from .datamode import DATA_ONLY, DATA_ONLY_DESC, DATA_ONLY_NAME, neutral_profile
from .demo import demo_files
from .dictionary import SCORING_HORIZONS, add_user_metric, load_dictionary, norm_label
from .engine import run
from .ingest import NoFundsFound, UnreadableFile, load_dataset
from .profile import BOND_PROFILE, DEFAULT_PROFILE, PROFILE_DIR, list_profiles, load_profile, suggest_profile, to_yaml
from .quality import QualityLog
from .render_xlsx import (CALC_MARK, CALC_NOTE, LAYOUTS, NEUTRAL, PALETTES, _interp, data_output_name, output_name,
                          shortlist_output_name, write_data_workbook, write_shortlist_workbook, write_workbook)
from .results import results_dict  # noqa: F401  (kept for parity with the CLI / skill)
from .view_priorities import CANDIDATES, render_priorities  # noqa: F401  (CANDIDATES re-exported)
from .view_data import render_data
from .view_rolling import current as rolling_current, render_rolling
from .view_shortlists import for_export, lists, set_lists, shortlist_manager

TABS = ["1 · Priorities", "2 · Results", "3 · Data check", "4 · Export", "5 · Rolling returns"]
RAW_RESULT_COLS = {"Ticker", "Fund", "Approved", "Objective"}      # Results-table columns that are not calculated


# --------------------------------------------------------------------------- computation
def _save_uploads(files: list[tuple[str, bytes]], folder: str) -> list[Path]:
    out = []
    for n, b in files:
        p = Path(folder) / Path(n).name
        p.write_bytes(b)
        out.append(p)
    return out


@st.cache_resource(max_entries=12, show_spinner="scoring funds…")
def compute(data: tuple, approved: tuple | None, prof_json: str, require_sol: bool):
    with tempfile.TemporaryDirectory(prefix="fundlens_") as tmp:      # uploads deleted as soon as they are parsed
        paths = _save_uploads(list(data), tmp)
        ap = _save_uploads([approved], tmp)[0] if approved else None
        return run(paths, profile=json.loads(prof_json), approved_path=ap,
                   approved_require_solicitation=require_sol)


@st.cache_resource(max_entries=12)
def inspect(data: tuple):
    log = QualityLog()
    with tempfile.TemporaryDirectory(prefix="fundlens_") as tmp:
        ds = load_dataset(_save_uploads(list(data), tmp), log, load_dictionary())
    return ds, log


def _auto_profile(up_data, ids: list[str]) -> str | None:
    """Pick the Fixed Income profile once per new set of uploads that is mostly bond funds.

    Runs before the Profile selectbox is drawn, so it may set its value. A manual choice is kept until a
    different set of files is uploaded; an automatic bond pick reverts to the default for non-bond uploads.
    Returns the reason text while the automatic pick is in effect."""
    if not up_data or BOND_PROFILE not in ids:
        return None
    files = tuple((f.name, f.getvalue()) for f in up_data)
    key = hashlib.sha1(json.dumps([(n, hashlib.sha1(b).hexdigest()) for n, b in files]).encode()).hexdigest()
    if st.session_state.get("fl_auto_key") != key:
        st.session_state["fl_auto_key"] = key
        if st.session_state.get("fl_profile_id") == DATA_ONLY:      # a manual 'Data only' choice is kept
            st.session_state["fl_auto_why"] = None
            return None
        try:
            suggested, why = suggest_profile(inspect(files)[0].df)
        except (NoFundsFound, UnreadableFile):
            suggested, why = DEFAULT_PROFILE, ""                    # the page reports the error further down
        if suggested == BOND_PROFILE:
            st.session_state["fl_profile_id"] = BOND_PROFILE
            st.session_state["fl_auto_why"] = why
        else:
            if st.session_state.get("fl_auto_why") and st.session_state.get("fl_profile_id") == BOND_PROFILE:
                st.session_state["fl_profile_id"] = DEFAULT_PROFILE if DEFAULT_PROFILE in ids else ids[0]
            st.session_state["fl_auto_why"] = None
    if st.session_state.get("fl_profile_id") != BOND_PROFILE:
        st.session_state["fl_auto_why"] = None                       # user moved off the automatic pick
    return st.session_state.get("fl_auto_why")


# --------------------------------------------------------------------------- styling helpers
def heat_css(v, palette="standard", neutral=False):
    if v is None or pd.isna(v):
        return f"background-color:{T.raised};color:{T.faint}"
    stops = NEUTRAL if neutral else PALETTES[palette]
    return f"background-color:#{_interp(stops, float(v))};color:#000"


def style_ranking(df: pd.DataFrame, score_cols: list[str], palette: str):
    sty = df.style
    for c in score_cols:
        if c in df:
            sty = sty.map(lambda v: heat_css(v, palette), subset=[c])
    if "Coverage" in df:
        sty = sty.map(lambda v: heat_css(None if pd.isna(v) else v * 100, palette), subset=["Coverage"])
    fmt = {c: "{:.1f}" for c in score_cols if c in df}
    fmt.update({"Coverage": "{:.0%}", "Rank": "{:.0f}"})
    return sty.format(fmt, na_rep="—")


def recency_flags(c) -> pd.Series:
    if "recency_skew" not in c.df:
        return pd.Series("", index=c.df.index)
    thr = float(c.prof["recency"]["surge_flag"])
    return c.df["recency_skew"].map(lambda v: "Recent surge" if pd.notna(v) and v >= thr else
                                    ("Recent slump" if pd.notna(v) and v <= -thr else ""))


def render() -> None:
    # --------------------------------------------------------------------------- inputs
    with st.container(border=True):
        st.caption(f"Deterministic fund comparison workbooks · v{__version__} · files are parsed in a temp folder and "
                   "deleted immediately — nothing you upload is stored or sent anywhere.")
        i1, i2, i3 = st.columns([1.3, 1, 1])
        up_data = i1.file_uploader("Morningstar export(s)", type=["xlsx", "xls", "xlsm", "csv"], accept_multiple_files=True,
                                   help="Upload every data-set file for the list at once (Basics, Returns, Risk, Annual Returns, "
                                        "Sectors, Equity Portfolio, Medalist...) - they are merged by ticker. "
                                        "Funds in rows or columns, stacked blocks and several files are all handled.")
        up_appr = i1.file_uploader("Approved funds list (optional)", type=["xlsx", "xls", "xlsm", "csv"],
                                   help="Any sheet with a Ticker column. Footer and disclaimer rows are ignored.")
        use_sample = False
        if not up_data:
            use_sample = i2.toggle("Try it with synthetic demo data", value=True, key="fl_demo",
                                   help="A seeded, made-up Mid-Cap Value ETF export and approved list — no real funds.")
        profs = [{"id": DATA_ONLY, "name": DATA_ONLY_NAME, "description": DATA_ONLY_DESC}] + list_profiles()
        names = {p["id"]: p["name"] for p in profs}
        ids = list(names)
        st.session_state.setdefault("fl_profile_id", DEFAULT_PROFILE if DEFAULT_PROFILE in ids else ids[0])
        auto_why = _auto_profile(up_data, ids)           # may switch fl_profile_id before the selectbox is drawn
        pid = i2.selectbox("Profile", ids, format_func=lambda k: names[k], key="fl_profile_id",
                           help="Preset weights and directions for the sleeve you are comparing. Adjust on the Priorities "
                                "tab. 'Data only' shows the upload as it is, with no scoring.")
        if auto_why and pid == BOND_PROFILE:
            i2.caption(f":blue[Selected automatically: {auto_why}. Change it here if needed.]")
        i2.caption(next(p["description"] for p in profs if p["id"] == pid))
        up_prof = i3.file_uploader("...or load a saved profile (.yaml)", type=["yaml", "yml"])
        palette = i3.radio("Colour palette", ["standard", "colorblind"], horizontal=True, key="fl_palette",
                           format_func=lambda x: "Red-Yellow-Green" if x == "standard" else "Colour-blind safe")

    if up_data:
        data_files = tuple((f.name, f.getvalue()) for f in up_data)
    elif use_sample:
        demo_data, demo_appr = demo_files()
        data_files = (demo_data,)
    else:
        data_files = ()
    appr_file = (up_appr.name, up_appr.getvalue()) if up_appr else (demo_appr if use_sample else None)

    if not data_files:
        st.info("Upload one or more Morningstar Advisor Workstation exports above to begin, or switch on the demo data. "
                "Rolling returns work on their own: upload a Hypothetical export below.")
        with st.container(border=True):
            render_rolling(None, palette, heat_css)
        return
    if use_sample:
        st.caption(":orange[DEMO DATA — synthetic funds, for exploring the tool only.]")

    # --------------------------------------------------------------------------- profile state
    raw_prof = yaml.safe_load(up_prof.getvalue()) if up_prof else None
    saved_lists = raw_prof.pop("shortlists", None) if isinstance(raw_prof, dict) else None
    data_only = (pid == DATA_ONLY and not up_prof) or (isinstance(raw_prof, dict) and raw_prof.get("mode") == "data_only")
    base = load_profile(raw_prof if up_prof else DEFAULT_PROFILE if pid == DATA_ONLY else pid)
    base_key = f"{base['id']}:{hashlib.sha1(json.dumps(base, sort_keys=True).encode()).hexdigest()[:8]}"
    if st.session_state.get("fl_base_key") != base_key:
        st.session_state["fl_base_key"] = base_key
        st.session_state["fl_prof"] = copy.deepcopy(base)
        if saved_lists:                       # shortlists saved in an uploaded profile .yaml
            set_lists(saved_lists)
    prof = st.session_state["fl_prof"]
    d = load_dictionary()
    try:
        ds, ds_log = inspect(data_files)
    except (NoFundsFound, UnreadableFile) as exc:
        st.error(str(exc))
        return
    present = set(ds.df.columns)


    def metric_available(mid: str) -> bool:
        m = d.by_id.get(mid)
        if m is None:
            return False
        if m.derived:
            return True
        if m.horizons:
            return any(f"{mid}_{h}" in present for h in SCORING_HORIZONS)
        return mid in present


    tab_pri, tab_res, tab_data, tab_exp, tab_roll = st.tabs(TABS, key="fl_tab", on_change="rerun")

    # =========================================================================== 1. Priorities
    with tab_pri:     # always drawn (cheap) so its widgets keep their values on every tab
        if data_only:
            prof_for_run = neutral_profile(base)
            st.subheader("Data only — no scoring")
            st.info("Nothing is weighted, screened, scored or ranked in this mode. Open **Results** to sort, filter and "
                    "colour-code every metric in your upload, build shortlists there, and download a filterable "
                    "workbook from **Export**. Pick a profile in the Profile list above to rank the funds instead.")
        else:
            prof_for_run = render_priorities("fl_" + base_key, base, prof, d, ds, metric_available)

    if not (tab_res.open or tab_data.open or tab_exp.open or tab_roll.open):
        return        # scoring runs only when a tab that shows it is open

    # =========================================================================== compute
    require_sol = False
    comps = compute(data_files, appr_file, json.dumps(prof_for_run, default=str), require_sol)  # keep pillar order
    by_kind = {c.kind: c for c in comps}

    if tab_res.open:
        with tab_res:
            if data_only:
                _data_results_tab(by_kind, palette)
            else:
                _results_tab(by_kind, d, palette)
    if tab_data.open:
        with tab_data:
            _data_check_tab(by_kind["full"], ds)
    if tab_exp.open:
        with tab_exp:
            if data_only:
                _export_data_tab(comps, prof_for_run, palette)
            else:
                _export_tab(comps, prof_for_run, palette)
    if tab_roll.open:
        with tab_roll:
            render_rolling(by_kind["full"], palette, heat_css)


def _scatter(c, d) -> None:
    """Risk / return scatter; works for any list size (short lists use a lower data threshold)."""
    s = c.scores
    min_pts = max(1, min(5, len(c.df)))
    num_cols = [x for x in c.df.columns if any(x.startswith(p) for p in
                ("nav_ret_", "sharpe_", "sortino_", "std_dev_", "down_capture_", "up_capture_", "alpha_",
                 "beta_", "r_squared_", "capture_spread_")) and c.df[x].notna().sum() >= min_pts]
    if not num_cols:
        st.caption("Not enough return / risk data in this upload to draw the scatter chart.")
        return
    default_x = next((x for x in ("std_dev_5y", "std_dev_3y") if x in num_cols), num_cols[0])
    default_y = next((x for x in ("nav_ret_5y", "nav_ret_3y") if x in num_cols), num_cols[0])
    xa = st.selectbox("X axis", num_cols, num_cols.index(default_x), format_func=d.column_label, key="fl_xa")
    ya = st.selectbox("Y axis", num_cols, num_cols.index(default_y), format_func=d.column_label, key="fl_ya")
    pdf = pd.DataFrame({"Ticker": c.df.index, "Fund": c.df["name"], "x": pd.to_numeric(c.df[xa], errors="coerce"),
                        "y": pd.to_numeric(c.df[ya], errors="coerce"),
                        "AUM": pd.to_numeric(c.df.get("aum"), errors="coerce"),
                        "Composite": s.adjusted, "Rank": s.rank, "Tier": s.tier}).dropna(subset=["x", "y"])
    base_c = alt.Chart(pdf).encode(
        x=alt.X("x:Q", title=d.column_label(xa), scale=alt.Scale(zero=False)),
        y=alt.Y("y:Q", title=d.column_label(ya), scale=alt.Scale(zero=False)),
        tooltip=["Ticker", "Fund", alt.Tooltip("x:Q", title=d.column_label(xa), format=".2f"),
                 alt.Tooltip("y:Q", title=d.column_label(ya), format=".2f"),
                 alt.Tooltip("Composite:Q", format=".1f"), "Rank:Q", "Tier", alt.Tooltip("AUM:Q", format=",.0f")])
    pts = base_c.mark_circle(opacity=0.85, stroke=T.line, strokeWidth=0.4).encode(
        size=alt.Size("AUM:Q", scale=alt.Scale(range=[30, 900]), legend=None),
        color=alt.Color("Composite:Q", scale=alt.Scale(domain=[20, 50, 80], range=[T.coral, T.amber, T.teal]),
                        legend=alt.Legend(title="Composite")))
    lbl = base_c.transform_filter(alt.datum.Rank <= 10).mark_text(dx=9, dy=-7, fontSize=10, color=T.text).encode(text="Ticker")
    st.altair_chart((pts + lbl).properties(height=430), width="stretch")


# =========================================================================== 2. Results
def _results_tab(by_kind: dict, d, palette: str) -> None:
    kinds = list(by_kind)
    kind = st.radio("Universe", kinds, horizontal=True,
                    format_func={"full": "All funds", "approved": "Approved only (re-ranked)"}.get) if len(kinds) > 1 else kinds[0]
    c = by_kind[kind]
    s, dg = c.scores, c.diag
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Funds ranked", int(s.rank.notna().sum()))
    m2.metric("Screened out", len(c.excluded))
    m3.metric("Tier 1", int((s.tier == "Tier 1").sum()))
    m4.metric("Robust leaders", int(dg.robust.sum()))
    m5.metric("Returns as of", str(c.asof))

    pl = [s.pillar_labels[p] for p in s.pillar_weights]
    tab = pd.DataFrame({
        "Rank": s.rank, "Tier": s.tier, "Ticker": c.df.index, "Fund": c.df["name"].fillna("(name not captured)"),
        **({"Approved": c.approved_flag.map({True: "Yes", False: ""})} if c.approved_flag is not None and kind == "full" else {}),
        "Composite": s.adjusted, "Raw": s.raw, "Coverage": s.coverage,
        **{s.pillar_labels[p]: s.pillar_scores[p] for p in s.pillar_weights},
        "Breadth": dg.breadth, "Robust": dg.robust.map({True: "Yes", False: ""}), "Weakest": dg.weakest,
        "Recency": recency_flags(c),
        "Hot themes": pd.Series({t: ", ".join(c.recency.get("fund_hot", {}).get(t, [])) for t in c.df.index}),
        "Rank (recency off)": c.recency.get("rank_off"),
        "Objective": c.df.get("objective"),
    }).loc[s.order]
    f1, f2 = st.columns([1, 3])
    tiers = f1.multiselect("Tier filter", sorted(tab["Tier"].unique()), key="fl_tierf")
    q = f2.text_input("Search ticker / name", key="fl_q")
    view = tab
    if tiers:
        view = view[view["Tier"].isin(tiers)]
    if q:
        view = view[view["Ticker"].str.contains(q, case=False) | view["Fund"].astype(str).str.contains(q, case=False)]
    calc = [h for h in view.columns if h not in RAW_RESULT_COLS]
    st.dataframe(style_ranking(view, ["Composite", "Raw"] + pl, palette), width="stretch", hide_index=True,
                 height=min(38 * (len(view) + 1), 620),
                 column_config={h: st.column_config.Column(label=f"{h} {CALC_MARK}", help="Calculated by FundLens")
                                for h in calc})
    st.caption(f":violet[{CALC_NOTE}]")

    shortlist_manager(by_kind["full"], palette, heat_css)
    sl = next((x["tickers"] for x in lists() if x["tickers"]), [])

    st.markdown("##### Visualise")
    v1, v2 = st.columns([1.3, 1])
    with v1:
        _scatter(c, d)
    with v2:
        top3 = [t for t in s.order if pd.notna(s.rank[t])][:3]
        pick = st.multiselect("Compare pillar profiles", list(tab["Ticker"]), default=[t for t in sl if t in set(tab["Ticker"])][:5] or top3, max_selections=6,
                              key=f"fl_pp:{kind}")
        if pick:
            long = pd.DataFrame([{"Ticker": t, "Pillar": s.pillar_labels[p], "Score": s.pillar_scores.at[t, p]}
                                 for t in pick for p in s.pillar_weights]).dropna()
            ch = alt.Chart(long).mark_bar().encode(
                y=alt.Y("Pillar:N", sort=pl, title=None), x=alt.X("Score:Q", scale=alt.Scale(domain=[0, 100])),
                yOffset="Ticker:N", color=alt.Color("Ticker:N", scale=alt.Scale(range=list(T.cat))),
                tooltip=["Ticker", "Pillar", alt.Tooltip("Score:Q", format=".1f")])
            rule = alt.Chart(pd.DataFrame({"x": [50]})).mark_rule(strokeDash=[4, 3], color=T.muted).encode(x="x:Q")
            st.altair_chart((ch + rule).properties(height=430), width="stretch")

    th = c.recency.get("themes")
    if th is not None and not th.empty:
        hot = th[th["flag"] != ""]
        with st.expander(f"Theme scan - {len(hot)} flagged theme(s) / tilt(s) with an outlier latest year",
                         expanded=bool((th["flag"] == "Hot year").any())):
            st.caption("Groups compared with this comparison's median. 'Hot year' = strong latest year that is unusual for "
                       "the group (may be skewing rankings); 'Persistent leader' = strong now and in the prior 2 years.")
            show = th.rename(columns={"dimension": "Dimension", "group": "Group", "n": "Funds", "flag": "Flag",
                                      "median_1y": "Median 1Y %", "excess_1y": "1Y excess", "excess_ytd": "YTD excess",
                                      "excess_prior": "Prior 2Y excess", "median_skew": "Median skew",
                                      "top_quintile_off": "Top-20% (recency off)", "top_quintile_now": "Top-20% (now)",
                                      "avg_rank_change": "Avg rank chg", "tickers": "Funds in group"})
            def _fl(v):
                return {"Hot year": f"background-color:{rgba(T.coral, 0.35)}",
                        "Cold year": f"background-color:{rgba(T.cyan, 0.35)}",
                        "Persistent leader": f"background-color:{rgba(T.teal, 0.35)}"}.get(v, "")
            st.dataframe(show.style.map(_fl, subset=["Flag"]).format(
                {c_: "{:+.1f}" for c_ in ("1Y excess", "YTD excess", "Prior 2Y excess", "Median skew", "Avg rank chg")}
                | {"Median 1Y %": "{:.1f}"}, na_rep="—"), hide_index=True, width="stretch", height=360)

    with st.expander("Lens leaders (top 3 within each group)"):
        if not c.leaders.empty:
            ldr = c.leaders.copy()
            ldr["Fund"] = ldr["ticker"].map(c.df["name"])
            ldr["Composite"] = ldr["ticker"].map(s.adjusted).round(1)
            ldr["Overall rank"] = ldr["ticker"].map(s.rank)
            st.dataframe(ldr.rename(columns={"lens": "Lens", "group": "Group", "group_n": "n", "within_rank": "Within",
                                             "ticker": "Ticker"}), hide_index=True, width="stretch")


def _data_results_tab(by_kind: dict, palette: str) -> None:
    kinds = list(by_kind)
    kind = st.radio("Universe", kinds, horizontal=True, key="fl_dv_kind",
                    format_func={"full": "All funds", "approved": "Approved only"}.get) if len(kinds) > 1 else kinds[0]
    render_data(by_kind[kind], palette, heat_css)
    shortlist_manager(by_kind["full"], palette, heat_css, data_only=True)


# =========================================================================== 3. Data check
def _data_check_tab(c, ds) -> None:
    st.subheader("What was read")
    a, b = st.columns(2)
    with a:
        st.write("**Files**")
        for n, h in c.meta["files"].items():
            st.write(f"- `{n}` · sha {h}")
        if ds.pages:
            st.dataframe(pd.DataFrame([{"Data set": p["kind"], "File": p["file"], "Print date": p.get("print_date"),
                                        "Funds": len(p["tickers"]), "Benchmark values": p.get("bench", 0)}
                                       for p in ds.pages]), hide_index=True, width="stretch")
        else:
            for lay in ds.layouts:
                st.write(f"- {lay}")
        st.write(f"**Funds:** {c.meta['n_input']} · **Returns basis:** {c.meta['returns_basis']} · **As of:** {c.asof}")
    with b:
        sev = pd.DataFrame([{"Severity": e.severity, "Area": e.area, "Ticker": e.ticker, "Message": e.message}
                            for e in c.log.sorted()])
        st.write("**Data quality log**")
        st.dataframe(sev, hide_index=True, width="stretch", height=260)

    st.markdown("##### Unmapped labels")
    if not ds.unmapped:
        st.success("Every label in the export matched the metric dictionary.")
    else:
        st.caption("These labels are kept in Original Data but not used. Map one here to make it permanent "
                   "(saved to zenith/fundlens/metrics_user.yaml), or ask the Claude Code skill `/fund-compare` to propose mappings.")
        with st.form("fl_map"):
            lab = st.selectbox("Label", ds.unmapped)
            m1_, m2_, m3_, m4_ = st.columns(4)
            name = m1_.text_input("Display name", value=lab.title())
            kind_ = m2_.selectbox("Type", ["directional", "characteristic", "text"])
            direction = m3_.selectbox("Good direction", ["higher", "lower", "none"])
            fmt = m4_.selectbox("Format", ["ratio", "pct", "int", "money_mm", "num", "text"])
            if st.form_submit_button("Save mapping"):
                mid = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
                add_user_metric({"id": mid, "label": name, "kind": kind_, "direction": direction, "format": fmt,
                                 "patterns": [re.escape(norm_label(lab))],
                                 "description": f"User mapping of Morningstar label '{lab}'."})
                st.cache_resource.clear()
                st.success(f"Mapped '{lab}' -> {mid}. Add it to a pillar on the Priorities tab to score it.")
                st.rerun()

    if c.audit is not None:
        st.markdown("##### Approval audit")
        st.dataframe(c.audit, hide_index=True, width="stretch", height=300)
    if c.excluded:
        st.markdown("##### Screened out")
        st.dataframe(pd.DataFrame(c.excluded), hide_index=True, width="stretch")


# =========================================================================== 4. Export
def _export_data_tab(comps: list, prof_for_run: dict, palette: str) -> None:
    st.subheader("Generate the data workbook")
    st.caption("Data only - no scores or ranks. One 'Data' tab with every metric, funds down the side, colour-coded and "
               "sortable with Excel filters; plus your shortlist tabs, rolling returns (if loaded), the original export, "
               "Metric Guide, Methodology and Data Quality. Colours are baked in, so it looks the same in Google Sheets, "
               "Excel and LibreOffice.")
    full = next(c for c in comps if c.kind == "full")
    sls = for_export(set(full.df.index))
    combined = st.toggle("Add a combined tab (every shortlisted fund together)", key="fl_combined",
                         disabled=len(sls) < 2)
    roll = rolling_current(full)
    if roll is not None:
        st.caption(f"Rolling returns: {len(roll.labels)} fund(s) will be added as Rolling Returns / Rolling Series / "
                   "Monthly Returns tabs.")
    st.caption(("Shortlists: " + " · ".join(f"**{x['name']}** ({len(x['tickers'])} funds)" for x in sls)) if sls else
               "No shortlists yet - add them on the Results tab.")
    st.caption("Files: " + ", ".join(f"`{data_output_name(c)}`" for c in comps))
    if st.button("Build data workbook", type="primary", key="fl_build_data"):
        with st.spinner("Writing workbook..."):
            tmp = Path(tempfile.mkdtemp(prefix="fundlens_out_"))
            paths = [write_data_workbook(c, tmp, palette, shortlists=sls, combined=combined, rolling=roll)
                     for c in comps]
            st.session_state["fl_export_data"] = [(p.name, p.read_bytes()) for p in paths]
    for n, b in st.session_state.get("fl_export_data") or []:
        st.download_button(f"Download {n}", b, n, key=f"fl_dl_data:{n}", type="primary")
    yaml_txt = to_yaml(dict(prof_for_run, mode="data_only", shortlists=sls))
    st.download_button("Download shortlists (.yaml)", yaml_txt, "data_only.yaml", key="fl_dl_yaml_data",
                       help="Load it later with '...or load a saved profile' to reopen Data only mode with every shortlist.")


def _zip(paths: list[Path], extra: dict[str, str]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for p in paths:
            z.write(p, p.name)
        for n, txt in extra.items():
            z.writestr(n, txt)
    return buf.getvalue()


def _export_tab(comps: list, prof_for_run: dict, palette: str) -> None:
    st.subheader("Generate workbooks")
    st.caption("Colours are baked in, so the workbooks look the same in Google Sheets (upload to Drive -> Open with "
               "Google Sheets), Excel and LibreOffice.")
    layout = st.radio("Table layout", list(LAYOUTS), horizontal=True, key="fl_layout",
                      format_func={"metrics_down": "Metrics down the side, tickers across (scroll down)",
                                   "funds_down": "Funds down the side (sortable with Excel filters)"}.get,
                      help="Only where cells go changes - every value and colour is identical in both layouts. "
                           "Shortlist tabs always list metrics down the side.")
    full = next(c for c in comps if c.kind == "full")
    sls = for_export(set(full.df.index))
    combined = st.toggle("Add a combined tab (every shortlisted fund together)", key="fl_combined",
                         disabled=len(sls) < 2, help="Useful to see a requested list next to the composite standouts.")
    yaml_txt = to_yaml(dict(prof_for_run, shortlists=sls))
    roll = rolling_current(full)
    if roll is not None:
        st.caption(f"Rolling returns: {len(roll.labels)} fund(s) will be added as Rolling Returns / Rolling Series / "
                   "Monthly Returns tabs (set up on the Rolling returns tab).")
    if sls:
        st.caption("Shortlists: " + " · ".join(f"**{x['name']}** ({len(x['tickers'])} funds"
                                               + (f", {len(x['metrics'])} metrics)" if x["metrics"] else ")")
                                               for x in sls))
    else:
        st.caption("No shortlists yet - add them on the Results tab.")

    e1, e2 = st.columns(2)
    with e1:
        st.markdown("**Full workbooks**")
        st.caption("All tabs" + (" plus your shortlist tabs" if sls else "") + ": "
                   + ", ".join(f"`{output_name(c)}`" for c in comps))
        if st.button("Build workbooks", type="primary", key="fl_build"):
            with st.spinner("Writing workbooks..."):
                tmp = Path(tempfile.mkdtemp(prefix="fundlens_out_"))
                paths = [write_workbook(c, tmp, palette, layout, shortlists=sls, combined=combined, rolling=roll)
                         for c in comps]
                st.session_state["fl_export"] = {"zip": _zip(paths, {f"{prof_for_run['id']}.yaml": yaml_txt}),
                                                 "files": [(p.name, p.read_bytes()) for p in paths]}
    with e2:
        st.markdown("**Shortlist workbook**")
        st.caption("Only the shortlist tabs (focused metrics, tickers across) + Metric Guide, Methodology and "
                   f"Data Quality: `{shortlist_output_name(full)}`")
        if st.button("Build shortlist workbook", key="fl_build_sl", disabled=not (sls or roll)):
            with st.spinner("Writing shortlist workbook..."):
                tmp = Path(tempfile.mkdtemp(prefix="fundlens_out_"))
                p = write_shortlist_workbook(full, tmp, sls, palette, combined, roll)
                st.session_state["fl_export_sl"] = (p.name, p.read_bytes())
    exp = st.session_state.get("fl_export")
    if exp:
        st.download_button("Download all (.zip)", exp["zip"], "FundLens workbooks.zip", type="primary", key="fl_dl_zip")
        for n, b in exp["files"]:
            st.download_button(f"Download {n}", b, n, key=f"fl_dl:{n}")
    sl_exp = st.session_state.get("fl_export_sl")
    if sl_exp:
        st.download_button(f"Download {sl_exp[0]}", sl_exp[1], sl_exp[0], key="fl_dl_sl", type="primary")
    st.download_button("Download profile + shortlists (.yaml)", yaml_txt, f"{prof_for_run['id']}.yaml",
                       key="fl_dl_yaml", help="Load it later with '...or load a saved profile' to restore the "
                                              "settings and every shortlist.")
