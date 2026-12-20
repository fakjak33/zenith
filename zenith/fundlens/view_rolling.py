"""FUNDLENS · Rolling returns tab (Morningstar Hypothetical monthly-return exports).

Uploaded files are parsed in a temp folder that is deleted at once (same as the main exports). Their bytes are
kept in this browser session only, so the result survives switching tabs and reaches the Export tab. The tab also
works with no comparison export loaded (``c`` is None): funds are then shown by name and the rolling workbook
can be downloaded on its own.

The only outside request is the 3-month T-bill series from FRED (a public CSV; no fund data is sent).
"""
from __future__ import annotations

import csv
import hashlib
import io
import re
import tempfile
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

from ..config import THEME as T
from . import report as rp
from . import rolling_rank as rr
from . import view_rolling_charts as ch
from .render_xlsx import CALC_NOTE, rolling_cols, rolling_output_name, write_rolling_workbook
from .rolling import DEFAULT_WINDOWS, Hypo, Rolling, analyse, load_hypo, match_tickers
from .rolling_stats import METHOD, tbill_monthly
from .view_shortlists import _add as add_shortlist, metrics_down_frame, show_metrics_down

FILES, MAP, WINDOWS, PERIOD = "fl_roll_files", "fl_roll_map", "fl_roll_windows", "fl_roll_period"
BENCH, RF_MODE, RF_FIXED = "fl_roll_bench", "fl_roll_rf", "fl_roll_rf_fixed"
FOCUS, REPORT = "fl_roll_focus", "fl_roll_report"
WINDOW_CHOICES = [12, 24, 36, 60, 120]
FRED_CSV = "https://fred.stlouisfed.org/graph/fredgraph.csv"
FRED_ID = "TB3MS"
RF_FRED, RF_FIX = "fred", "fixed"
GROUPS = {"Rolling windows": "rolling return", "Return and risk": "Monthly returns", "Risk-adjusted": "Risk-adjusted",
          "Tails and shape": "Tails", "Vs benchmark": "Relative to"}


@st.cache_resource(max_entries=6, show_spinner="reading monthly returns…")
def parse(files: tuple) -> Hypo:
    with tempfile.TemporaryDirectory(prefix="fundlens_") as tmp:      # deleted as soon as it is parsed
        paths = []
        for n, b in files:
            p = Path(tmp) / Path(n).name
            p.write_bytes(b)
            paths.append(p)
        return load_hypo(paths)


def _safe_parse(files: tuple) -> tuple[Hypo | None, str | None]:
    """(parsed export, None) or (None, message) - a broken file must never take the whole page down."""
    try:
        return parse(files), None
    except Exception as exc:                       # noqa: BLE001  (shown to the user, other tabs keep working)
        return None, f"The monthly-return file(s) could not be read: {exc}"


# --------------------------------------------------------------------------- risk-free (FRED, free, no key)
@st.cache_data(ttl=6 * 3600, show_spinner="fetching 3-month T-bill rates (FRED)…")
def _fred_tbill() -> list[dict]:
    """TB3MS observations. Raises on failure so a failed fetch is not cached."""
    resp = requests.get(FRED_CSV, params={"id": FRED_ID}, timeout=15)
    resp.raise_for_status()
    rows = list(csv.reader(io.StringIO(resp.text)))[1:]
    pts = [{"date": a, "value": float(b)} for a, b, *_ in rows if b not in (".", "")]
    if not pts:
        raise ValueError("FRED returned no observations")
    return pts


def risk_free() -> tuple[pd.Series | None, float, str, str | None]:
    """(monthly risk-free %, fixed annual fallback %, source label, warning or None) from the tab's settings."""
    fixed = float(st.session_state.get(RF_FIXED, 0.0) or 0.0)
    if st.session_state.get(RF_MODE, RF_FRED) == RF_FIX:
        return None, fixed, f"fixed {fixed:.2f}% a year", None
    try:
        return tbill_monthly(_fred_tbill()), fixed, "FRED TB3MS (3-month T-bill)", None
    except Exception as exc:                       # noqa: BLE001  (network down, FRED changed, ...)
        return None, fixed, f"fixed {fixed:.2f}% a year (FRED unavailable)", (
            f"3-month T-bill rates could not be fetched from FRED ({str(exc)[:120]}). Using the fixed rate of "
            f"{fixed:.2f}% a year instead - set it under Risk-free rate, or try again later.")


# --------------------------------------------------------------------------- state
def _tickers(h: Hypo, c) -> dict[str, str | None]:
    """Saved assignments, else an exact name match against the comparison."""
    saved = st.session_state.setdefault(MAP, {})
    guess = match_tickers(h.funds, c.df["name"]) if c is not None else {}
    return {f.name: (saved[f.name] or None) if f.name in saved else guess.get(f.name) for f in h.funds}


def _bench(h: Hypo) -> str | None:
    b = st.session_state.get(BENCH) or None
    return b if b in {f.name for f in h.funds} else None


def _focus(h: Hypo) -> list[str]:
    """Fund names the user chose to focus on (empty = all), limited to funds in the current upload."""
    names = {f.name for f in h.funds} - {_bench(h)}
    return [n for n in st.session_state.get(FOCUS, []) if n in names]


def _analyse(h: Hypo, c, windows) -> tuple[Rolling, str | None]:
    rf, fixed, src, warn = risk_free()
    r = analyse(h, _tickers(h, c), windows, st.session_state.get(PERIOD, "common"), rf=rf, rf_fixed=fixed,
                rf_source=src, bench=_bench(h), only=_focus(h) or None)
    return r, warn


def current(c) -> Rolling | None:
    """The rolling analysis as currently configured (used by the Export tab), or None."""
    files = st.session_state.get(FILES)
    if not files:
        return None
    h, _ = _safe_parse(files)
    if h is None or not h.funds:
        return None
    return _analyse(h, c, tuple(sorted(st.session_state.get(WINDOWS, DEFAULT_WINDOWS))) or (12,))[0]


def _cb_clear() -> None:
    for k in (FILES, MAP, BENCH, FOCUS, REPORT, "fl_roll_f"):
        st.session_state.pop(k, None)


def _cb_focus_all() -> None:
    st.session_state[FOCUS] = []
    st.session_state["fl_roll_f"] = []


def _cb_sync(src: str, dst: str) -> None:
    st.session_state[dst] = st.session_state[src]


_BASIS = re.compile(r"\((market|nav)\s+returns?\)\s*$", re.I)


def _basis_note(h: Hypo) -> str | None:
    """ETF exports are usually on market-price returns, mutual funds on NAV returns: say so when both appear."""
    kinds = {m.group(1).lower() for m in (_BASIS.search(f.name) for f in h.funds) if m}
    if kinds == {"market", "nav"}:
        return ("Return bases differ: some series are market-price returns (typically ETFs), others NAV returns "
                "(mutual funds). Both are total returns, so they are compared as they are; a small premium or "
                "discount effect can remain in the ETFs' figures.")
    return None


# --------------------------------------------------------------------------- page
def render_rolling(c, palette: str, heat_css) -> None:
    st.subheader("Rolling returns")
    st.caption("For a narrowed list (Morningstar exports up to 10 funds at a time): in Advisor Workstation run a "
               "Hypothetical and export the **Returns** report (monthly returns, one sheet per fund). ETFs, mutual "
               "funds or both; add an index ETF to use as the benchmark. Upload one or several exports together. "
               "Parsed in a temp folder and deleted immediately; nothing is stored.")
    up = st.file_uploader("Hypothetical export(s)", type=["xls", "xlsx", "xlsm", "csv"], accept_multiple_files=True,
                          key="fl_roll_up")
    if up:
        files = tuple(sorted((f.name, f.getvalue()) for f in up))
        if files != st.session_state.get(FILES):
            st.session_state[FILES] = files
    files = st.session_state.get(FILES)
    if not files:
        st.info("No monthly-return file loaded yet. Rolling statistics and distributions appear here and as Rolling "
                "tabs in the workbooks; they never change the composite scores.")
        return
    l1, l2 = st.columns([4, 1])
    l1.caption("Loaded: " + ", ".join(f"`{n}`" for n, _ in files))
    l2.button("Clear rolling data", key="fl_roll_clear", on_click=_cb_clear, type="tertiary")

    h, err = _safe_parse(files)
    if h is None:
        st.error(err)
        return
    for e in (e for e in h.log.sorted() if e.severity == "error"):
        st.error(e.message)
    for e in (e for e in h.log.sorted() if e.severity == "warning"):
        st.warning(e.message)
    if not h.funds:
        return
    checked = h.checks.dropna(subset=["ok"]) if not h.checks.empty else h.checks
    if len(checked) and checked["ok"].all():
        st.success(f"Accuracy check passed: {int(checked['periods_checked'].sum())} calendar-year and quarterly "
                   f"returns printed in the export were reproduced from the monthly returns for all {len(checked)} "
                   f"fund(s) (largest difference {checked['max_diff_pts'].max():.1e} pts).")
    note = _basis_note(h)
    if note:
        st.caption(note)

    # ---- fund -> ticker
    tick = _tickers(h, c)
    options = [""] + (list(c.ranked) if c is not None else [])
    rows = [{"Fund (as exported)": f.name, "Ticker": tick.get(f.name) or "",
             "From": str(f.monthly.dropna().index.min()), "To": str(f.monthly.dropna().index.max()),
             "Months": int(f.monthly.notna().sum())} for f in h.funds]
    ekey = "fl_roll_ed:" + hashlib.sha1("|".join(f.name for f in h.funds).encode()).hexdigest()[:8]

    def _commit():
        saved = st.session_state.setdefault(MAP, {})
        for i, chg in st.session_state[ekey]["edited_rows"].items():
            if "Ticker" in chg:
                saved[h.funds[int(i)].name] = chg["Ticker"] or ""

    with st.expander("Funds and tickers", expanded=c is not None and any(not v for v in tick.values()),
                     key="fl_roll_map_exp"):
        if c is None:
            st.caption("No comparison export loaded, so funds are shown by name. Load the Morningstar comparison "
                       "export above to line them up with tickers.")
        else:
            st.caption("Tickers are matched on the exact fund name; pick one where it is blank so the fund lines up "
                       "with its ticker in the workbook (optional - unmatched funds are shown by name).")
        st.data_editor(pd.DataFrame(rows), key=ekey, on_change=_commit, hide_index=True, width="stretch",
                       disabled=["Fund (as exported)", "From", "To", "Months"] + (["Ticker"] if c is None else []),
                       column_config={"Ticker": st.column_config.SelectboxColumn(options=options)})

    # ---- settings
    st.session_state.setdefault(WINDOWS, list(DEFAULT_WINDOWS))
    st.session_state.setdefault(PERIOD, "common")
    st.session_state.setdefault(RF_MODE, RF_FRED)
    st.session_state.setdefault(RF_FIXED, 0.0)
    for w_key, src in (("fl_roll_w", WINDOWS), ("fl_roll_p", PERIOD), ("fl_roll_rfm", RF_MODE),
                       ("fl_roll_rfx", RF_FIXED)):            # widget keys are dropped on tabs that are not drawn
        if w_key not in st.session_state:
            v = st.session_state[src]
            st.session_state[w_key] = list(v) if isinstance(v, list) else v
    names = [f.name for f in h.funds]
    if st.session_state.get(BENCH) not in names:
        st.session_state[BENCH] = ""
    if st.session_state.get("fl_roll_b") not in [""] + names:
        st.session_state["fl_roll_b"] = st.session_state[BENCH]
    s1, s2 = st.columns([1.2, 2])
    s1.multiselect("Rolling windows (months)", WINDOW_CHOICES, key="fl_roll_w", on_change=_cb_sync,
                   args=("fl_roll_w", WINDOWS))
    s2.radio("Period", ["common", "own"], key="fl_roll_p", horizontal=True, on_change=_cb_sync,
             args=("fl_roll_p", PERIOD),
             format_func={"common": "Common period (all funds, same months - fair comparison)",
                          "own": "Each fund's full history"}.get)
    b1, b2, b3 = st.columns([1.6, 1.2, 0.8])
    label_of = {n: (tick.get(n) or n) for n in names}
    b1.selectbox("Benchmark (optional)", [""] + names, key="fl_roll_b", on_change=_cb_sync, args=("fl_roll_b", BENCH),
                 format_func=lambda n: "None - compare the funds with each other" if not n else label_of[n],
                 help="Pick an uploaded series, e.g. an index ETF used as a proxy for the index. It is drawn in grey, "
                      "left out of peer rankings, and adds beta, capture, tracking error and % of windows beating it.")
    b2.radio("Risk-free rate", [RF_FRED, RF_FIX], key="fl_roll_rfm", horizontal=True, on_change=_cb_sync,
             args=("fl_roll_rfm", RF_MODE), format_func={RF_FRED: "3-month T-bill (FRED)", RF_FIX: "Fixed"}.get,
             help="Used by Sharpe, Sortino, Omega, MRAR, alpha and '% of windows beating T-bills'. FRED series "
                  "TB3MS is free and public; only the series name is requested.")
    b3.number_input("Fixed rate (% a year)", min_value=-5.0, max_value=25.0, step=0.25, key="fl_roll_rfx",
                    on_change=_cb_sync, args=("fl_roll_rfx", RF_FIXED),
                    help="Used when 'Fixed' is chosen, or if FRED cannot be reached.")
    peers = [n for n in names if n != st.session_state[BENCH]]
    st.session_state[FOCUS] = [n for n in st.session_state.get(FOCUS, []) if n in peers]
    if st.session_state.get("fl_roll_f") is None or any(n not in peers for n in st.session_state.get("fl_roll_f", [])):
        st.session_state["fl_roll_f"] = list(st.session_state[FOCUS])
    if len(peers) > 2:
        st.pills("Focus on (optional)", peers, selection_mode="multi", key="fl_roll_f", on_change=_cb_sync,
                 args=("fl_roll_f", FOCUS), format_func=lambda n: label_of[n],
                 help="Pick two or more funds to compare just those: every chart, table, rank and download below is "
                      "recomputed as if only they (plus the benchmark) had been uploaded. With 'Common period' the "
                      "period can get longer when a fund with a short history is left out. Pick none to show all.")
    windows = tuple(sorted(st.session_state[WINDOWS])) or (12,)
    r, warn = _analyse(h, c, windows)
    if r.focus:
        f1, f2 = st.columns([5, 1])
        f1.info(f"Focused on {len(r.peers)} of {len(peers)} funds"
                + (" (+ benchmark)" if r.bench else "") + " - everything below is recomputed for just these.")
        f2.button("Show all funds", key="fl_roll_fall", on_click=_cb_focus_all, type="tertiary")
    if warn:
        st.warning(warn)
    for n in r.notes:
        st.caption(n)
    st.caption(f"Risk-free: {r.rf_source}. :violet[{CALC_NOTE}]")

    avail = [w for w in windows if not r.series[w].empty]
    cfg: dict = {}
    if not avail:
        st.info("No window fits the period - pick a shorter window or 'Each fund's full history'.")
    else:
        cfg.update(_distributions(r, avail))
        cfg.update(_comparisons(r, avail))
        cfg.update(_rankings(r, avail, palette, heat_css))

    # ---- statistics (same values and colours as the workbook tab)
    st.markdown("##### Statistics")
    groups = [g for g, key in GROUPS.items() if g != "Vs benchmark" or r.bench]
    pick = st.pills("Show", groups, default=groups[:4] if r.bench is None else groups, selection_mode="multi",
                    key=f"fl_roll_groups:{bool(r.bench)}") or groups
    keys = [GROUPS[g] for g in pick]
    cols = [col for col in rolling_cols(r) if col.band_key == "identity" or any(k in col.band for k in keys)]
    show_metrics_down(*metrics_down_frame(cols, r.labels, palette, heat_css), max_height=900, metric_width="large")

    with st.expander("How each statistic is calculated (with sources)"):
        st.dataframe(pd.DataFrame(METHOD, columns=["Statistic", "How FundLens calculates it", "Source"]),
                     hide_index=True, width="stretch",
                     column_config={"How FundLens calculates it": st.column_config.TextColumn(width="large")})

    _report(r, cfg, palette, heat_css)

    d1, d2 = st.columns([1, 1])
    with tempfile.TemporaryDirectory(prefix="fundlens_") as tmp:
        data = write_rolling_workbook(r, tmp, palette, cfg.get("rank_anchor", "latest")).read_bytes()
    d1.download_button("Download rolling workbook (.xlsx)", data, file_name=rolling_output_name(r),
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", key="fl_roll_dl",
                       help="Statistics, rolling series, inputs, correlation and head-to-head matrices, rankings, "
                            "methodology and the accuracy check. With a comparison loaded, the Export tab adds these tabs to the "
                            "full workbooks too.")
    mapped = [t for t in (tick.get(f.name) for f in h.funds if f.name != _bench(h)) if t]
    if mapped and c is not None:
        d2.button(f"Add these {len(mapped)} funds as a shortlist", key="fl_roll_sl", type="tertiary",
                  on_click=add_shortlist, args=("Rolling returns funds", mapped))


def _distributions(r: Rolling, avail: list[int]) -> dict:
    st.markdown("##### Distribution of rolling returns")
    st.caption("Every window the fund has had, as a histogram (bars, shared bins) and a smoothed density (curve). "
               "Solid tick = mean, dashed tick = median; the thin bar under each row spans the 5th-95th percentile "
               "and the thick bar the 25th-75th. Wider and further left = a rougher ride. Windows overlap, so this "
               "shows the path each fund took rather than independent outcomes.")
    c1, c2, c3 = st.columns([1.3, 1.6, 1.1])
    w = c1.segmented_control("Window", avail, default=avail[min(1, len(avail) - 1)], key="fl_roll_dw",
                             format_func=lambda x: f"{x}M") or avail[0]
    mode = c2.segmented_control("View", ["Ridgeline", "Overlay", "Grid"], default="Ridgeline", key="fl_roll_dv") \
        or "Ridgeline"
    how = c3.selectbox("Order", list(ch.ORDERS), key="fl_roll_do", format_func=lambda k: ch.ORDERS[k][0])
    if mode == "Ridgeline":
        chart = ch.ridgeline(r, w, how)
    elif mode == "Overlay":
        labs = ch.order_labels(r, w, how)
        default = (labs[:3] + ([r.bench] if r.bench in labs and r.bench not in labs[:3] else []))[:4]
        sel = st.multiselect("Funds to overlay (up to 4)", labs, default=default, max_selections=4,
                             key=f"fl_roll_ov:{w}")
        chart = ch.overlay(r, w, sel) if sel else None
    else:
        chart = ch.grid(r, ch.order_labels(r, avail[0], how) or r.labels)
    if chart is None:
        st.caption("Nothing to draw for this selection.")
    else:
        st.altair_chart(chart, width="stretch" if mode != "Grid" else "content")
    return {"dist_w": w, "dist_order": how}


def _comparisons(r: Rolling, avail: list[int]) -> dict:
    st.markdown("##### Comparisons")
    w = st.segmented_control("Window ", avail, default=avail[min(1, len(avail) - 1)], key="fl_roll_cw",
                             format_func=lambda x: f"{x}M") or avail[0]
    a, b = st.columns([1.15, 1])
    with a:
        t1, t2 = st.columns([1.4, 1])
        t1.markdown(f"**Range of {w}-month returns**")
        ro = t2.selectbox("Sort by", [k for k in ch.ORDERS], key="fl_roll_ro", format_func=lambda k: ch.ORDERS[k][0],
                          label_visibility="collapsed")
        st.caption("Line = 5th-95th percentile of the window returns, bar = 25th-75th, dot = median, tick = mean; "
                   "σ = standard deviation of the windows. " + ch.ORDER_NOTE[ro])
        lad = ch.ladder(r, w, ro)
        if lad is not None:
            st.altair_chart(lad, width="stretch")
    with b:
        st.markdown(f"**Head-to-head · {w}M**")
        h1, h2 = st.columns([1, 1.25])
        ho = h1.segmented_control("Order", ["score", "input"], default="score", key="fl_roll_ho",
                                  format_func={"score": "Best first", "input": "Uploaded"}.get,
                                  label_visibility="collapsed") or "score"
        top = h2.segmented_control("Highlight", [0, 1, 3, 5], default=3, key="fl_roll_ht",
                                   format_func=lambda n: "None" if not n else f"Top {n}",
                                   label_visibility="collapsed")
        top = 0 if top is None else top
        st.caption("% of the window ends two funds share at which the row fund was ahead of the column fund. "
                   "Avg = its average against the other peers (benchmark column left out), with the rank.")
        hh = ch.h2h_chart(r, w, ho, top)
        if hh is not None:
            st.altair_chart(hh, width="content")
        else:
            st.caption("Needs two or more funds with windows.")
    a, b = st.columns([1.15, 1])
    with a:
        kind = st.segmented_control("Through time", ["path", "drawdown"], default="path", key="fl_roll_path",
                                    format_func={"path": f"Rolling {w}M return", "drawdown": "Drawdown from peak"}.get) \
            or "path"
        pc = ch.path_chart(r, w, kind)
        if pc is not None:
            st.altair_chart(pc, width="stretch")
    with b:
        st.markdown("**Correlation of monthly returns**")
        st.caption("Over the months each pair shares (12+). Lower = more diversification between the two.")
        cc = ch.correlation_chart(r)
        if cc is not None:
            st.altair_chart(cc, width="content")
        else:
            st.caption("Needs two or more funds with 12+ shared months.")
    return {"cmp_w": w, "range_order": ro, "h2h_order": ho, "h2h_top": top, "path_kind": kind}


def _rankings(r: Rolling, avail: list[int], palette: str, heat_css) -> dict:
    st.markdown("##### Rankings through time")
    st.caption("Each column is one window; the funds stack from best (top) to worst, so you can see who led in which "
               "period. The strip above shows how far apart the peers were in that window (box = 25th-75th "
               "percentile, whiskers = best and worst, tick = median, Δ = best minus worst in points; grey diamond = "
               "benchmark, shown where its return would place it but never ranked). Hover for the dates; click a tile "
               "to follow that fund across periods (double-click clears).")
    c1, c2, c3, c4 = st.columns([1.2, 1.7, 1.1, 1.6])
    w = c1.segmented_control("Window  ", avail, default=avail[0], key="fl_roll_rw", format_func=lambda x: f"{x}M") \
        or avail[0]
    mode = c2.segmented_control("Columns", list(rr.MODES), default="blocks", key="fl_roll_rm",
                                format_func=rr.MODES.get) or "blocks"
    color = c3.segmented_control("Tile colour", ["fund", "return"], default="fund", key="fl_roll_rc",
                                 format_func={"fund": "Fund", "return": "Return"}.get) or "fund"
    labs = ch.order_labels(r, w)
    focus = c4.selectbox("Follow a fund", [""] + [k for k in labs if k != r.bench], key="fl_roll_rf",
                         format_func=lambda k: k or "None") or None
    anchor = "latest"
    if mode == "blocks":
        if w % 12 == 0:
            anchor = st.radio("Periods", list(rr.ANCHORS), key="fl_roll_ra", horizontal=True,
                              format_func=rr.ANCHORS.get,
                              help="Back-to-back windows counted back from the latest month in the data, or ending "
                                   "each December (months after the last December are then left out).")
        ends = rr.period_ends(r, w, "blocks", anchor)
        first = r.series[w].dropna(how="all").index.min() if not r.series[w].empty else None
        if ends and first is not None and (ends[0] - (w - 1)) > first - (w - 1):
            lead = (ends[0] - (w - 1) - (first - (w - 1))).n
            if lead:
                st.caption(f"The first {lead} month(s) of data do not fill a whole {w}-month period, so they are not "
                           "a column.")
    parts = ch.quilt_parts(r, w, mode, anchor, color, focus)
    if parts is None:
        st.caption("Needs at least one fund with a full window.")
        return {"rank_w": w, "rank_mode": mode, "rank_anchor": anchor, "rank_color": color, "rank_focus": focus}
    st.altair_chart(parts[0], width="stretch")
    st.altair_chart(parts[1], width="stretch")

    s1, s2 = st.columns([1.6, 1])
    with s1:
        top = st.segmented_control("Scoreboard counts the top", [1, 3, 5], default=3, key="fl_roll_rt",
                                   format_func=lambda n: f"Top {n}") or 3
        sc = ch.scoreboard_chart(r, w, mode, anchor, top)
        if sc is not None:
            st.markdown("**Rank scoreboard**")
            st.caption("How often each fund finished at each rank (teal = 1st ... coral = last); best average rank "
                       "at the top." + (" Month-end windows overlap, so neighbouring columns share most of their "
                                        "months." if mode == "monthly" else ""))
            st.altair_chart(sc, width="stretch")
    with s2:
        df = rr.rank_frame(r, w, mode, anchor)
        sb = rr.scoreboard(df, top, r.labels)
        if not sb.empty:
            st.markdown("**Most often on top**")
            for _, x in sb.head(3).iterrows():
                st.markdown(f"`{x['Fund']}` · avg rank **{x['avg_rank']:.1f}** · 1st in {x['first']:.0f}% · "
                            f"top-{top} in {x['top']:.0f}% of {int(x['periods'])} periods")
            box = rr.period_box(df)
            if len(box) > 1 and box["spread"].notna().any():
                wide, narrow = box.loc[box["spread"].idxmax()], box.loc[box["spread"].idxmin()]
                st.caption(f"Widest dispersion: {wide['Window']} ({wide['spread']:.1f} pts best to worst). "
                           f"Narrowest: {narrow['Window']} ({narrow['spread']:.1f} pts). "
                           f"Median spread {box['spread'].median():.1f} pts.")
    with st.expander("Period returns table (colour-coded by rank in each period)"):
        ret, scr = rr.period_table(df, r.labels)
        if not ret.empty:
            css = pd.DataFrame([[("" if pd.isna(v) else
                                  (f"background-color:{T.raised};color:{T.muted}" if k == r.bench or pd.isna(s_)
                                   else heat_css(s_, palette)))
                                 for v, s_ in zip(ret.loc[k], scr.loc[k])] for k in ret.index],
                               index=ret.index, columns=ret.columns)
            st.dataframe(ret.style.apply(lambda _: css, axis=None).format("{:.2f}", na_rep="—"), width="stretch")
            st.caption("Return in each window (%), shaded by rank within that window (benchmark grey, not ranked). "
                       "The workbook's Rolling Rankings tab has the same table for every window.")
    return {"rank_w": w, "rank_mode": mode, "rank_anchor": anchor, "rank_color": color, "rank_focus": focus,
            "rank_top": top}


FORMATS = {"pdf": "PDF", "html": "HTML (interactive)", "xlsx": "Excel workbook + chart pictures"}


def _report(r: Rolling, cfg: dict, palette: str, heat_css) -> None:
    st.markdown("##### Save a report")
    st.caption("Pick what to include and build one file to keep a record of this comparison: the charts use the "
               "windows, sorting and highlights chosen above. Built in memory on this page; nothing is stored. "
               "The HTML keeps hover and prints cleanly to PDF from the browser.")
    secs = st.pills("Include", list(rp.SECTIONS), default=rp.DEFAULT_SECTIONS, selection_mode="multi",
                    key="fl_roll_rep_secs", format_func=rp.SECTIONS.get) or []
    a, b, c_ = st.columns([1.6, 1.3, 1])
    fmt = a.segmented_control("Format", list(FORMATS), default="pdf", key="fl_roll_rep_fmt",
                              format_func=FORMATS.get) or "pdf"
    theme = b.segmented_control("Theme", list(rp.THEMES), default="dark", key="fl_roll_rep_theme",
                                format_func=rp.THEMES.get, disabled=fmt == "xlsx") or "dark"
    sig = hashlib.sha1(repr((secs, fmt, theme, sorted(cfg.items(), key=str), r.labels, r.windows, r.period,
                             str(r.end), r.bench, r.rf_source, palette)).encode()).hexdigest()
    if c_.button("Build report", key="fl_roll_rep_go", type="primary", disabled=not secs):
        try:
            with st.spinner("building the report (charts are drawn one by one)…"):
                items = rp.build_items(r, cfg, secs, heat_css, palette)
                stem = rp.file_stem(r)
                if fmt == "pdf":
                    data, name, mime = rp.pdf_report(r, items, theme), stem + ".pdf", "application/pdf"
                elif fmt == "html":
                    data, name, mime = rp.html_report(r, items, theme).encode("utf-8"), stem + ".html", "text/html"
                else:
                    charts = [(i.title, rp.png(i.chart, "light")) for i in items if i.chart is not None]
                    with tempfile.TemporaryDirectory(prefix="fundlens_") as tmp:
                        data = write_rolling_workbook(r, tmp, palette, cfg.get("rank_anchor", "latest"),
                                                      charts).read_bytes()
                    name = stem + ".xlsx"
                    mime = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
            st.session_state[REPORT] = (sig, data, name, mime)
        except Exception as exc:                   # noqa: BLE001  (shown; the rest of the tab keeps working)
            st.error(f"The report could not be built: {exc}")
    got = st.session_state.get(REPORT)
    if got and got[0] == sig:
        st.download_button(f"Download {got[2]}", got[1], file_name=got[2], mime=got[3], key="fl_roll_rep_dl",
                           type="secondary")
    elif got:
        st.caption("Settings changed since the last build - build again to include them.")
