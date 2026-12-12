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

from . import view_rolling_charts as ch
from .render_xlsx import CALC_NOTE, rolling_cols, rolling_output_name, write_rolling_workbook
from .rolling import DEFAULT_WINDOWS, Hypo, Rolling, analyse, load_hypo, match_tickers
from .rolling_stats import METHOD, tbill_monthly
from .view_shortlists import _add as add_shortlist, metrics_down_frame, show_metrics_down

FILES, MAP, WINDOWS, PERIOD = "fl_roll_files", "fl_roll_map", "fl_roll_windows", "fl_roll_period"
BENCH, RF_MODE, RF_FIXED = "fl_roll_bench", "fl_roll_rf", "fl_roll_rf_fixed"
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


def _analyse(h: Hypo, c, windows) -> tuple[Rolling, str | None]:
    rf, fixed, src, warn = risk_free()
    r = analyse(h, _tickers(h, c), windows, st.session_state.get(PERIOD, "common"), rf=rf, rf_fixed=fixed,
                rf_source=src, bench=_bench(h))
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
    for k in (FILES, MAP, BENCH):
        st.session_state.pop(k, None)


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
    windows = tuple(sorted(st.session_state[WINDOWS])) or (12,)
    r, warn = _analyse(h, c, windows)
    if warn:
        st.warning(warn)
    for n in r.notes:
        st.caption(n)
    st.caption(f"Risk-free: {r.rf_source}. :violet[{CALC_NOTE}]")

    avail = [w for w in windows if not r.series[w].empty]
    if not avail:
        st.info("No window fits the period - pick a shorter window or 'Each fund's full history'.")
    else:
        _distributions(r, avail)
        _comparisons(r, avail)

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

    d1, d2 = st.columns([1, 1])
    with tempfile.TemporaryDirectory(prefix="fundlens_") as tmp:
        data = write_rolling_workbook(r, tmp, palette).read_bytes()
    d1.download_button("Download rolling workbook (.xlsx)", data, file_name=rolling_output_name(r),
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", key="fl_roll_dl",
                       help="Statistics, rolling series, inputs, correlation and head-to-head matrices, methodology "
                            "and the accuracy check. With a comparison loaded, the Export tab adds these tabs to the "
                            "full workbooks too.")
    mapped = [t for t in (tick.get(f.name) for f in h.funds if f.name != _bench(h)) if t]
    if mapped and c is not None:
        d2.button(f"Add these {len(mapped)} funds as a shortlist", key="fl_roll_sl", type="tertiary",
                  on_click=add_shortlist, args=("Rolling returns funds", mapped))


def _distributions(r: Rolling, avail: list[int]) -> None:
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
    how = c3.segmented_control("Order", ["input", "median"], default="input", key="fl_roll_do",
                               format_func={"input": "As uploaded", "median": "By median"}.get) or "input"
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


def _comparisons(r: Rolling, avail: list[int]) -> None:
    st.markdown("##### Comparisons")
    w = st.segmented_control("Window ", avail, default=avail[min(1, len(avail) - 1)], key="fl_roll_cw",
                             format_func=lambda x: f"{x}M") or avail[0]
    a, b = st.columns([1.15, 1])
    with a:
        st.markdown(f"**Range of {w}-month returns**")
        st.caption("Line = 5th-95th percentile of the window returns, bar = 25th-75th, dot = median, tick = mean; "
                   "σ = standard deviation of the windows. Best median at the top.")
        lad = ch.ladder(r, w)
        if lad is not None:
            st.altair_chart(lad, width="stretch")
    with b:
        st.markdown(f"**Head-to-head · {w}M**")
        st.caption("% of the window ends two funds share at which the row fund was ahead of the column fund.")
        hh = ch.h2h_chart(r, w)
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
