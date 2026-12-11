"""FUNDLENS · Rolling returns tab (Morningstar Hypothetical monthly-return exports).

Uploaded files are parsed in a temp folder that is deleted at once (same as the main exports). Their bytes are
kept in this browser session only, so the result survives switching tabs and reaches the Export tab.
"""
from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from ..config import THEME as T
from .render_xlsx import Writer
from .rolling import DEFAULT_WINDOWS, Hypo, Rolling, analyse, load_hypo, match_tickers
from .view_shortlists import _add as add_shortlist, metrics_down_frame, show_metrics_down

FILES, MAP, WINDOWS, PERIOD = "fl_roll_files", "fl_roll_map", "fl_roll_windows", "fl_roll_period"
WINDOW_CHOICES = [12, 24, 36, 60, 120]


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


def _tickers(h: Hypo, c) -> dict[str, str | None]:
    """Saved assignments, else an exact name match against the comparison."""
    saved = st.session_state.setdefault(MAP, {})
    guess = match_tickers(h.funds, c.df["name"]) if c is not None else {}
    return {f.name: (saved[f.name] or None) if f.name in saved else guess.get(f.name) for f in h.funds}


def current(c) -> Rolling | None:
    """The rolling analysis as currently configured (used by the Export tab), or None."""
    files = st.session_state.get(FILES)
    if not files:
        return None
    h, _ = _safe_parse(files)
    if h is None or not h.funds:
        return None
    return analyse(h, _tickers(h, c), tuple(st.session_state.get(WINDOWS, DEFAULT_WINDOWS)),
                   st.session_state.get(PERIOD, "common"))


def _cb_clear() -> None:
    for k in (FILES, MAP):
        st.session_state.pop(k, None)


def _cb_sync(src: str, dst: str) -> None:
    st.session_state[dst] = st.session_state[src]


def render_rolling(c, palette: str, heat_css) -> None:
    st.subheader("Rolling returns")
    st.caption("For a narrowed list (Morningstar exports up to 10 funds at a time): in Advisor Workstation run a "
               "Hypothetical and export the **Returns** report (monthly returns, one sheet per fund). Upload one or "
               "several exports together. Parsed in a temp folder and deleted immediately; nothing is stored.")
    up = st.file_uploader("Hypothetical export(s)", type=["xls", "xlsx", "xlsm", "csv"], accept_multiple_files=True,
                          key="fl_roll_up")
    if up:
        files = tuple(sorted((f.name, f.getvalue()) for f in up))
        if files != st.session_state.get(FILES):
            st.session_state[FILES] = files
    files = st.session_state.get(FILES)
    if not files:
        st.info("No monthly-return file loaded yet. Rolling statistics appear here and as Rolling Returns tabs in "
                "both workbooks; they never change the composite scores.")
        return
    l1, l2 = st.columns([4, 1])
    l1.caption("Loaded: " + ", ".join(f"`{n}`" for n, _ in files))
    l2.button("Clear rolling data", key="fl_roll_clear", on_click=_cb_clear, type="tertiary")

    h, err = _safe_parse(files)
    if h is None:
        st.error(err)
        return
    errs = [e for e in h.log.sorted() if e.severity == "error"]
    for e in errs:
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

    # ---- fund -> ticker
    tick = _tickers(h, c)
    options = [""] + (list(c.ranked) if c is not None else [])
    rows = [{"Fund (as exported)": f.name, "Ticker": tick.get(f.name) or "",
             "From": str(f.monthly.dropna().index.min()), "To": str(f.monthly.dropna().index.max()),
             "Months": int(f.monthly.notna().sum())} for f in h.funds]
    ekey = "fl_roll_ed:" + hashlib.sha1("|".join(f.name for f in h.funds).encode()).hexdigest()[:8]

    def _commit():
        saved = st.session_state.setdefault(MAP, {})
        for i, ch in st.session_state[ekey]["edited_rows"].items():
            if "Ticker" in ch:
                saved[h.funds[int(i)].name] = ch["Ticker"] or ""

    with st.expander("Funds and tickers", expanded=any(not v for v in tick.values()), key="fl_roll_map_exp"):
        st.caption("Tickers are matched on the exact fund name; pick one where it is blank so the fund lines up with "
                   "its ticker in the workbook (optional - unmatched funds are shown by name).")
        st.data_editor(pd.DataFrame(rows), key=ekey, on_change=_commit, hide_index=True, width="stretch",
                       disabled=["Fund (as exported)", "From", "To", "Months"],
                       column_config={"Ticker": st.column_config.SelectboxColumn(options=options)})

    # ---- settings
    st.session_state.setdefault(WINDOWS, list(DEFAULT_WINDOWS))
    st.session_state.setdefault(PERIOD, "common")
    if "fl_roll_w" not in st.session_state:
        st.session_state["fl_roll_w"] = list(st.session_state[WINDOWS])
    if "fl_roll_p" not in st.session_state:
        st.session_state["fl_roll_p"] = st.session_state[PERIOD]
    s1, s2 = st.columns([1.2, 2])
    s1.multiselect("Rolling windows (months)", WINDOW_CHOICES, key="fl_roll_w", on_change=_cb_sync,
                   args=("fl_roll_w", WINDOWS))
    s2.radio("Period", ["common", "own"], key="fl_roll_p", horizontal=True, on_change=_cb_sync,
             args=("fl_roll_p", PERIOD),
             format_func={"common": "Common period (all funds, same months - fair comparison)",
                          "own": "Each fund's full history"}.get)
    windows = tuple(sorted(st.session_state[WINDOWS])) or (12,)
    r = analyse(h, _tickers(h, c), windows, st.session_state[PERIOD])
    for n in r.notes:
        st.caption(n)

    # ---- chart
    avail = [w for w in windows if not r.series[w].empty]
    if avail:
        w = st.segmented_control("Chart window", avail, default=avail[min(1, len(avail) - 1)], key="fl_roll_cw",
                                 format_func=lambda x: f"{x}M") or avail[0]
        df = r.series[w].copy()
        df.index = df.index.to_timestamp(how="end").normalize()
        long = df.reset_index(names="Month").melt("Month", var_name="Fund", value_name="Return").dropna()
        line = alt.Chart(long).mark_line(strokeWidth=1.6).encode(
            x=alt.X("Month:T", title=None),
            y=alt.Y("Return:Q", title=f"{w}-month return" + (" (annualised, %)" if w > 12 else " (%)")),
            color=alt.Color("Fund:N", scale=alt.Scale(range=list(T.cat)), legend=alt.Legend(orient="bottom", title=None)),
            tooltip=[alt.Tooltip("Month:T", format="%b %Y"), "Fund", alt.Tooltip("Return:Q", format=".2f")])
        zero = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(strokeDash=[4, 3], color=T.muted).encode(y="y:Q")
        st.altair_chart((line + zero).properties(height=360), width="stretch")
    else:
        st.info("No window fits the period - pick a shorter window or 'Each fund's full history'.")

    # ---- statistics (same values and colours as the workbook tab)
    w_ = Writer(c, palette, rolling=r)
    show_metrics_down(*metrics_down_frame(w_.rolling_cols(), r.labels, palette, heat_css), max_height=900)

    mapped = [t for t in (tick.get(f.name) for f in h.funds) if t]
    if mapped:
        st.button(f"Add these {len(mapped)} funds as a shortlist", key="fl_roll_sl", type="tertiary",
                  on_click=add_shortlist, args=("Rolling returns funds", mapped))
