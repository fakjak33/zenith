"""FUNDLENS · Shortlists manager (Results tab) and its live, metrics-down previews.

Shortlists live in ``st.session_state["fl_lists"]`` (a list of {id, name, tickers, metrics}). Widgets are
seeded from that state and write back through callbacks, so lists survive tab switches and profile
changes. They never feed scoring: editing a list is instant and cannot change a score.
"""
from __future__ import annotations

import datetime as dt

import pandas as pd
import streamlit as st

from ..config import THEME as T
from .render_xlsx import Writer, _clean, _scope_scores
from .shortlists import focus_options, normalise

STATE = "fl_lists"
_FMT = {"pct": "{:.2f}%", "ratio": "{:.2f}", "int": "{:.0f}", "money_mm": "{:,.0f}", "score": "{:.1f}",
        "cov": "{:.0%}", "num": "{:,.2f}", "rank": "{:.0f}"}


# --------------------------------------------------------------------------- state
def lists() -> list[dict]:
    return st.session_state.setdefault(STATE, [])


def set_lists(raw: list[dict]) -> None:
    """Replace every list (e.g. from a loaded profile .yaml)."""
    for x in list(lists()):
        _forget(x["id"])
    st.session_state[STATE] = []
    for x in raw or []:
        _add(x.get("name") or "Shortlist", x.get("tickers") or [], x.get("metrics") or [])


def for_export(known: set[str] | None = None) -> list[dict]:
    """Lists with funds, cleaned (unique sheet-safe names), as plain dicts for writers / .yaml."""
    return [s.to_dict() for s in normalise(lists(), known)]


def _add(name: str, tickers=(), metrics=()) -> None:
    n = st.session_state.get("fl_lists_next", 1)
    st.session_state["fl_lists_next"] = n + 1
    lists().append({"id": n, "name": name, "tickers": list(tickers), "metrics": list(metrics)})


def _key(lid: int, field: str) -> str:
    return f"fl_sl:{lid}:{field}"


def _forget(lid: int) -> None:
    for f in ("name", "tickers", "metrics"):
        st.session_state.pop(_key(lid, f), None)


def _get(lid: int) -> dict | None:
    return next((x for x in lists() if x["id"] == lid), None)


def _sync(lid: int, field: str) -> None:
    x = _get(lid)
    if x is not None:
        x[field] = st.session_state[_key(lid, field)]


def _cb_new(name: str, tickers=()) -> None:
    _add(name, tickers)


def _cb_delete(lid: int) -> None:
    _forget(lid)
    st.session_state[STATE] = [x for x in lists() if x["id"] != lid]


def _cb_duplicate(lid: int) -> None:
    x = _get(lid)
    if x:
        _add(f"{x['name']} (copy)", x["tickers"], x["metrics"])


def _cb_metrics_to_all(lid: int) -> None:
    x = _get(lid)
    if x:
        for y in lists():
            y["metrics"] = list(x["metrics"])
            st.session_state.pop(_key(y["id"], "metrics"), None)


# --------------------------------------------------------------------------- preview
def _fmt(v, col) -> str:
    if v is None:
        return "—" if col.color else ""
    if isinstance(v, bool):
        return "Yes" if v else ""
    if isinstance(v, (int, float)):
        return _FMT.get(col.fmt, "{:,.2f}").format(v)
    if isinstance(v, (dt.date, dt.datetime)):
        return v.isoformat()[:10]
    return str(v)


def metrics_down_frame(cols, items: list, palette: str, heat_css) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(display strings, css) for a metrics-down table: the workbook's own column getters and colours."""
    rows, css, labels, bands, calc = [], [], [], [], []
    tick_col = next((col for col in cols if col.header == "Ticker"), None)
    heads = [_clean(tick_col.get(t)) for t in items] if tick_col else [str(t) for t in items]
    for col in cols:
        if col is tick_col:
            continue
        vals = [_clean(col.get(t)) for t in items]
        heat = _scope_scores(col, vals, None)
        labels.append(col.title.replace("\n", " "))
        calc.append(col.calc)
        bands.append(col.band or "")
        rows.append([_fmt(v, col) for v in vals])
        neutral = col.color == "dir" and col.direction == "none"
        css.append([heat_css(h, palette, neutral) if col.color and (h is not None or v is None) else ""
                    for v, h in zip(vals, heat)])
    disp = pd.DataFrame(rows, columns=heads)
    disp.insert(0, "Metric", labels)
    # group (band) shown once per run, like the workbook's merged column A
    disp.insert(0, "Group", [b if i == 0 or b != bands[i - 1] else "" for i, b in enumerate(bands)])
    style = pd.DataFrame(css, columns=heads)
    style.insert(0, "Metric", [f"font-weight:600;color:{T.violet}" if k else "font-weight:600" for k in calc])
    style.insert(0, "Group", f"color:{T.muted}")
    return disp, style


def show_metrics_down(disp: pd.DataFrame, css: pd.DataFrame, max_height: int = 560, metric_width: str = "medium") -> None:
    st.dataframe(disp.style.apply(lambda _: css, axis=None), hide_index=True, width="stretch",
                 height=min(36 * (len(disp) + 1) + 4, max_height),
                 column_config={"Group": st.column_config.TextColumn(width="medium", pinned=True),
                                "Metric": st.column_config.TextColumn(width=metric_width, pinned=True)})


def preview_table(c, x: dict, palette: str, heat_css,
                  data_only: bool = False) -> tuple[pd.DataFrame, pd.DataFrame] | None:
    """Same columns, values and colours as the workbook's SL tab."""
    w = Writer(c, palette, shortlists=[x], data_only=data_only)
    if not w.shortlists:
        return None
    sl = w.shortlists[0]
    tick = [t for t in w.order if t in set(sl.tickers)]
    return metrics_down_frame(w.shortlist_cols(sl, tick), tick, palette, heat_css)


# --------------------------------------------------------------------------- manager
@st.fragment
def shortlist_manager(c, palette: str, heat_css, data_only: bool = False) -> None:
    st.markdown("##### Shortlists")
    if data_only:
        st.caption("Build as many named lists as you like from the data above. Each becomes an 'SL - name' tab, "
                   "metrics down the side, in the export. Pick focus metrics to show only what you want to compare; "
                   "leave empty for every column.")
    else:
        st.caption("Build as many named lists as you like (e.g. a requested comparison and the composite standouts). "
                   "Each becomes an 'SL - name' tab, metrics down the side, in the export. Pick focus metrics to show "
                   "only what you want to discuss; leave empty for every column. Lists never change scores.")
    opts = focus_options(c, data_only)
    ranked = list(c.df.index) if data_only else list(c.ranked)
    nm = lambda t: c.df.at[t, "name"] if pd.notna(c.df.at[t, "name"]) else ""
    if data_only:
        label = {t: f"{t} · {nm(t)}".strip(" ·") for t in ranked}
    else:
        label = {t: f"{t} · #{int(c.scores.rank[t]) if pd.notna(c.scores.rank[t]) else '—'} {nm(t)}".strip()
                 for t in ranked}

    g1, g2, g3 = st.columns([1, 1.6, 2.4])
    g1.button("+ New shortlist", key="fl_sl_new", width="stretch", on_click=_cb_new,
              args=(f"Shortlist {len(lists()) + 1}",))
    if data_only:
        g2.empty()
    else:
        with g2:
            n1, n2 = st.columns([1, 2])
            top_n = int(n1.number_input("N", 1, max(1, len(ranked)), min(10, max(1, len(ranked))), key="fl_sl_topn",
                                        label_visibility="collapsed"))
            n2.button(f"+ Top {top_n} by composite", key="fl_sl_top", width="stretch", on_click=_cb_new,
                      args=(f"Top {top_n} composite", [t for t in ranked if pd.notna(c.scores.rank[t])][:top_n]))
    g3.caption(f"{len(lists())} list(s) · {sum(1 for x in lists() if x['tickers'])} with funds")

    for x in list(lists()):
        lid = x["id"]
        for f in ("name", "tickers", "metrics"):
            k = _key(lid, f)
            v = st.session_state[k] if k in st.session_state else x[f]
            # keep only what this view offers (e.g. no score columns in data-only mode, funds still uploaded)
            if f == "tickers":
                v = [t for t in v if t in label]
            if f == "metrics":
                v = [m for m in v if m in opts]
            if k not in st.session_state or st.session_state[k] != v:
                st.session_state[k] = v
        with st.container(border=True):
            a, b = st.columns([1, 3])
            a.text_input("List name", key=_key(lid, "name"), on_change=_sync, args=(lid, "name"))
            b.multiselect("Funds", ranked, key=_key(lid, "tickers"), format_func=label.get, on_change=_sync,
                          args=(lid, "tickers"), placeholder="Type a ticker or fund name…", filter_mode="contains")
            st.multiselect("Focus metrics (leave empty for every column)", list(opts), key=_key(lid, "metrics"),
                           format_func=opts.get, on_change=_sync, args=(lid, "metrics"), filter_mode="contains",
                           placeholder=("Every data column - or type to pick e.g. Sharpe, Expense, Return 5Y…"
                                        if data_only else
                                        "All Master Ranking columns - or type to pick e.g. Sharpe, Composite, Expense…"))
            b1, b2, b3, _ = st.columns([1, 1.4, 1, 2.6])
            b1.button("Duplicate", key=f"fl_sl:{lid}:dup", type="tertiary", on_click=_cb_duplicate, args=(lid,))
            b2.button("Use these metrics for all lists", key=f"fl_sl:{lid}:all", type="tertiary",
                      on_click=_cb_metrics_to_all, args=(lid,), disabled=len(lists()) < 2)
            b3.button("Delete", key=f"fl_sl:{lid}:del", type="tertiary", on_click=_cb_delete, args=(lid,))
            pv = preview_table(c, x, palette, heat_css, data_only) if x["tickers"] else None
            if pv is not None:
                show_metrics_down(*pv)
