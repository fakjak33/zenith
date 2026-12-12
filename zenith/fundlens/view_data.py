"""FUNDLENS · Data view (the Results tab in "Data only" mode).

Every metric in the upload, funds down the side, colour-coded like the workbook's Data tab and sortable by
clicking a column header. Nothing is weighted, screened or ranked. Search, column-group and one-metric range
filters narrow what is shown; colours always compare all funds in the upload, so they do not change while
you filter (same as the exported workbook).
"""
from __future__ import annotations

import pandas as pd
import streamlit as st

from .render_xlsx import Writer, _clean, _scope_scores
from .view_shortlists import _FMT, _add as add_shortlist


def _frame(c, palette: str, heat_css) -> tuple[pd.DataFrame, pd.DataFrame, dict, dict]:
    """(values, css, header -> family, header -> format) for every fund and data column."""
    w = Writer(c, palette, data_only=True)
    cols = w.data_cols()
    items = w.order
    values, css, fam, fmt = {}, {}, {}, {}
    for col in cols:
        h = col.title.replace("\n", " ")
        while h in values:                                  # headers must be unique
            h += " "
        vals = [_clean(col.get(t)) for t in items]
        heat = _scope_scores(col, vals, None)
        neutral = col.color == "dir" and col.direction == "none"
        values[h] = vals
        css[h] = [heat_css(x, palette, neutral) if col.color and (x is not None or v is None) else ""
                  for v, x in zip(vals, heat)]
        fam[h], fmt[h] = col.band, col.fmt
    return pd.DataFrame(values, index=items), pd.DataFrame(css, index=items), fam, fmt


def render_data(c, palette: str, heat_css) -> None:
    vals, css, fam, fmt = _frame(c, palette, heat_css)
    ident = ["Ticker", "Fund"]
    groups = list(dict.fromkeys(f for h, f in fam.items() if h not in ident))
    st.caption("Every metric in your upload, as it is: no priorities, weights, screens or ranks. Click a column "
               "header to sort. Colours compare all funds in each column: green = better where the metric has a good "
               "direction, red = worse, blue = neutral (no good/bad), grey — = no data. ƒ = calculated by FundLens "
               "from the upload (not a figure printed by Morningstar).")

    f1, f2 = st.columns([1, 3])
    q = f1.text_input("Search ticker / name", key="fl_dv_q")
    st.session_state.setdefault("fl_dv_groups", groups)
    st.session_state["fl_dv_groups"] = [g for g in st.session_state["fl_dv_groups"] if g in groups]
    show_groups = f2.multiselect("Column groups", groups, key="fl_dv_groups",
                                 placeholder="Pick the groups of columns to show")

    numeric = [h for h in vals.columns if h not in ident and fmt[h] not in ("text", "date")
               and pd.to_numeric(vals[h], errors="coerce").notna().sum() >= 2]
    r1, r2 = st.columns([1, 3])
    metric = r1.selectbox("Filter on a metric (optional)", [None] + numeric, key="fl_dv_metric",
                          format_func=lambda h: "—" if h is None else f"{h.strip()} · {fam[h]}")
    rows = vals.index
    if metric is not None:
        s = pd.to_numeric(vals[metric], errors="coerce")
        lo, hi = float(s.min()), float(s.max())
        if lo < hi:
            a, b = r2.slider(f"{metric.strip()} between", lo, hi, (lo, hi), key=f"fl_dv_rng:{metric}")
            keep_na = r2.checkbox("Keep funds with no value for this metric", value=False, key="fl_dv_na")
            mask = s.between(a, b) | (s.isna() & keep_na)
            rows = rows[mask.to_numpy()]
        else:
            r2.caption("Every fund has the same value - nothing to filter.")
    if q:
        hit = vals["Ticker"].astype(str).str.contains(q, case=False, regex=False) | \
              vals["Fund"].astype(str).str.contains(q, case=False, regex=False)
        rows = rows[hit.loc[rows].to_numpy()]

    shown = ident + [h for h in vals.columns if h not in ident and fam[h] in set(show_groups)]
    v, k = vals.loc[rows, shown], css.loc[rows, shown]
    formats = {h: (lambda x, f=_FMT.get(fmt[h], "{:,.2f}"): f.format(x) if isinstance(x, (int, float))
                   and not isinstance(x, bool) else str(x)) for h in shown if fmt[h] not in ("text",)}
    sty = v.style.apply(lambda _: k, axis=None).format(formats, na_rep="—")
    st.caption(f"Showing **{len(rows)}** of {len(vals)} funds · {len(shown) - 2} of {len(vals.columns) - 2} columns")
    st.dataframe(sty, hide_index=True, width="stretch", height=min(36 * (len(rows) + 1) + 4, 700),
                 column_config={"Ticker": st.column_config.TextColumn(pinned=True),
                                "Fund": st.column_config.TextColumn(width="large", pinned=True),
                                **{h: st.column_config.Column(help=fam[h]) for h in shown if h not in ident}})
    if 0 < len(rows) < len(vals):
        st.button(f"Add the {len(rows)} funds shown as a shortlist", key="fl_dv_sl", type="tertiary",
                  on_click=add_shortlist, args=("Filtered funds", list(rows)))
