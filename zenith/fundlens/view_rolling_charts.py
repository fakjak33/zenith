"""FUNDLENS · charts for the Rolling returns tab: distribution ridgeline / overlay / grid, comparison heatmaps,
return-range ladder and drawdown paths. Every chart takes a ``Rolling`` and returns an Altair chart (or None when
there is nothing to draw); the numbers come from ``rolling_stats`` so the charts match the tables."""
from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd

from ..config import THEME as T
from . import rolling_rank as rr
from .rolling import Rolling
from .rolling_stats import bin_edges, density, histogram

OVERLAP = 1.25          # ridgeline: tallest curve, in row heights


def colors(r: Rolling) -> dict[str, str]:
    """Stable colour per series (input order); the benchmark is drawn in a neutral tone."""
    cat = list(T.cat)
    out, i = {}, 0
    for k in r.labels:
        if k == r.bench:
            out[k] = T.muted
        else:
            out[k] = cat[i % len(cat)]
            i += 1
    return out


def _scale(r: Rolling, labs: list[str]) -> alt.Scale:
    col = colors(r)
    return alt.Scale(domain=labs, range=[col[k] for k in labs])


def _js(s: str) -> str:
    """A string literal for a Vega expression."""
    return "'" + str(s).replace("\\", "\\\\").replace("'", "\\'") + "'"


def _pct(v) -> str:
    return "—" if v is None or pd.isna(v) else f"{v:.1f}%"


def _summary(r: Rolling, w: int, k: str) -> dict:
    g = lambda s: r.stats.at[f"r{w}_{s}", k] if f"r{w}_{s}" in r.stats.index else None   # noqa: E731
    return {"mean": g("mean"), "median": g("median"), "p5": g("p5"), "p25": g("p25"), "p75": g("p75"),
            "p95": g("p95"), "std": g("std"), "skew": g("skew"), "n": g("n")}


# sort keys for the ridgeline and the range ladder: (label, stat, higher first?)
ORDERS = {"median": ("Median", "median", True), "mean": ("Mean", "mean", True),
          "std": ("Volatility (σ)", "std", False), "width": ("Range width", "width", False),
          "p5": ("Worst case (5th pct)", "p5", True), "input": ("As uploaded", None, True)}
ORDER_NOTE = {"median": "Best median at the top.", "mean": "Best mean at the top.",
              "std": "Lowest volatility (σ of the windows) at the top.",
              "width": "Narrowest 5th-95th percentile range at the top.",
              "p5": "Best worst case (highest 5th percentile) at the top.", "input": "In upload order."}


def order_labels(r: Rolling, w: int, how: str = "input") -> list[str]:
    """Series with at least one window, in input order or sorted by a window statistic (see ``ORDERS``; ties keep
    upload order); benchmark last."""
    roll = r.series.get(w, pd.DataFrame())
    labs = [k for k in r.labels if k in roll and roll[k].notna().any()]
    _, stat, high = ORDERS.get(how, ORDERS["input"])
    if stat is not None:
        def key(k):
            sm = _summary(r, w, k)
            v = (sm["p95"] - sm["p5"]) if stat == "width" and sm["p5"] is not None and sm["p95"] is not None \
                else sm.get(stat)
            if v is None or pd.isna(v):
                return (1, 0.0)
            return (0, -float(v) if high else float(v))
        labs.sort(key=key)
    return [k for k in labs if k != r.bench] + [k for k in labs if k == r.bench]


def _edges(r: Rolling, w: int, labs: list[str]) -> np.ndarray:
    roll = r.series[w]
    return bin_edges(np.concatenate([roll[k].dropna().values for k in labs]))


def ridgeline(r: Rolling, w: int, how: str = "input", row_px: int = 70) -> alt.LayerChart | None:
    """One row per fund: histogram bars (shared bins), a density curve, mean / median marks and the 5th-95th
    (thin) and 25th-75th (thick) percentile bands under the baseline."""
    labs = order_labels(r, w, how)
    if not labs:
        return None
    roll = r.series[w]
    edges = _edges(r, w, labs)
    bw = float(edges[1] - edges[0])
    lo, hi = float(edges[0]), float(edges[-1])
    pad = (hi - lo) * 0.04
    grid = np.linspace(lo - pad, hi + pad, 260)
    hists = {k: histogram(roll[k], edges) for k in labs}
    dens = {k: density(roll[k], grid) for k in labs}
    peak = max([h["share"].max() / bw for h in hists.values()] +
               [float(d.max()) for d in dens.values() if d is not None] + [1e-9])
    n = len(labs)
    off = {k: float(n - 1 - i) for i, k in enumerate(labs)}
    sc = OVERLAP / peak
    bars, curves, marks, bands, text = [], [], [], [], []
    for k in labs:
        o = off[k]
        h = hists[k]
        for lo_, hi_, sh, cnt in h[["lo", "hi", "share", "count"]].itertuples(index=False):
            bars.append({"Fund": k, "lo": lo_, "hi": hi_, "y0": o, "y1": o + sh / bw * sc,
                         "Range": f"{lo_:.1f}% to {hi_:.1f}%", "Share of windows": sh, "Windows": int(cnt)})
        d = dens[k]
        if d is not None:
            curves += [{"Fund": k, "x": x, "y0": o, "y1": o + y * sc} for x, y in zip(grid, d)]
        sm = _summary(r, w, k)
        for nm, dash in (("Mean", False), ("Median", True)):
            v = sm[nm.lower()]
            if v is not None and pd.notna(v):
                marks.append({"Fund": k, "x": v, "y0": o, "y1": o + OVERLAP * 0.62, "Stat": nm, "Value": v,
                              "dash": dash})
        if sm["p5"] is not None and pd.notna(sm["p5"]):
            bands.append({"Fund": k, "a": sm["p5"], "b": sm["p95"], "y0": o - 0.16, "y1": o - 0.10,
                          "Band": "5th-95th percentile", "From": sm["p5"], "To": sm["p95"]})
            bands.append({"Fund": k, "a": sm["p25"], "b": sm["p75"], "y0": o - 0.19, "y1": o - 0.07,
                          "Band": "25th-75th percentile", "From": sm["p25"], "To": sm["p75"]})
        text.append({"Fund": k, "x": hi + pad, "y": o + 0.08,
                     "label": f"median {_pct(sm['median'])} · σ {_pct(sm['std']).rstrip('%')} pts"
                              + ("  · benchmark" if k == r.bench else "")})
    color = alt.Color("Fund:N", scale=_scale(r, labs), legend=None)
    x = alt.X("lo:Q", title=f"{w}-month return" + (" (annualised, %)" if w > 12 else " (%)"),
              scale=alt.Scale(domain=[lo - pad, hi + pad], nice=False))
    names = " : ".join(f"datum.value == {off[k]:g} ? {_js(k)}" for k in labs) + " : ''"
    y = alt.Y("y0:Q", title=None, scale=alt.Scale(domain=[-0.35, n - 1 + OVERLAP + 0.15], nice=False),
              axis=alt.Axis(values=[off[k] for k in labs], labelExpr=names, grid=False, ticks=False, domain=False,
                            labelLimit=230, labelFontSize=11, labelColor=T.text, labelBaseline="bottom",
                            labelPadding=8))
    layers = [alt.Chart(pd.DataFrame(bars)).mark_bar(opacity=0.26, binSpacing=0).encode(
        x=x, x2="hi:Q", y=y, y2="y1:Q", color=color,
        tooltip=["Fund", "Range", alt.Tooltip("Share of windows:Q", format=".1f", title="% of windows"), "Windows"])]
    if curves:
        cdf = pd.DataFrame(curves)
        layers.append(alt.Chart(cdf).mark_area(opacity=0.16, interpolate="monotone").encode(
            x=alt.X("x:Q"), y=alt.Y("y0:Q"), y2="y1:Q", color=color))
        layers.append(alt.Chart(cdf).mark_line(strokeWidth=1.8, interpolate="monotone").encode(
            x="x:Q", y="y1:Q", color=color, detail="Fund:N"))
    if bands:
        layers.append(alt.Chart(pd.DataFrame(bands)).mark_rect(opacity=0.85).encode(
            x="a:Q", x2="b:Q", y="y0:Q", y2="y1:Q", color=color,
            tooltip=["Fund", "Band", alt.Tooltip("From:Q", format=".2f"), alt.Tooltip("To:Q", format=".2f")]))
    if marks:
        mdf = pd.DataFrame(marks)
        layers.append(alt.Chart(mdf).mark_rule(strokeWidth=1.6, color=T.text).encode(
            x="x:Q", y="y0:Q", y2="y1:Q",
            strokeDash=alt.condition("datum.dash", alt.value([3, 2]), alt.value([1, 0])),
            tooltip=["Fund", "Stat", alt.Tooltip("Value:Q", format=".2f")]))
    if lo < 0 < hi:
        layers.append(alt.Chart(pd.DataFrame({"x": [0.0]})).mark_rule(strokeDash=[4, 3], color=T.faint).encode(x="x:Q"))
    layers.append(alt.Chart(pd.DataFrame(text)).mark_text(align="right", baseline="bottom", fontSize=10,
                                                          color=T.muted).encode(x="x:Q", y="y:Q", text="label:N"))
    return alt.layer(*layers).properties(height=row_px * n + 70)


def overlay(r: Rolling, w: int, labs: list[str]) -> alt.LayerChart | None:
    """2-4 funds on one axis: translucent histograms (shared bins), density curves, dashed means, solid medians."""
    roll = r.series.get(w, pd.DataFrame())
    labs = [k for k in labs if k in roll and roll[k].notna().any()]
    if not labs:
        return None
    edges = _edges(r, w, labs)
    bw = float(edges[1] - edges[0])
    pad = (edges[-1] - edges[0]) * 0.04
    grid = np.linspace(edges[0] - pad, edges[-1] + pad, 260)
    bars, curves, marks = [], [], []
    for k in labs:
        h = histogram(roll[k], edges)
        bars += [{"Fund": k, "lo": a, "hi": b, "share": s, "zero": 0.0, "Range": f"{a:.1f}% to {b:.1f}%"}
                 for a, b, s in h[["lo", "hi", "share"]].itertuples(index=False)]
        d = density(roll[k], grid)
        if d is not None:
            curves += [{"Fund": k, "x": x, "y": y * bw} for x, y in zip(grid, d)]     # same units as the bars
        sm = _summary(r, w, k)
        marks += [{"Fund": k, "x": sm[s.lower()], "Stat": s, "dash": s == "Mean"} for s in ("Mean", "Median")
                  if sm[s.lower()] is not None and pd.notna(sm[s.lower()])]
    color = alt.Color("Fund:N", scale=_scale(r, labs), legend=alt.Legend(orient="bottom", title=None))
    layers = [alt.Chart(pd.DataFrame(bars)).mark_bar(opacity=0.32, binSpacing=0).encode(
        x=alt.X("lo:Q", title=f"{w}-month return" + (" (annualised, %)" if w > 12 else " (%)")), x2="hi:Q",
        y=alt.Y("share:Q", stack=None, title="% of windows"), y2="zero:Q", color=color,
        tooltip=["Fund", "Range", alt.Tooltip("share:Q", format=".1f", title="% of windows")])]
    if curves:
        layers.append(alt.Chart(pd.DataFrame(curves)).mark_line(strokeWidth=2, interpolate="monotone").encode(
            x="x:Q", y="y:Q", color=color))
    if marks:
        layers.append(alt.Chart(pd.DataFrame(marks)).mark_rule(strokeWidth=1.6).encode(
            x="x:Q", color=color, strokeDash=alt.condition("datum.dash", alt.value([5, 3]), alt.value([1, 0])),
            tooltip=["Fund", "Stat", alt.Tooltip("x:Q", format=".2f", title="Value")]))
    return alt.layer(*layers).properties(height=380)


def grid(r: Rolling, labs: list[str]) -> alt.HConcatChart | None:
    """Small multiples: one row per fund, one column per window. Within a column every fund shares the window's
    bins and x axis, so the funds can be compared down the column."""
    cols = []
    for i, w in enumerate(r.windows):
        roll = r.series.get(w, pd.DataFrame())
        have = [k for k in labs if k in roll and roll[k].notna().any()]
        if not have:
            continue
        edges = _edges(r, w, have)
        rows = []
        for k in labs:
            if k not in have:                     # keeps the row so the columns line up
                rows.append({"Fund": k, "lo": float(edges[0]), "hi": float(edges[0]), "share": 0.0, "zero": 0.0,
                             "kind": "none"})
                continue
            h = histogram(roll[k], edges)
            rows += [{"Fund": k, "lo": a_, "hi": b_, "share": s_, "zero": 0.0, "kind": "bar"}
                     for a_, b_, s_ in h[["lo", "hi", "share"]].itertuples(index=False)]
            med = r.stats.at[f"r{w}_median", k]
            if pd.notna(med):
                rows.append({"Fund": k, "lo": med, "hi": med, "share": 0.0, "zero": 0.0, "kind": "median"})
        df = pd.DataFrame(rows)
        color = alt.Color("Fund:N", scale=_scale(r, labs), legend=None)
        base = alt.Chart().encode(x=alt.X("lo:Q", title=f"{w}M" + (" (ann. %)" if w > 12 else " (%)"),
                                          scale=alt.Scale(domain=[float(edges[0]), float(edges[-1])], nice=False)))
        bars = base.transform_filter("datum.kind == 'bar'").mark_bar(opacity=0.75, binSpacing=0).encode(
            x2="hi:Q", y=alt.Y("share:Q", title=None, axis=alt.Axis(labels=False, ticks=False, grid=False)),
            y2="zero:Q", color=color,
            tooltip=["Fund", alt.Tooltip("lo:Q", format=".1f", title="from %"),
                     alt.Tooltip("share:Q", format=".1f", title="% of windows")])
        med = base.transform_filter("datum.kind == 'median'").mark_rule(color=T.text, strokeDash=[3, 2]).encode(
            tooltip=["Fund", alt.Tooltip("lo:Q", format=".2f", title="median %")])
        cols.append(alt.layer(bars, med, data=df).properties(width=200, height=58).facet(
            row=alt.Row("Fund:N", sort=labs, title=None,
                        header=alt.Header(labelAngle=0, labelAlign="left", labelLimit=210,
                                          labels=not cols, labelColor=T.text))))
    if not cols:
        return None
    return alt.hconcat(*cols, spacing=18)


def ladder(r: Rolling, w: int, how: str = "median") -> alt.LayerChart | None:
    """Range of window returns per fund, sorted by ``how`` (see ``ORDERS``): thin line = 5th-95th percentile,
    thick bar = 25th-75th, dot = median, tick = mean; the standard deviation is printed at the right."""
    labs = order_labels(r, w, how)
    rows = []
    for k in labs:
        sm = _summary(r, w, k)
        if sm["p5"] is None or pd.isna(sm["p5"]):
            continue
        rows.append({"Fund": k, **{s_: sm[s_] for s_ in ("p5", "p25", "median", "p75", "p95", "mean", "std")},
                     "width": sm["p95"] - sm["p5"],
                     "sd": f"σ {sm['std']:.1f}" if sm["std"] is not None and pd.notna(sm["std"]) else ""})
    if not rows:
        return None
    df = pd.DataFrame(rows)
    order = list(df["Fund"])
    color = alt.Color("Fund:N", scale=_scale(r, order), legend=None)
    tip = ["Fund"] + [alt.Tooltip(f"{s_}:Q", format=".2f", title=t) for s_, t in
                      (("p5", "5th pct"), ("p25", "25th pct"), ("median", "Median"), ("mean", "Mean"),
                       ("p75", "75th pct"), ("p95", "95th pct"), ("std", "Std dev (pts)"),
                       ("width", "5th-95th width (pts)"))]
    y = alt.Y("Fund:N", sort=order, title=None, axis=alt.Axis(labelLimit=200, labelColor=T.text))
    x = alt.X("p5:Q", title=f"{w}-month return" + (" (annualised, %)" if w > 12 else " (%)"),
              scale=alt.Scale(zero=False))
    base = alt.Chart(df).encode(y=y, color=color, tooltip=tip)
    lo, hi = float(df["p5"].min()), float(df["p95"].max())
    layers = [base.mark_rule(strokeWidth=1.6, opacity=0.85).encode(x=x, x2="p95:Q"),
              base.mark_bar(size=12, opacity=0.55).encode(x="p25:Q", x2="p75:Q"),
              base.mark_tick(thickness=2, size=16, color=T.text).encode(x="mean:Q"),
              base.mark_point(filled=True, size=60, color=T.text, opacity=1).encode(x="median:Q"),
              base.mark_text(align="left", dx=8, fontSize=10, color=T.muted).encode(x="p95:Q", text="sd:N")]
    if lo < 0 < hi:
        layers.insert(0, alt.Chart(pd.DataFrame({"x": [0.0]})).mark_rule(strokeDash=[4, 3], color=T.faint)
                      .encode(x="x:Q"))
    return alt.layer(*layers).properties(height=max(150, 34 * len(order) + 50))


def heatmap(m: pd.DataFrame, fmt: str, domain: list[float], rng: list[str], title: str) -> alt.LayerChart | None:
    if m is None or m.empty:
        return None
    labs = list(m.index)
    df = m.reset_index(names="Row").melt("Row", var_name="Column", value_name="v").dropna()
    if df.empty:
        return None
    base = alt.Chart(df).encode(
        x=alt.X("Column:N", sort=labs, title=None, axis=alt.Axis(orient="top", labelAngle=-90, labelLimit=170,
                                                                  labelAlign="left", labelOverlap=False)),
        y=alt.Y("Row:N", sort=labs, title=None, axis=alt.Axis(labelLimit=170)))
    rect = base.mark_rect(stroke=T.bg, strokeWidth=1.5).encode(
        color=alt.Color("v:Q", scale=alt.Scale(domain=domain, range=rng), legend=None),
        tooltip=["Row", "Column", alt.Tooltip("v:Q", format=fmt, title=title)])
    step = max(30, min(50, int(330 / max(len(labs), 1))))          # fits a half-width column for up to ~11 funds
    txt = base.mark_text(fontSize=11 if step >= 40 else 9.5, color=T.text).encode(text=alt.Text("v:Q", format=fmt))
    return (rect + txt).properties(width=alt.Step(step), height=alt.Step(min(step, 30)))


def correlation_chart(r: Rolling):
    return heatmap(r.corr, ".2f", [-1.0, 0.0, 1.0], [T.cyan, T.raised, T.amber], "Correlation")


def h2h_chart(r: Rolling, w: int, order: str = "input", top: int = 0):
    """Head-to-head matrix. ``order='score'`` sorts rows and columns by average win rate against the peers (best
    first, benchmark last); ``top`` > 0 outlines the best ``top`` rows and dims the rest. An 'Avg' column on the
    right holds that win rate, with the rank."""
    m = r.h2h.get(w)
    if m is None or m.empty:
        return None
    if order != "score" and not top:
        return heatmap(m, ".0f", [0.0, 50.0, 100.0], [T.coral, T.raised, T.teal], "% of windows ahead")
    labs = rr.h2h_order(m, r.bench, "score" if order == "score" else "input")
    m = m.reindex(index=labs, columns=labs)
    score = rr.h2h_scores(m, r.bench)
    ranked = [k for k in rr.h2h_order(m, r.bench, "score") if k != r.bench and pd.notna(score.get(k))]
    rank_of = {k: i for i, k in enumerate(ranked, start=1)}
    best = ranked[:top] if top else []
    df = m.reset_index(names="Row").melt("Row", var_name="Column", value_name="v").dropna()
    df["hi"] = df["Row"].isin(best) if best else True
    step = max(30, min(50, int(330 / max(len(labs), 1))))
    hsel = f"indexof([{', '.join(_js(k) for k in best)}], datum.value) >= 0"
    yaxis = alt.Axis(labelLimit=170, labelColor={"condition": {"test": hsel, "value": T.amber}, "value": T.text}
                     if best else T.text,
                     labelFontWeight={"condition": {"test": hsel, "value": "bold"}, "value": "normal"}
                     if best else "normal")
    y = alt.Y("Row:N", sort=labs, title=None, axis=yaxis)
    base = alt.Chart(df).encode(
        x=alt.X("Column:N", sort=labs, title=None, axis=alt.Axis(orient="top", labelAngle=-90, labelLimit=170,
                                                                  labelAlign="left", labelOverlap=False)), y=y)
    op = alt.condition("datum.hi", alt.value(1.0), alt.value(0.28))
    rect = base.mark_rect(stroke=T.bg, strokeWidth=1.5).encode(
        color=alt.Color("v:Q", scale=alt.Scale(domain=[0.0, 50.0, 100.0], range=[T.coral, T.raised, T.teal]),
                        legend=None), opacity=op,
        tooltip=["Row", "Column", alt.Tooltip("v:Q", format=".0f", title="% of windows ahead")])
    txt = base.mark_text(fontSize=11 if step >= 40 else 9.5, color=T.text).encode(
        text=alt.Text("v:Q", format=".0f"), opacity=op)
    sdf = pd.DataFrame([{"Row": k, "Column": "Avg", "v": score.get(k), "hi": (k in best) if best else True,
                         "lab": (f"{score.get(k):.0f}" if pd.notna(score.get(k)) else "—") +
                                (f"  #{rank_of[k]}" if k in rank_of else ("  bm" if k == r.bench else "")),
                         "Rank": rank_of.get(k)} for k in labs])
    sbase = alt.Chart(sdf).encode(
        x=alt.X("Column:N", title=None, axis=alt.Axis(orient="top", labelAngle=0, labelColor=T.amber)),
        y=alt.Y("Row:N", sort=labs, title=None, axis=None))
    srect = sbase.mark_rect(stroke=T.bg, strokeWidth=1.5).encode(
        color=alt.Color("v:Q", scale=alt.Scale(domain=[0.0, 50.0, 100.0], range=[T.coral, T.raised, T.teal]),
                        legend=None), opacity=op,
        tooltip=[alt.Tooltip("Row:N", title="Fund"), alt.Tooltip("v:Q", format=".1f", title="Avg % of windows ahead"),
                 alt.Tooltip("Rank:Q", title="Rank (peers)")])
    stxt = sbase.mark_text(fontSize=10.5, color=T.text, fontWeight="bold").encode(text="lab:N", opacity=op)
    layers = [rect, txt]
    if best:
        layers.append(alt.Chart(pd.DataFrame({"Row": best})).mark_rect(
            fill=None, stroke=T.amber, strokeWidth=1.6).encode(y=alt.Y("Row:N", sort=labs, title=None)))
    main = alt.layer(*layers).properties(width=alt.Step(step), height=alt.Step(min(step, 30)))
    side = (srect + stxt).properties(width=78, height=alt.Step(min(step, 30)))
    return alt.hconcat(main, side, spacing=8).resolve_scale(y="shared", color="shared")


def path_chart(r: Rolling, w: int | None, kind: str) -> alt.LayerChart | None:
    """'path': the rolling w-month return through time; 'drawdown': decline from the running peak."""
    if kind == "drawdown":
        df = r.drawdown.copy() if r.drawdown is not None else pd.DataFrame()
        ytitle = "Drawdown from peak (%)"
    else:
        df = r.series.get(w, pd.DataFrame()).copy()
        ytitle = f"{w}-month return" + (" (annualised, %)" if (w or 0) > 12 else " (%)")
    if df.empty:
        return None
    df.index = df.index.to_timestamp(how="end").normalize()
    long = df.reset_index(names="Month").melt("Month", var_name="Fund", value_name="v").dropna()
    labs = [k for k in r.labels if k in set(long["Fund"])]
    color = alt.Color("Fund:N", scale=_scale(r, labs), legend=alt.Legend(orient="bottom", title=None))
    tip = [alt.Tooltip("Month:T", format="%b %Y"), "Fund", alt.Tooltip("v:Q", format=".2f", title=ytitle)]
    if kind == "drawdown":
        main = alt.Chart(long).mark_area(opacity=0.16, line={"strokeWidth": 1.4}).encode(
            x=alt.X("Month:T", title=None), y=alt.Y("v:Q", title=ytitle, stack=None), color=color, tooltip=tip)
    else:
        main = alt.Chart(long).mark_line(strokeWidth=1.6).encode(
            x=alt.X("Month:T", title=None), y=alt.Y("v:Q", title=ytitle), color=color, tooltip=tip)
    zero = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(strokeDash=[4, 3], color=T.muted).encode(y="y:Q")
    return (main + zero).properties(height=340)


# --------------------------------------------------------------------------- rankings through time (quilt)
INK = "#000"             # black text on the bright tiles (same in the light export theme)
QUILT_TEXT_MAX = 18      # tiles carry a label + return up to this many columns
Y_EXTENT = 64            # fixed y-axis width so the box strip and the quilt line up column for column


def short_labels(labs: list[str], n: int = 10) -> dict[str, str]:
    """Tile labels: tickers stay as they are; long names lose the words every name starts with (e.g. a shared
    family name) and are cut to ``n`` characters."""
    words = [k.split() for k in labs]
    long_ = [w for k, w in zip(labs, words) if len(k) > n]          # tickers do not count
    common = 0
    if len(long_) > 1:
        while all(len(w) > common + 1 for w in long_) and len({w[common] for w in long_}) == 1:
            common += 1
    out = {}
    for k, w in zip(labs, words):
        s = k if len(k) <= n else " ".join(w[common:])
        out[k] = s if len(s) <= n else s[:n - 1] + "…"
    return out


def _periods(df: pd.DataFrame) -> list[str]:
    return list(dict.fromkeys(df.sort_values("col")["Period"]))


def _xaxis(periods: list[str], mode: str, show: bool) -> alt.Axis:
    if not show:
        return alt.Axis(labels=False, ticks=False, title=None, domain=False)
    if mode == "monthly":
        step = max(1, len(periods) // 14)
        return alt.Axis(values=periods[::-step][::-1], labelAngle=-45, title=None, labelColor=T.muted)
    return alt.Axis(labelAngle=0 if len(periods) <= 12 else -45, title=None, labelColor=T.text, labelLimit=120)


def quilt_parts(r: Rolling, w: int, mode: str = "blocks", anchor: str = "latest", color_by: str = "fund",
                focus: str | None = None, width: int | None = None):
    """(dispersion strip, quilt) or None. The strip shows, per period, the spread of the peers' returns (box =
    25th-75th, whiskers = best and worst, tick = median; grey diamond = benchmark; the focus fund as a dot).
    The quilt stacks each period's series from best (top) to worst; click a tile to follow that fund (double-click
    clears), or pass ``focus``. ``width``: fixed pixel width (exports); None = fill the container."""
    df = rr.rank_frame(r, w, mode, anchor)
    if df.empty or df["n"].max() < 1:
        return None
    bx = rr.period_box(df).drop(columns="end")
    df = df.drop(columns="end")                 # Periods are not JSON; the Window text carries the dates
    periods = _periods(df)
    labs = [k for k in r.labels if k in set(df["Fund"])]
    cols = len(periods)
    unit = " (annualised, %)" if w > 12 else " (%)"
    xsc = alt.Scale(domain=periods, paddingInner=0.08 if mode == "blocks" else 0.0, paddingOuter=0.02)
    x = lambda show: alt.X("Period:N", sort=periods, scale=xsc, axis=_xaxis(periods, mode, show))  # noqa: E731
    yax = dict(minExtent=Y_EXTENT, maxExtent=Y_EXTENT)
    size = {} if width is None else {"width": width}

    # ---- dispersion strip
    bx = bx.assign(spread_lab=bx["spread"].map(lambda v: "" if pd.isna(v) else f"Δ{v:.0f}"))
    btip = [alt.Tooltip("Window:N", title="Window"), alt.Tooltip("n:Q", title="Peers"),
            alt.Tooltip("max:Q", format=".2f", title="Best"), alt.Tooltip("q3:Q", format=".2f", title="75th pct"),
            alt.Tooltip("median:Q", format=".2f", title="Median"), alt.Tooltip("q1:Q", format=".2f", title="25th pct"),
            alt.Tooltip("min:Q", format=".2f", title="Worst"),
            alt.Tooltip("spread:Q", format=".2f", title="Best - worst (pts)")]
    if r.bench:
        btip.append(alt.Tooltip("bench_ret:Q", format=".2f", title=f"{r.bench} (benchmark)"))
    yb = alt.Y("min:Q", title="Return" + unit, scale=alt.Scale(zero=False, nice=True),
               axis=alt.Axis(titleFontSize=9, tickCount=4, **yax))
    bb = alt.Chart(bx).encode(x=x(False), tooltip=btip)
    if mode == "monthly":
        strip = [bb.mark_area(opacity=0.16, color=T.ice).encode(y=yb, y2="max:Q"),
                 bb.mark_area(opacity=0.34, color=T.ice).encode(y="q1:Q", y2="q3:Q"),
                 bb.mark_line(color=T.text, strokeWidth=1.4).encode(y="median:Q")]
    else:
        strip = [bb.mark_rule(color=T.muted, strokeWidth=1.2).encode(y=yb, y2="max:Q"),
                 bb.mark_bar(color=T.ice, opacity=0.42, width={"band": 0.75}).encode(y="q1:Q", y2="q3:Q"),
                 bb.mark_tick(color=T.text, thickness=2).encode(y="median:Q")]
        if cols <= QUILT_TEXT_MAX:
            strip.append(bb.mark_text(dy=-7, fontSize=9, color=T.faint).encode(y="max:Q", text="spread_lab:N"))
    if r.bench and bx["bench_ret"].notna().any():
        strip.append(alt.Chart(bx.dropna(subset=["bench_ret"])).mark_point(
            shape="diamond", filled=True, size=46, color=T.muted, opacity=0.95).encode(
            x=x(False), y="bench_ret:Q", tooltip=btip))
    if focus and focus in labs and focus != r.bench:
        fdf = df[df["Fund"] == focus]
        strip.append(alt.Chart(fdf).mark_point(filled=True, size=64, stroke=T.text, strokeWidth=1).encode(
            x=x(False), y="ret:Q", color=alt.value(colors(r)[focus]),
            tooltip=["Fund", "Window", alt.Tooltip("ret:Q", format=".2f", title="Return" + unit)]))
    lo, hi = float(np.nanmin(bx["min"])), float(np.nanmax(bx["max"]))
    if lo < 0 < hi:
        strip.insert(0, alt.Chart(pd.DataFrame({"y": [0.0]})).mark_rule(strokeDash=[4, 3], color=T.faint)
                     .encode(y="y:Q"))
    strip_chart = alt.layer(*strip).properties(height=150, **size)

    # ---- quilt
    q = df.merge(bx[["col", "median", "spread"]], on="col", how="left")
    q["lab"] = q["Fund"].map(short_labels(labs))
    q["retlab"] = q["ret"].map(lambda v: f"{v:.1f}%")
    q["Rank"] = [("benchmark (not ranked)" if b else f"{int(k)} of {int(n)}")
                 for b, k, n in zip(q["bench"], q["rank"], q["n"])]
    mx = float(np.nanmax(np.abs(q["ret"]))) or 1.0
    if color_by == "return":
        q["ink"] = [INK if abs(v) / mx > 0.5 else T.text for v in q["ret"]]
        color = alt.Color("ret:Q", scale=alt.Scale(domain=[-mx, 0.0, mx], range=[T.coral, T.raised, T.teal]),
                          legend=alt.Legend(orient="bottom", title="Return" + unit, direction="horizontal",
                                            gradientLength=220))
    else:
        q["ink"] = INK
        color = alt.Color("Fund:N", scale=_scale(r, labs),
                          legend=alt.Legend(orient="bottom", title=None, columns=min(5, len(labs)),
                                            labelLimit=220))
    sel = alt.selection_point(name="hl", fields=["Fund"], on="click", clear="dblclick",
                              value=[{"Fund": focus}] if focus in labs else alt.Undefined)
    nslot = int(q["slot"].max())
    y = alt.Y("slot:O", sort="ascending", title="Rank · best at top",
              axis=alt.Axis(labels=False, ticks=False, domain=False, titleFontSize=9, **yax))
    qtip = ["Fund", alt.Tooltip("Name:N", title="Fund name"), "Window",
            alt.Tooltip("ret:Q", format=".2f", title="Return" + unit), "Rank",
            alt.Tooltip("median:Q", format=".2f", title="Peer median"),
            alt.Tooltip("spread:Q", format=".2f", title="Peer best - worst (pts)")]
    base = alt.Chart(q).encode(x=x(True), y=y)
    op = alt.condition(sel, alt.value(1.0), alt.value(0.2))
    tiles = base.mark_rect(cornerRadius=2, strokeWidth=2).encode(
        color=color, opacity=op, tooltip=qtip,
        stroke=alt.condition(sel, alt.value(T.text), alt.value(T.bg), empty=False),
        strokeDash=alt.condition("datum.bench", alt.value([3, 2]), alt.value([1, 0]))).add_params(sel)
    layers = [tiles]
    path = alt.Chart(q).mark_line(color=T.text, strokeWidth=1.6, opacity=0.75, interpolate="monotone").encode(
        x=alt.X("Period:N", sort=periods, scale=xsc, bandPosition=0.5),
        y=alt.Y("slot:O", sort="ascending", bandPosition=0.5)).transform_filter(
        {"param": "hl", "empty": False})
    layers.append(path)
    if mode == "blocks" and cols <= QUILT_TEXT_MAX:
        layers.append(base.mark_text(dy=-6, fontSize=10, fontWeight="bold").encode(
            text="lab:N", color=alt.Color("ink:N", scale=None), opacity=op, tooltip=qtip))
        layers.append(base.mark_text(dy=8, fontSize=9.5).encode(
            text="retlab:N", color=alt.Color("ink:N", scale=None), opacity=op, tooltip=qtip))
    row_px = 44 if mode == "blocks" else 24
    quilt_chart = alt.layer(*layers).resolve_scale(color="independent").properties(height=row_px * nslot, **size)
    return strip_chart, quilt_chart


def quilt_figure(r: Rolling, w: int, mode: str = "blocks", anchor: str = "latest", color_by: str = "fund",
                 focus: str | None = None, width: int = 1040):
    """Dispersion strip over the quilt as one chart (fixed width), for the report and workbook images."""
    parts = quilt_parts(r, w, mode, anchor, color_by, focus, width)
    if parts is None:
        return None
    return alt.vconcat(*parts, spacing=6).resolve_scale(x="shared")


def _ramp(n: int) -> list[str]:
    """n colours from teal (1st) through grey to coral (last)."""
    def rgb(h):
        h = h.lstrip("#")
        return [int(h[i:i + 2], 16) for i in (0, 2, 4)]
    stops = [rgb(T.teal), rgb(T.faint), rgb(T.coral)]
    out = []
    for i in range(n):
        t = 0.0 if n == 1 else i / (n - 1)
        a, b, u = (stops[0], stops[1], t * 2) if t <= 0.5 else (stops[1], stops[2], (t - 0.5) * 2)
        out.append("#" + "".join(f"{round(x + (y - x) * u):02x}" for x, y in zip(a, b)))
    return out


def scoreboard_chart(r: Rolling, w: int, mode: str = "blocks", anchor: str = "latest", top: int = 3):
    """How often each peer finished at each rank: one stacked bar per fund (teal = 1st ... coral = last), best
    average rank at the top, with the average rank and % of periods 1st / in the top ``top`` at the right."""
    df = rr.rank_frame(r, w, mode, anchor)
    sb = rr.scoreboard(df, top, r.labels)
    if sb.empty:
        return None
    cnt = rr.rank_counts(df)
    nmax = int(max(cnt.columns)) if not cnt.empty else 1
    rows = []
    for k in sb["Fund"]:
        tot = float(cnt.loc[k].sum())
        for rank, c_ in cnt.loc[k].items():
            if c_:
                rows.append({"Fund": k, "rank": int(rank), "periods": int(c_), "share": c_ / tot * 100,
                             "Finish": f"#{int(rank)}"})
    long = pd.DataFrame(rows)
    order = list(sb["Fund"])
    txt = sb.assign(x=100.0, lab=[f"avg #{a:.1f} · 1st {f:.0f}% · top-{top} {t:.0f}%"
                                  for a, f, t in zip(sb["avg_rank"], sb["first"], sb["top"])])
    y = alt.Y("Fund:N", sort=order, title=None, axis=alt.Axis(labelLimit=200, labelColor=T.text))
    bars = alt.Chart(long).mark_bar(height={"band": 0.62}, stroke=T.bg, strokeWidth=1).encode(
        y=y, x=alt.X("share:Q", stack="zero", title="% of periods at each finish", scale=alt.Scale(domain=[0, 100])),
        color=alt.Color("rank:O", scale=alt.Scale(domain=list(range(1, nmax + 1)), range=_ramp(nmax)),
                        legend=alt.Legend(orient="bottom", title="Finish (1 = best)", direction="horizontal")),
        order=alt.Order("rank:Q"),
        tooltip=["Fund", "Finish", alt.Tooltip("periods:Q", title="Periods"),
                 alt.Tooltip("share:Q", format=".0f", title="% of periods")])
    lab = alt.Chart(txt).mark_text(align="left", dx=8, fontSize=10, color=T.muted).encode(y=y, x="x:Q", text="lab:N")
    return alt.layer(bars, lab).properties(height=max(120, 30 * len(order) + 30))
