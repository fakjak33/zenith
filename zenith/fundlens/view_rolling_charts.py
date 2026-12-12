"""FUNDLENS · charts for the Rolling returns tab: distribution ridgeline / overlay / grid, comparison heatmaps,
return-range ladder and drawdown paths. Every chart takes a ``Rolling`` and returns an Altair chart (or None when
there is nothing to draw); the numbers come from ``rolling_stats`` so the charts match the tables."""
from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd

from ..config import THEME as T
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


def order_labels(r: Rolling, w: int, how: str = "input") -> list[str]:
    """Series with at least one window, in input order or by median (best first); benchmark last."""
    roll = r.series.get(w, pd.DataFrame())
    labs = [k for k in r.labels if k in roll and roll[k].notna().any()]
    if how == "median":
        labs.sort(key=lambda k: -(roll[k].median()))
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
    """Range of window returns per fund, best median first: thin line = 5th-95th percentile, thick bar =
    25th-75th, dot = median, tick = mean; the standard deviation is printed at the right."""
    labs = order_labels(r, w, how)
    rows = []
    for k in labs:
        sm = _summary(r, w, k)
        if sm["p5"] is None or pd.isna(sm["p5"]):
            continue
        rows.append({"Fund": k, **{s_: sm[s_] for s_ in ("p5", "p25", "median", "p75", "p95", "mean", "std")},
                     "sd": f"σ {sm['std']:.1f}" if sm["std"] is not None and pd.notna(sm["std"]) else ""})
    if not rows:
        return None
    df = pd.DataFrame(rows)
    order = list(df["Fund"])
    color = alt.Color("Fund:N", scale=_scale(r, order), legend=None)
    tip = ["Fund"] + [alt.Tooltip(f"{s_}:Q", format=".2f", title=t) for s_, t in
                      (("p5", "5th pct"), ("p25", "25th pct"), ("median", "Median"), ("mean", "Mean"),
                       ("p75", "75th pct"), ("p95", "95th pct"), ("std", "Std dev (pts)"))]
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


def h2h_chart(r: Rolling, w: int):
    return heatmap(r.h2h.get(w), ".0f", [0.0, 50.0, 100.0], [T.coral, T.raised, T.teal], "% of windows ahead")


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
