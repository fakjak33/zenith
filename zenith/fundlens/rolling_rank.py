"""FUNDLENS · how the funds ranked against each other through time (rankings quilt, rank scoreboard and the
head-to-head order). Every number is read from ``Rolling.series`` (the same window returns as the rest of the
tab); nothing here is recomputed from the monthly returns.

Columns ("periods") are either back-to-back, non-overlapping windows of the chosen length (``blocks``) or every
window end (``monthly``, overlapping). The benchmark, if any, is shown where its return would place it but is
never counted in a rank, the same rule as the peer rankings elsewhere on the tab.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .rolling import Rolling

MODES = {"blocks": "Back-to-back", "monthly": "Every month-end"}
ANCHORS = {"latest": "End at the latest month", "calendar": "Calendar year-ends"}


def period_ends(r: Rolling, w: int, mode: str = "blocks", anchor: str = "latest") -> list[pd.Period]:
    """Window-end months used as columns, oldest first. ``blocks`` steps back ``w`` months at a time from the
    latest window end (or from the last December with ``anchor='calendar'``, for windows of whole years)."""
    roll = r.series.get(w)
    if roll is None or roll.empty:
        return []
    idx = roll.dropna(how="all").index
    if idx.empty:
        return []
    if mode == "monthly":
        return list(idx)
    last = idx.max()
    if anchor == "calendar" and w % 12 == 0:
        last = pd.Period(year=last.year if last.month == 12 else last.year - 1, month=12, freq="M")
    ends, e, first = [], last, idx.min()
    have = set(idx)
    while e >= first:
        if e in have:
            ends.append(e)
        e = e - w
    return sorted(ends)


def period_label(end: pd.Period, w: int, mode: str = "blocks") -> str:
    """Short column label: '2023' for a calendar year, '2021-23' for whole calendar years, else 'Dec 22-Nov 23';
    every month-end mode uses the end month ('Nov 23')."""
    if mode == "monthly":
        return end.strftime("%b %y")
    start = end - (w - 1)
    if end.month == 12 and w % 12 == 0:
        return str(end.year) if w == 12 else f"{start.year}-{str(end.year)[2:]}"
    return f"{start.strftime('%b %y')}-{end.strftime('%b %y')}"


def window_text(end: pd.Period, w: int) -> str:
    start = end - (w - 1)
    return f"{start.strftime('%b %Y')} - {end.strftime('%b %Y')} ({w} months)"


def rank_frame(r: Rolling, w: int, mode: str = "blocks", anchor: str = "latest") -> pd.DataFrame:
    """One row per (period, series) with a return: col (0..), Period (label), Window (text), end, Fund, Name,
    ret (%), rank (1 = best among peers; NaN for the benchmark), n (peers ranked that period), slot (position
    among every series shown, benchmark included, 1 = top), bench (bool), score (100 = best peer, 0 = worst).
    Ties share the better rank and keep upload order on screen."""
    cols = ["col", "Period", "Window", "end", "Fund", "Name", "ret", "rank", "n", "slot", "bench", "score"]
    roll = r.series.get(w, pd.DataFrame())
    ends = period_ends(r, w, mode, anchor)
    if not ends:
        return pd.DataFrame(columns=cols)
    labs = [k for k in r.labels if k in roll.columns]
    peers = [k for k in labs if k != r.bench]
    rows = []
    for i, e in enumerate(ends):
        v = roll.loc[e, labs].astype(float)
        pv = v[peers].dropna()
        ranks = pv.rank(ascending=False, method="min")
        n = len(pv)
        shown = v.dropna().sort_values(ascending=False, kind="stable")
        lab, txt = period_label(e, w, mode), window_text(e, w)
        for slot, (k, x) in enumerate(shown.items(), start=1):
            rk = float(ranks[k]) if k in ranks.index else np.nan
            rows.append({"col": i, "Period": lab, "Window": txt, "end": e, "Fund": k, "Name": r.names.get(k, k),
                         "ret": float(x), "rank": rk, "n": n, "slot": slot, "bench": k == r.bench,
                         "score": (100.0 * (n - rk) / (n - 1) if n > 1 else 100.0) if not np.isnan(rk) else np.nan})
    return pd.DataFrame(rows, columns=cols)


def period_box(df: pd.DataFrame) -> pd.DataFrame:
    """Per period, the spread of the peers' returns (benchmark left out): min, q1, median, q3, max (linear
    interpolation, as the percentiles elsewhere), spread = max - min, iqr, n, and the benchmark's return."""
    out = []
    for (i, lab), g in df.groupby(["col", "Period"], sort=True):
        p = g.loc[~g["bench"], "ret"].to_numpy(float)
        b = g.loc[g["bench"], "ret"]
        row = {"col": i, "Period": lab, "Window": g["Window"].iloc[0], "end": g["end"].iloc[0], "n": len(p),
               "bench_ret": float(b.iloc[0]) if len(b) else np.nan}
        if len(p):
            q0, q1, q2, q3, q4 = np.percentile(p, [0, 25, 50, 75, 100])
            row.update({"min": q0, "q1": q1, "median": q2, "q3": q3, "max": q4, "spread": q4 - q0, "iqr": q3 - q1})
        else:
            row.update({k: np.nan for k in ("min", "q1", "median", "q3", "max", "spread", "iqr")})
        out.append(row)
    return pd.DataFrame(out)


def scoreboard(df: pd.DataFrame, top: int = 3, labels: list[str] | None = None) -> pd.DataFrame:
    """Per peer: periods ranked, average and median rank, % of periods ranked 1st / in the top ``top`` / last,
    best and worst rank; best average rank first (ties: more 1st places, then upload order)."""
    p = df[~df["bench"] & df["rank"].notna()]
    if p.empty:
        return pd.DataFrame(columns=["Fund", "periods", "avg_rank", "median_rank", "first", "top", "last", "best",
                                     "worst", "avg_score"])
    order = {k: i for i, k in enumerate(labels or list(dict.fromkeys(df["Fund"])))}
    rows = []
    for k, g in p.groupby("Fund", sort=False):
        rows.append({"Fund": k, "periods": len(g), "avg_rank": float(g["rank"].mean()),
                     "median_rank": float(g["rank"].median()),
                     "first": float((g["rank"] == 1).mean() * 100), "top": float((g["rank"] <= top).mean() * 100),
                     "last": float(((g["rank"] == g["n"]) & (g["n"] > 1)).mean() * 100),
                     "best": int(g["rank"].min()), "worst": int(g["rank"].max()),
                     "avg_score": float(g["score"].mean())})
    out = pd.DataFrame(rows)
    out["_o"] = out["Fund"].map(order)
    return out.sort_values(["avg_rank", "first", "_o"], ascending=[True, False, True]).drop(columns="_o") \
        .reset_index(drop=True)


def rank_counts(df: pd.DataFrame) -> pd.DataFrame:
    """Fund x rank: number of periods each peer finished at each rank."""
    p = df[~df["bench"] & df["rank"].notna()]
    if p.empty:
        return pd.DataFrame()
    return p.pivot_table(index="Fund", columns="rank", values="ret", aggfunc="count", fill_value=0)


def h2h_scores(m: pd.DataFrame | None, bench: str | None = None) -> pd.Series:
    """Each series' average head-to-head win rate against the peers (benchmark column left out of the average,
    the diagonal ignored)."""
    if m is None or m.empty:
        return pd.Series(dtype=float)
    peer_cols = [k for k in m.columns if k != bench]
    out = {}
    for a in m.index:
        vals = m.loc[a, [k for k in peer_cols if k != a]].dropna()
        out[a] = float(vals.mean()) if len(vals) else np.nan
    return pd.Series(out)


def h2h_order(m: pd.DataFrame | None, bench: str | None = None, how: str = "score") -> list[str]:
    """Row/column order for the head-to-head matrix: best average win rate first (``score``) or upload order;
    the benchmark always last."""
    if m is None or m.empty:
        return []
    labs = list(m.index)
    if how == "score":
        s = h2h_scores(m, bench)
        labs = sorted(labs, key=lambda k: (np.isnan(s.get(k, np.nan)), -(s.get(k) if pd.notna(s.get(k)) else 0),
                                           labs.index(k)))
    return [k for k in labs if k != bench] + [k for k in labs if k == bench]


def period_table(df: pd.DataFrame, labels: list[str] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(returns, within-period scores): series down (upload order, benchmark last), periods across."""
    if df.empty:
        return pd.DataFrame(), pd.DataFrame()
    seen = set(df["Fund"])
    funds = [k for k in (labels or list(dict.fromkeys(df["Fund"]))) if k in seen]
    bench = df.loc[df["bench"], "Fund"].unique().tolist()
    funds = [k for k in funds if k not in bench] + bench
    periods = list(dict.fromkeys(df.sort_values("col")["Period"]))
    ret = df.pivot(index="Fund", columns="Period", values="ret").reindex(index=funds, columns=periods)
    sc = df.pivot(index="Fund", columns="Period", values="score").reindex(index=funds, columns=periods)
    return ret, sc
