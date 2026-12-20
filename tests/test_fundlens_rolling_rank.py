"""FUNDLENS rankings through time, focus mode, sort orders and the report builder (synthetic data only)."""
import io
import json

import numpy as np
import openpyxl
import pandas as pd
import pytest

from zenith.fundlens import report as rp
from zenith.fundlens import rolling_rank as rr
from zenith.fundlens import view_rolling_charts as ch
from zenith.fundlens.demo import hypo_etf_funds, hypo_mf_funds, hypo_spreadsheetml
from zenith.fundlens.render_xlsx import write_rolling_workbook
from zenith.fundlens.rolling import FundSeries, analyse, compute_rolling, load_hypo
from zenith.fundlens.view import heat_css

from .conftest import SYNTH_TBILL  # noqa: F401  (conftest stubs FRED)

BENCH = "Synthetic Total Market Index ETF (Market Return)"


@pytest.fixture(scope="module")
def hypo(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("hypo")
    paths = []
    for n, f in (("etf.xls", hypo_etf_funds), ("mf.xls", hypo_mf_funds)):
        p = tmp / n
        p.write_bytes(hypo_spreadsheetml(f()))
        paths.append(p)
    return load_hypo(paths)


@pytest.fixture(scope="module")
def r(hypo):
    return analyse(hypo, windows=(12, 36), period="own", bench=BENCH)


def _toy(months: int = 36):
    """Three funds with constant monthly returns (A > B > C) and a benchmark in between."""
    idx = pd.period_range("2020-01", periods=months, freq="M")
    mk = lambda n, v: FundSeries(n, "f", pd.Series(v, index=idx))            # noqa: E731
    return compute_rolling([mk("A", 1.0), mk("B", 0.5), mk("C", -0.2), mk("IDX", 0.7)], (12,), bench="IDX")


# --------------------------------------------------------------------------- rankings
def test_blocks_are_back_to_back_and_end_at_the_latest_month():
    r = _toy(40)
    ends = rr.period_ends(r, 12, "blocks", "latest")
    assert ends[-1] == r.end and all((b - a).n == 12 for a, b in zip(ends, ends[1:]))
    assert len(ends) == 3                                     # 40 months -> 29 window ends -> 3 whole blocks
    assert len(rr.period_ends(r, 12, "monthly")) == 29


def test_calendar_anchor_ends_in_december():
    r = _toy(40)                                               # Jan 2020 - Apr 2023
    ends = rr.period_ends(r, 12, "blocks", "calendar")
    assert [e.month for e in ends] == [12, 12, 12] and ends[-1].year == 2022
    assert rr.period_label(ends[-1], 12) == "2022"


def test_ranks_leave_the_benchmark_out_but_place_it_by_return():
    df = rr.rank_frame(_toy(), 12)
    first = df[df["col"] == 0].set_index("Fund")
    assert first.loc["A", "rank"] == 1 and first.loc["B", "rank"] == 2 and first.loc["C", "rank"] == 3
    assert np.isnan(first.loc["IDX", "rank"]) and first.loc["IDX", "slot"] == 2   # between A and B
    assert (first["n"] == 3).all()
    assert first.loc["A", "score"] == 100 and first.loc["C", "score"] == 0


def test_returns_match_the_rolling_series(r):
    df = rr.rank_frame(r, 12)
    for _, x in df.iterrows():
        assert x["ret"] == pytest.approx(r.series[12].at[x["end"], x["Fund"]])


def test_period_box_and_scoreboard(r):
    df = rr.rank_frame(r, 12)
    box = rr.period_box(df)
    for _, b in box.iterrows():
        peers = df[(df["col"] == b["col"]) & ~df["bench"]]["ret"]
        assert b["max"] == pytest.approx(peers.max()) and b["min"] == pytest.approx(peers.min())
        assert b["median"] == pytest.approx(peers.median()) and b["spread"] == pytest.approx(peers.max() - peers.min())
    sb = rr.scoreboard(df, 3, r.labels)
    assert list(sb["avg_rank"]) == sorted(sb["avg_rank"])
    assert r.bench not in set(sb["Fund"])
    toy = rr.scoreboard(rr.rank_frame(_toy(), 12), 1)
    assert list(toy["Fund"]) == ["A", "B", "C"] and toy.iloc[0]["first"] == 100


def test_h2h_order_and_scores():
    r = _toy()
    m = r.h2h[12]
    assert rr.h2h_order(m, r.bench, "score") == ["A", "B", "C", "IDX"]
    s = rr.h2h_scores(m, r.bench)
    assert s["A"] == 100 and s["C"] == 0                       # benchmark column left out of the average


def test_sort_orders_for_the_range_ladder():
    r = _toy()
    assert ch.order_labels(r, 12, "median") == ["A", "B", "C", "IDX"]
    assert ch.order_labels(r, 12, "input") == ["A", "B", "C", "IDX"]
    idx = pd.period_range("2020-01", periods=36, freq="M")
    rng = np.random.default_rng(1)
    calm = FundSeries("Calm", "f", pd.Series(0.5 + rng.normal(0, 0.2, 36), index=idx))
    wild = FundSeries("Wild", "f", pd.Series(0.9 + rng.normal(0, 4.0, 36), index=idx))
    r2 = compute_rolling([wild, calm], (12,))
    assert ch.order_labels(r2, 12, "std")[0] == "Calm" and ch.order_labels(r2, 12, "width")[0] == "Calm"


def test_short_labels_drop_a_shared_first_word():
    out = ch.short_labels(["Synthetic Growth Fund", "Synthetic Value Fund", "SPY"])
    assert out["SPY"] == "SPY" and out["Synthetic Growth Fund"].startswith("Growth")


# --------------------------------------------------------------------------- focus
def test_focus_recomputes_as_if_only_those_funds_were_uploaded(hypo):
    full = analyse(hypo, windows=(12,), bench=BENCH)
    pick = [f.name for f in hypo.funds if "Quality" in f.name or "Growth" in f.name]
    sub = analyse(hypo, windows=(12,), bench=BENCH, only=pick)
    assert len(sub.labels) == 3 and sub.bench in sub.labels and sub.focus
    assert sub.notes[0].startswith("Focused on 3 of")
    assert sub.start <= full.start                             # common period can only get longer
    alone = analyse(load_like(hypo, pick + [BENCH]), windows=(12,), bench=BENCH)
    pd.testing.assert_frame_equal(sub.stats, alone.stats)


def load_like(h, names):
    from dataclasses import replace
    return replace(h, funds=[f for f in h.funds if f.name in names])


def test_no_focus_keeps_everything(hypo):
    r = analyse(hypo, windows=(12,), only=None)
    assert r.focus is None and len(r.labels) == len(hypo.funds)


# --------------------------------------------------------------------------- report and workbook
def test_report_sections_build_in_both_formats(r):
    items = rp.build_items(r, {"rank_focus": r.peers[0], "range_order": "std"}, list(rp.SECTIONS), heat_css)
    keys = [i.key for i in items]
    assert {"summary", "range", "h2h", "rankings", "scoreboard", "periods", "stats", "method"} <= set(keys)
    html = rp.html_report(r, items, "light")
    assert html.startswith("<!DOCTYPE html>") and "vegaEmbed" in html and "not for redistribution" in html
    assert "#000000" not in html.split("<script>")[0].split("<style>")[1].split("</style>")[0]
    pdf = rp.pdf_report(r, items[:3], "dark")
    assert pdf[:5] == b"%PDF-" and len(pdf) > 20_000


def test_light_theme_swaps_chrome_but_not_data_colours(r):
    spec = rp.export_spec(ch.ladder(r, 12), "light")
    txt = json.dumps(spec)
    assert ch.T.text not in txt and ch.T.teal in txt and spec["width"] == rp.WIDTH
    assert "monospace" in spec["config"]["font"]


def test_png_has_text(r):
    from PIL import Image
    data = rp.png(ch.scoreboard_chart(r, 12), "dark", 1.0)
    img = Image.open(io.BytesIO(data)).convert("L")
    assert img.size[0] > 500 and len(np.unique(np.asarray(img))) > 20      # not a blank picture


def test_workbook_rankings_and_chart_tabs(r, tmp_path):
    png = rp.png(ch.ladder(r, 12), "light", 1.0)
    wb = openpyxl.load_workbook(write_rolling_workbook(r, tmp_path, charts=[("Range", png)]))
    assert {"Rolling Rankings", "Rolling Charts"} <= set(wb.sheetnames)
    ws = wb["Rolling Rankings"]
    vals = [c.value for row in ws.iter_rows() for c in row if isinstance(c.value, str)]
    assert any(v.startswith("#1 ") for v in vals) and any(v.startswith("bm ") for v in vals)
    assert len(wb["Rolling Charts"]._images) == 1
    comp = wb["Rolling Comparison"]
    assert any(isinstance(c.value, str) and c.value.startswith("Avg vs peers") for row in comp.iter_rows() for c in row)
