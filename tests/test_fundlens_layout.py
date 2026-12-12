"""Metrics-down vs funds-down workbooks hold the SAME data: only cell positions differ.

For every sheet that can be laid out either way, each (fund, metric) cell must carry the identical
value, number format and colour in both layouts - the guarantee that transposing cannot alter data.
"""
import openpyxl
import pytest

from zenith.fundlens.demo import write_approved, write_transposed
from zenith.fundlens.engine import run
from zenith.fundlens.render_xlsx import CALC_MARK, write_workbook

from .test_fundlens_multifile import TICK, make_files

SWAPPABLE = ["Master Ranking", "Pillar Scorecard", "Calendar Years", "Risk & Fit", "Sensitivity", "Recency Check",
             "Portfolio", "Medalist Inputs"]
GROUP_BAND = "00EEF2F8"          # funds-down lens rows are banded by group; metrics-down uses a group header row


def _bare(h):
    """Header without the calculated-value mark (the mark itself is checked in test_calculated_marks)."""
    return h[:-len(CALC_MARK) - 1] if isinstance(h, str) and h.endswith(" " + CALC_MARK) else h


def _cell(c):
    fill = c.fill.fgColor.rgb if c.fill and c.fill.fill_type == "solid" else None
    return c.value, (c.number_format if c.value is not None else None), fill


def funds_down(ws):
    """[(item ordinal, header ordinal) -> cell] for a one-row-per-fund table, plus tickers and headers."""
    hdr = next(r for r in range(1, 5) if any(ws.cell(r, k).value == "Ticker" for k in range(1, ws.max_column + 1)))
    heads = [ws.cell(hdr, k).value for k in range(1, ws.max_column + 1)]
    tcol = heads.index("Ticker") + 1
    items = []
    r = hdr + 1
    while ws.cell(r, tcol).value not in (None, ""):
        items.append(r)
        r += 1
    keep = [k for k in range(1, len(heads) + 1) if k != tcol and heads[k - 1]]
    cells = {(i, j): _cell(ws.cell(row, k)) for i, row in enumerate(items) for j, k in enumerate(keep)}
    return cells, [ws.cell(row, tcol).value for row in items], [_bare(heads[k - 1].replace("\n", " ")) for k in keep]


def metrics_down(ws):
    hdr = next(r for r in range(1, 6) if ws.cell(r, 2).value == "Ticker")
    tick, k = [], 3
    while ws.cell(hdr, k).value not in (None, "", "Benchmark"):
        tick.append(ws.cell(hdr, k).value)
        k += 1
    rows = list(range(hdr + 1, ws.max_row + 1))
    cells = {(i, j): _cell(ws.cell(r, 3 + i)) for j, r in enumerate(rows) for i in range(len(tick))}
    return cells, tick, [_bare(ws.cell(r, 2).value) for r in rows]


@pytest.fixture(scope="module", params=["demo", "multifile"])
def books(request, tmp_path_factory):
    """Demo export (lenses, calendar years) and a multi-file export (sectors, Medalist, benchmark row)."""
    tmp = tmp_path_factory.mktemp("layout")
    if request.param == "demo":
        paths, sl = [write_transposed(tmp / "x.xlsx", n=14)], ["CCC", "AAA", "HHH"]
    else:
        paths, sl = make_files(tmp / "in"), list(TICK[:3])
    comps = run(paths, approved_path=write_approved(tmp / "a.xlsx", ["AAA", "CCC"]), shortlist=sl)
    c = comps[0]
    a = openpyxl.load_workbook(write_workbook(c, tmp / "fd", layout="funds_down"))
    b = openpyxl.load_workbook(write_workbook(c, tmp / "md", layout="metrics_down"))
    return a, b, set(sl)


def test_default_layout_is_metrics_down(tmp_path):
    c = run([write_transposed(tmp_path / "x.xlsx", n=8)])[0]
    wb = openpyxl.load_workbook(write_workbook(c, tmp_path))
    assert wb["Master Ranking"].cell(1, 2).value == "Ticker" or wb["Master Ranking"].cell(2, 2).value == "Ticker"


@pytest.mark.parametrize("sheet", SWAPPABLE + ["Lens"])
def test_same_values_formats_and_colours_in_both_layouts(books, sheet):
    a, b, _ = books
    names = [n for n in a.sheetnames if n == sheet or (sheet == "Lens" and n.startswith("Lens - "))]
    if not names:
        pytest.skip(f"{sheet} not produced for this fixture")
    for name in names:
        fd, fd_tick, fd_heads = funds_down(a[name])
        md, md_tick, md_heads = metrics_down(b[name])
        assert fd_tick == md_tick, name
        assert fd_heads == md_heads, name
        assert len(fd) == len(md) and len(fd) > 0
        for key, (v, fmt, fill) in fd.items():
            mv, mfmt, mfill = md[key]
            assert mv == v and mfmt == fmt, (name, key, fd_heads[key[1]], v, mv)
            if fill != GROUP_BAND:
                assert mfill == fill, (name, key, fd_heads[key[1]], fill, mfill)


def test_benchmark_values_identical(books):
    a, b, _ = books
    ws_a, ws_b = a["Master Ranking"], b["Master Ranking"]
    _, _, heads = funds_down(ws_a)
    bench_row = next((r for r in range(1, ws_a.max_row + 1)
                      if str(ws_a.cell(r, 4).value or "").startswith("Benchmark")), None)
    if bench_row is None:
        pytest.skip("this fixture has no benchmark row")
    hdr = next(r for r in range(1, 6) if ws_b.cell(r, 2).value == "Ticker")
    bcol = next(k for k in range(3, ws_b.max_column + 1) if ws_b.cell(hdr, k).value == "Benchmark")
    fd_vals = {}
    hrow = next(r for r in range(1, 5) if ws_a.cell(r, 3).value == "Ticker")
    for k in range(1, ws_a.max_column + 1):
        h = ws_a.cell(hrow, k).value
        v = ws_a.cell(bench_row, k).value
        if h and isinstance(v, (int, float)):
            fd_vals.setdefault(h.replace("\n", " "), []).append(v)
    md_vals = {}
    for r in range(hdr + 1, ws_b.max_row + 1):
        v = ws_b.cell(r, bcol).value
        if isinstance(v, (int, float)):
            md_vals.setdefault(ws_b.cell(r, 2).value, []).append(v)
    assert fd_vals and fd_vals == md_vals


def test_shortlist_tab_matches_master_ranking(books):
    """The shortlist tab (always metrics-down) shows exactly the Master Ranking values for its funds."""
    a, b, wanted = books
    master, m_tick, m_heads = funds_down(a["Master Ranking"])
    body_heads = [h for h in m_heads if h not in ("Rank", "Fund")]
    for wb in (a, b):
        cells, s_tick, s_heads = metrics_down(wb["SL - Shortlist"])
        assert set(s_tick) == wanted
        assert s_heads[:3] == ["Rank (all funds)", "Rank in this list", "Fund"] and s_heads[3:] == body_heads
        pairs = [(0, m_heads.index("Rank")), (2, m_heads.index("Fund"))] +                 [(3 + n, m_heads.index(h) if m_heads.count(h) == 1 else None) for n, h in enumerate(body_heads)]
        for i, t in enumerate(s_tick):
            mi = m_tick.index(t)
            assert cells[(i, 1)][0] == i + 1                       # rank within the list, in rank order
            for sj, mj in pairs:
                if mj is not None:
                    assert cells[(i, sj)][:2] == master[(mi, mj)][:2], (t, s_heads[sj])


def test_calculated_marks(books):
    """Values FundLens works out are marked; Morningstar's own figures are not - in both layouts alike."""
    a, b, _ = books
    _, _, fd = funds_down_raw(a["Master Ranking"])
    marked = {h for h in fd if h.endswith(CALC_MARK)}
    assert {"Rank " + CALC_MARK, "Composite (Adjusted) " + CALC_MARK, "Tier " + CALC_MARK} <= marked
    assert "Ticker" in fd and "Fund" in fd and not any(h.startswith("Ticker ") for h in marked)
    md = {b["Master Ranking"].cell(r, 2).value for r in range(1, b["Master Ranking"].max_row + 1)}
    assert marked - {"Rank " + CALC_MARK} <= md


def funds_down_raw(ws):
    hdr = next(r for r in range(1, 5) if any(ws.cell(r, k).value == "Ticker" for k in range(1, ws.max_column + 1)))
    heads = [" ".join(str(ws.cell(hdr, k).value).split()) for k in range(1, ws.max_column + 1) if ws.cell(hdr, k).value]
    return None, None, heads
