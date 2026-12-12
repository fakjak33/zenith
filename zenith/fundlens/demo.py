"""Synthetic, Morningstar-shaped demo exports (seeded; no licensed data).

Real Advisor Workstation exports are licensed and never ship with Zenith: you
upload your own and they are parsed in a temp folder that is deleted at once.
These generators make a realistic stand-in — two stacked blocks (basics + risk),
funds in columns, a label column — so the page, the tests and new users can
exercise every feature without any real fund data.
"""

from __future__ import annotations

import io
import math
import random

import openpyxl

TICKERS = ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF", "GGG", "HHH", "III", "JJJ", "KKK", "LLL",
           "MMM", "NNN", "OOO", "PPP", "QQQ1", "RRR", "SSS", "TTT"]


def _fund_values(rng: random.Random, i: int, young_from: int) -> dict:
    young = i >= young_from
    def h(base, spread, horizons=("3 Yr", "5 Yr", "10 Yr", "15 Yr")):
        return {hz: (round(base + rng.uniform(-spread, spread), 2) if not (young and hz != "3 Yr") else "-")
                for hz in horizons}
    return {"young": young, "ret": h(10, 4), "sharpe": h(0.6, 0.3), "std": h(16, 3),
            "down": h(95, 15), "up": h(95, 15), "beta": h(1.0, 0.25), "r2": h(70, 20)}


def transposed_workbook(n: int = 12, seed: int = 7, dup: bool = True) -> openpyxl.Workbook:
    """Advisor-Workstation-style export: basics block then risk block, funds in columns."""
    rng = random.Random(seed)
    tick = TICKERS[:n]
    young_from = max(1, n - 2)
    funds = [_fund_values(rng, i, young_from) for i in range(n)]
    dup = dup and n > 3
    cols = list(range(n)) + ([3] if dup else [])     # duplicate of fund #3 (thin record) at the end
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "MSEXP.xls"
    r = 2

    def row(label, vals):
        nonlocal r
        ws.cell(r, 2, label)
        for k, v in enumerate(vals):
            ws.cell(r, 3 + k, v)
        r += 1

    row("Name ", [f"Fund {tick[i]}" + (" Dup Class" if dup and k == n else "") for k, i in enumerate(cols)])
    row("Ticker", [tick[i] for i in cols])
    row("Type", ["ETF"] * len(cols))
    row("Morningstar Category", ["US Fund Mid-Cap Value"] * len(cols))
    row("Fund Objective", ["Growth" if i % 3 else "Equity-Income" for i in cols])
    row("Strategic Beta Group", ["Dividend" if i % 2 else "12" for i in cols])
    row("Index Weighting", ["Equal,Value" if i % 4 == 0 else "-" for i in cols])
    row("Total Assets $MM", [round(100 + 900 * rng.random()) for _ in cols])
    row("Prospectus Net Expense Ratio", [round(0.05 + 0.05 * i, 2) for i in cols])
    row("Leveraged Fund", ["No"] * len(cols))
    r += 1
    row("Name ", [f"Fund {tick[i]}" for i in cols])
    row("Ticker", [tick[i] for i in cols])
    row("Ret Date (Qtr-end)", [46295] * len(cols))
    for hz in ("3 Yr", "5 Yr", "10 Yr", "15 Yr"):
        row(f"NAV Tot Return {hz} (Qtr-end) ", [funds[i]["ret"][hz] if not (dup and k == n) else "-"
                                                for k, i in enumerate(cols)])
        row(f"Sharpe Ratio {hz}", [funds[i]["sharpe"][hz] for i in cols])
        row(f"Standard Deviation {hz}", [funds[i]["std"][hz] for i in cols])
        row(f"Downside Capture Ratio {hz}", [funds[i]["down"][hz] for i in cols])
        row(f"Upside Capture Ratio {hz}", [funds[i]["up"][hz] for i in cols])
        row(f"Beta {hz}", [funds[i]["beta"][hz] for i in cols])
        row(f"R-Squared {hz}", [funds[i]["r2"][hz] for i in cols])
    for y in range(2025, 2015, -1):
        row(f"NAV Annl Return {y}", [round(rng.uniform(-15, 30), 2) if not (funds[i]["young"] and y < 2024) else "-"
                                     for i in cols])
    row("Some Unknown Field", ["x"] * len(cols))
    return wb


def approved_workbook(tickers: list[str]) -> openpyxl.Workbook:
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(["Name", "Ticker", "Morningstar Category", "Available for Solicitation"])
    for t in tickers:
        ws.append([f"Fund {t}", t, "Mid-Cap Value", "Yes"])
    ws.append([])
    ws.append(["INVESTORS SHOULD CONSIDER THE INVESTMENT OBJECTIVES... (disclaimer)"])
    ws.append(["Securities offered by Example LLC. Member FINRA and SIPC"])
    return wb


def _bytes(wb: openpyxl.Workbook) -> bytes:
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def demo_files(n: int = 16, seed: int = 7) -> tuple[tuple[str, bytes], tuple[str, bytes]]:
    """(export, approved list) as (filename, bytes) pairs — what the page's uploader would give."""
    data = ("synthetic demo - mid cap value - ETFs.xlsx", _bytes(transposed_workbook(n, seed)))
    appr = ("synthetic demo - approved funds.xlsx",
            _bytes(approved_workbook([t for i, t in enumerate(TICKERS[:n]) if i % 2 == 0] + ["ZZZ"])))
    return data, appr


def write_transposed(path, n: int = 12, seed: int = 7, dup: bool = True):
    transposed_workbook(n, seed, dup).save(path)
    return path


def write_approved(path, tickers: list[str]):
    approved_workbook(tickers).save(path)
    return path


# --------------------------------------------------------------------------- Hypothetical (monthly returns)
def hypo_funds(seed: int = 11) -> list[tuple[str, str, list[float]]]:
    """(fund name, first month 'YYYY-MM', monthly % returns) for three made-up funds of different ages."""
    rng = random.Random(seed)
    spec = [("Synthetic Core Bond I", "2019-01", 95, 0.35, 1.2), ("Synthetic Income Fund Y", "2021-06", 66, 0.45, 1.6),
            ("Synthetic Cat Bond I", "2023-02", 46, 0.95, 0.8)]
    return [(n, start, [round(rng.gauss(mu, sd), 5) for _ in range(k)]) for n, start, k, mu, sd in spec]


def _factor_funds(spec, seed: int, start: str = "2014-01", months: int = 155) -> list[tuple[str, str, list[float]]]:
    """Made-up funds driven by one shared market factor so correlations, betas and captures are realistic.
    ``spec``: (name, alpha % a month, beta, idiosyncratic sd %, months of history ending with the others)."""
    mrng = random.Random(4242)                         # one market for every synthetic set, so ETFs and funds co-move
    mkt = [mrng.gauss(0.75, 4.2) for _ in range(months)]
    rng = random.Random(seed)
    y0, m0 = map(int, start.split("-"))
    out = []
    for name, alpha, beta, sd, k in spec:
        rets = [round(alpha + beta * m + rng.gauss(0, sd), 5) for m in mkt[months - k:]]
        first = months - k
        y, m = y0 + (m0 - 1 + first) // 12, (m0 - 1 + first) % 12 + 1
        out.append((name, f"{y}-{m:02d}", rets))
    return out


def hypo_etf_funds(seed: int = 21) -> list[tuple[str, str, list[float]]]:
    """Synthetic ETFs as an All Securities Hypothetical labels them, with an index ETF to use as the benchmark."""
    return _factor_funds([("Synthetic Total Market Index ETF (Market Return)", 0.0, 1.0, 0.15, 155),
                          ("Synthetic Quality Factor ETF (Market Return)", 0.10, 0.88, 1.3, 155),
                          ("Synthetic Low Volatility ETF (Market Return)", 0.08, 0.62, 1.5, 120),
                          ("Synthetic Momentum ETF (Market Return)", 0.05, 1.12, 2.2, 98)], seed)


def hypo_mf_funds(seed: int = 31) -> list[tuple[str, str, list[float]]]:
    """Synthetic mutual funds (NAV returns), one with a short record."""
    return _factor_funds([("Synthetic Growth Fund Inst (NAV Return)", 0.06, 1.08, 1.9, 155),
                          ("Synthetic Value Fund I (NAV Return)", 0.02, 0.95, 1.6, 140),
                          ("Synthetic Dividend Income Fund Y (NAV Return)", 0.04, 0.78, 1.2, 70)], seed)


def _hypo_rows(name: str, start: str, rets: list[float]) -> list[list]:
    import datetime as _dt
    y0, m0 = map(int, start.split("-"))
    months = []
    for i, r in enumerate(rets):
        y, m = y0 + (m0 - 1 + i) // 12, (m0 - 1 + i) % 12 + 1
        nxt = _dt.date(y + (m == 12), m % 12 + 1, 1)
        months.append((nxt - _dt.timedelta(days=1), r))
    comp = lambda xs: (math.prod(1 + x / 100 for x in xs) - 1) * 100
    qs, ys = {}, {}
    for d, r in months:
        qs.setdefault(f"Q{(d.month - 1) // 3 + 1} {d.year}", []).append(r)
        ys.setdefault(d.year, []).append(r)
    q_items = [(k, comp(v)) for k, v in qs.items() if len(v) == 3 or k == list(qs)[0]]
    y_items = [(k, comp(v)) for k, v in ys.items() if len(v) == 12 or k == list(ys)[0]]
    rows = [["©2026 Morningstar. All Rights Reserved. "], [None] * 8, [name], [None] * 8,
            ["Month", "Mo Return %", None, "Quarter", "Qtr Return %", None, "Calendar Year", "Yr Return %"]]
    for i, (d, r) in enumerate(months):
        q = q_items[i] if i < len(q_items) else (None, None)
        y = y_items[i] if i < len(y_items) else (None, None)
        rows.append([d.strftime("%m-%d-%Y"), r, None, q[0], q[1], None, y[0], y[1]])
    return rows


def hypo_workbook(funds=None) -> openpyxl.Workbook:
    """Morningstar Hypothetical 'Returns' export layout: one sheet per fund."""
    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    for i, (name, start, rets) in enumerate(funds or hypo_funds(), start=1):
        ws = wb.create_sheet(f"Returns {i}")
        for row in _hypo_rows(name, start, rets):
            ws.append(row)
    return wb


def hypo_spreadsheetml(funds=None) -> bytes:
    """The same export as Morningstar ships it: Excel-2003 XML saved with a .xls name."""
    from xml.sax.saxutils import escape
    out = ['<?xml version="1.0"?>', '<?mso-application progid="Excel.Sheet"?>',
           '<Workbook xmlns="urn:schemas-microsoft-com:office:spreadsheet" '
           'xmlns:ss="urn:schemas-microsoft-com:office:spreadsheet">']
    for i, (name, start, rets) in enumerate(funds or hypo_funds(), start=1):
        out.append(f'<Worksheet ss:Name="Returns {i}"><Table>')
        for row in _hypo_rows(name, start, rets):
            out.append("<Row>" + "".join(
                "<Cell/>" if v is None else
                f'<Cell><Data ss:Type="{"Number" if isinstance(v, (int, float)) else "String"}">{escape(str(v))}</Data></Cell>'
                for v in row) + "</Row>")
        out.append("</Table></Worksheet>")
    out.append("</Workbook>")
    return "\n".join(out).encode("utf-8")
