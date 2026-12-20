"""FUNDLENS · Rolling returns report. The user picks sections (charts and colour-coded tables) and gets one PDF
or one self-contained HTML file (charts stay interactive and it prints cleanly to PDF); the same charts can be
embedded as images in the rolling workbook.

Everything is built in memory from the analysis on screen. Charts are rendered locally by ``vl-convert`` and the
PDF is laid out by ``fpdf2`` (both free, open source); nothing is stored or sent anywhere.
"""
from __future__ import annotations

import datetime as dt
import functools
import logging
import html
import io
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import altair as alt
import pandas as pd

from ..config import LIGHT_CHROME
from ..config import THEME as T
from . import rolling_rank as rr
from . import view_rolling_charts as ch
from .rolling import Rolling
from .rolling_stats import METHOD

SECTIONS = {
    "summary": "Summary and settings",
    "distribution": "Distribution of rolling returns",
    "range": "Range of returns",
    "h2h": "Head-to-head",
    "rankings": "Rankings through time (quilt)",
    "scoreboard": "Rank scoreboard",
    "periods": "Period returns table (colour-coded)",
    "path": "Rolling return through time",
    "drawdown": "Drawdown from peak",
    "correlation": "Correlation of monthly returns",
    "stats": "Statistics table (colour-coded)",
    "method": "Methodology",
}
DEFAULT_SECTIONS = ["summary", "range", "h2h", "rankings", "scoreboard", "periods", "stats"]
CHART_SECTIONS = ["distribution", "range", "h2h", "rankings", "scoreboard", "path", "drawdown", "correlation"]
THEMES = {"dark": "Dark (as on screen)", "light": "Light (for printing)"}
WIDTH = 1000                     # px: exported chart width
EXPORT_FONT = "JetBrains Mono, Consolas, Menlo, DejaVu Sans Mono, Liberation Mono, KaTeX_Typewriter, monospace"
SOURCE_NOTE = ("Source: monthly total returns from Morningstar exports supplied by the user; every statistic, rank "
               "and chart is calculated by FundLens. For the user's own records - not for redistribution.")
_HEX = re.compile(r"#[0-9a-fA-F]{6}")
logging.getLogger("fontTools").setLevel(logging.ERROR)     # font subsetting chatter in the PDF writer


# --------------------------------------------------------------------------- model
@dataclass
class Table:
    header: list[str]
    rows: list[list[str]]
    fills: list[list[str | None]] = field(default_factory=list)      # background hex per cell (None = page)
    inks: list[list[str | None]] = field(default_factory=list)       # text hex per cell (None = default)
    label_cols: int = 1                                              # leading text columns (left-aligned)
    widths: list[float] | None = None                                # relative column widths
    wrap: bool = False                                               # long text cells


@dataclass
class Item:
    key: str
    title: str
    caption: str = ""
    chart: object | None = None          # Altair chart
    table: Table | None = None


def palette(theme: str) -> dict[str, str]:
    base = {"bg": T.bg, "panel": T.panel, "raised": T.raised, "line": T.line, "text": T.text, "muted": T.muted,
            "faint": T.faint, "accent": T.teal, "calc": T.violet}
    return base if theme == "dark" else {k: LIGHT_CHROME.get(v, v) for k, v in base.items()}


def relight(s: str, theme: str) -> str:
    """Swap the dark chrome colours in any text (spec JSON, CSS) for their light equivalents."""
    if theme == "dark":
        return s
    return _HEX.sub(lambda m: LIGHT_CHROME.get(m.group(0).lower(), m.group(0)), s)


# --------------------------------------------------------------------------- charts -> specs / images
@functools.lru_cache(maxsize=1)
def _fonts() -> bool:
    """Make sure a monospace font is available to the renderer (Streamlit ships one with every install)."""
    try:
        import streamlit
        import vl_convert as vlc
        media = Path(streamlit.__file__).parent / "static" / "static" / "media"
        if media.is_dir():
            vlc.register_font_directory(str(media))
        return True
    except Exception:                                   # noqa: BLE001  (fonts are cosmetic)
        return False


def _sized(chart, width: int = WIDTH):
    """Give single and layered charts a fixed width (on screen they fill the container)."""
    if isinstance(chart, (alt.Chart, alt.LayerChart)) and chart.width is alt.Undefined:
        return chart.properties(width=width)
    return chart


def export_spec(chart, theme: str = "dark") -> dict:
    """Vega-Lite spec ready to render outside the app: fixed width, opaque background, a font fallback list that
    exists on any machine, and the chosen theme's chrome colours."""
    from ..ui_altair import _config                      # the app's theme, even if it is not the active one
    spec = _sized(chart).to_dict()
    spec["config"] = {**_config()["config"], **spec.get("config", {}), "background": T.bg}
    txt = json.dumps(spec).replace('"JetBrains Mono"', json.dumps(EXPORT_FONT))
    return json.loads(relight(txt, theme))


def png(chart, theme: str = "dark", scale: float = 2.0) -> bytes:
    import vl_convert as vlc
    _fonts()
    return vlc.vegalite_to_png(export_spec(chart, theme), scale=scale)


@functools.lru_cache(maxsize=1)
def _js_bundle() -> str:
    import vl_convert as vlc
    return vlc.javascript_bundle()


# --------------------------------------------------------------------------- sections
def _pct(v, d: int = 1) -> str:
    return "—" if v is None or pd.isna(v) else f"{v:.{d}f}"


def _css_colors(css: str) -> tuple[str | None, str | None]:
    bg = re.search(r"background-color:\s*(#[0-9a-fA-F]{3,6})", css or "")
    fg = re.search(r"(?<!-)color:\s*(#[0-9a-fA-F]{3,6})", css or "")
    return (bg.group(1) if bg else None), (fg.group(1) if fg else None)


def summary_table(r: Rolling, cfg: dict) -> Table:
    rows = [["Funds", f"{len(r.peers)}" + (f" + benchmark ({r.bench})" if r.bench else "")],
            ["Period", (f"{r.start.strftime('%b %Y')} - {r.end.strftime('%b %Y')}" if r.start is not None else "n/a")
             + (" · common period (all funds, same months)" if r.period == "common" else " · each fund's own history")],
            ["Windows", ", ".join(f"{w}M" for w in r.windows) + " · windows over 12 months are annualised"],
            ["Risk-free", r.rf_source or "—"]]
    if r.focus:
        rows.append(["Focus", "Recomputed for a subset of the upload: " + ", ".join(r.focus)])
    for n in r.notes:
        rows.append(["Note", n])
    if r.checks is not None and not r.checks.empty:
        ok = r.checks.dropna(subset=["ok"])
        if len(ok):
            rows.append(["Accuracy check", ("passed: " if ok["ok"].all() else "MISMATCH: ") +
                         f"{int(ok['periods_checked'].sum())} calendar-year and quarterly returns printed in the "
                         f"export were re-compounded from the monthly returns for {len(ok)} fund(s)"])
    for k in r.labels:
        s = r.monthly[k].dropna() if k in r.monthly else pd.Series(dtype=float)
        span = f"{s.index.min().strftime('%b %Y')} - {s.index.max().strftime('%b %Y')} ({len(s)} months)" \
            if len(s) else "no months"
        rows.append([k + (" (benchmark)" if k == r.bench else ""), f"{r.names.get(k, k)} · {span}"])
    rows.append(["Source", SOURCE_NOTE])
    return Table(["", ""], rows, label_cols=2, widths=[1, 4], wrap=True)


def periods_table(r: Rolling, w: int, mode: str, anchor: str, heat_css, pal_name: str) -> Table | None:
    df = rr.rank_frame(r, w, mode, anchor)
    ret, sc = rr.period_table(df, r.labels)
    if ret.empty:
        return None
    transpose = ret.shape[1] > 14
    if transpose:
        ret, sc = ret.T, sc.T
    header = ["Period" if transpose else "Fund"] + [str(c) for c in ret.columns]
    rows, fills, inks = [], [], []
    for i in ret.index:
        row, fl, ik = [str(i)], [None], [None]
        for j in ret.columns:
            v, s = ret.at[i, j], sc.at[i, j]
            bench = (j if transpose else i) == r.bench
            row.append(_pct(v))
            if pd.isna(v):
                fl.append(T.raised)
                ik.append(T.faint)
            elif bench or pd.isna(s):
                fl.append(T.raised)
                ik.append(T.muted)
            else:
                b, f = _css_colors(heat_css(float(s), pal_name, False))
                fl.append(b)
                ik.append(f)
        rows.append(row)
        fills.append(fl)
        inks.append(ik)
    return Table(header, rows, fills, inks, label_cols=1, widths=[2.6 if not transpose else 1.6] +
                 [1] * (len(header) - 1))


def scoreboard_table(r: Rolling, w: int, mode: str, anchor: str, top: int, heat_css, pal_name: str) -> Table | None:
    sb = rr.scoreboard(rr.rank_frame(r, w, mode, anchor), top, r.labels)
    if sb.empty:
        return None
    header = ["Fund", "Periods", "Avg rank", "Median rank", "1st %", f"Top-{top} %", "Last %", "Best", "Worst"]
    rows, fills, inks = [], [], []
    for _, x in sb.iterrows():
        rows.append([x["Fund"], str(int(x["periods"])), f"{x['avg_rank']:.2f}", f"{x['median_rank']:.1f}",
                     f"{x['first']:.0f}", f"{x['top']:.0f}", f"{x['last']:.0f}", str(x["best"]), str(x["worst"])])
        b, f = _css_colors(heat_css(float(x["avg_score"]), pal_name, False))
        fills.append([None, None, b] + [None] * 6)
        inks.append([None, None, f] + [None] * 6)
    return Table(header, rows, fills, inks, label_cols=1, widths=[3] + [1] * 8)


def stats_table(r: Rolling, palette_name: str, heat_css) -> Table:
    from .render_xlsx import rolling_cols
    from .view_shortlists import metrics_down_frame
    disp, css = metrics_down_frame(rolling_cols(r), r.labels, palette_name, heat_css)
    rows = disp.astype(str).values.tolist()
    fills, inks = [], []
    for i in range(len(disp)):
        fl, ik = [], []
        for j, col in enumerate(disp.columns):
            b, f = _css_colors(css.iat[i, j]) if j >= 2 else (None, None)
            if j == 1:
                f = T.violet if T.violet in css.iat[i, j] else None      # calculated by FundLens
            elif j == 0:
                f = T.muted
            fl.append(b)
            ik.append(f)
        fills.append(fl)
        inks.append(ik)
    return Table(list(disp.columns), rows, fills, inks, label_cols=2,
                 widths=[1.6, 3.2] + [1] * (len(disp.columns) - 2))


def method_table() -> Table:
    return Table(["Statistic", "How FundLens calculates it", "Source"], [[a, b, c or ""] for a, b, c in METHOD],
                 label_cols=3, widths=[1.3, 4.5, 1.6], wrap=True)


def build_items(r: Rolling, cfg: dict, sections: list[str], heat_css, pal_name: str = "standard") -> list[Item]:
    """The chosen sections, in display order, built with the settings on screen (``cfg``: the window, order,
    highlight ... picked in each section; missing keys fall back to sensible defaults)."""
    w0 = r.windows[0] if r.windows else 12
    avail = [w for w in r.windows if not r.series.get(w, pd.DataFrame()).empty] or [w0]
    g = lambda k, d: cfg.get(k, d) if cfg.get(k, d) is not None else d       # noqa: E731
    out: list[Item] = []
    unit = lambda w: " (annualised)" if w > 12 else ""                         # noqa: E731
    for key in [k for k in SECTIONS if k in sections]:
        if key == "summary":
            out.append(Item(key, "Summary and settings", table=summary_table(r, cfg)))
        elif key == "distribution":
            w, how = g("dist_w", avail[0]), g("dist_order", "input")
            out.append(Item(key, f"Distribution of {w}-month returns{unit(w)}",
                            "Histogram and density of every window; solid tick = mean, dashed = median; bars under "
                            "each row span the 5th-95th (thin) and 25th-75th (thick) percentiles.",
                            chart=ch.ridgeline(r, w, how)))
        elif key == "range":
            w, how = g("cmp_w", avail[0]), g("range_order", "median")
            out.append(Item(key, f"Range of {w}-month returns{unit(w)}",
                            "Line = 5th-95th percentile, bar = 25th-75th, dot = median, tick = mean; σ = standard "
                            "deviation of the windows. " + ch.ORDER_NOTE.get(how, ""), chart=ch.ladder(r, w, how)))
        elif key == "h2h":
            w = g("cmp_w", avail[0])
            out.append(Item(key, f"Head-to-head · {w}M",
                            "% of the window ends two funds share at which the row fund was ahead of the column fund; "
                            "Avg = average against the peers (benchmark column left out), with the rank.",
                            chart=ch.h2h_chart(r, w, g("h2h_order", "score"), g("h2h_top", 3))))
        elif key in ("rankings", "scoreboard", "periods"):
            w, mode, anchor = g("rank_w", avail[0]), g("rank_mode", "blocks"), g("rank_anchor", "latest")
            span = rr.MODES.get(mode, "").lower()
            if key == "rankings":
                out.append(Item(key, f"Rankings through time · {w}M windows, {span}",
                                "Each column is one window; funds stack from best (top) to worst. The strip above "
                                "shows how far apart the peers were (box = 25th-75th percentile, whiskers = best and "
                                "worst, tick = median, Δ = best minus worst in points; grey diamond = benchmark).",
                                chart=ch.quilt_figure(r, w, mode, anchor, g("rank_color", "fund"),
                                                      g("rank_focus", None), WIDTH)))
            elif key == "scoreboard":
                top = g("rank_top", 3)
                out.append(Item(key + "_chart", f"Rank scoreboard · {w}M windows, {span}",
                                "How often each fund finished at each rank (teal = 1st ... coral = last); best average "
                                "rank at the top.", chart=ch.scoreboard_chart(r, w, mode, anchor, top)))
                t = scoreboard_table(r, w, mode, anchor, top, heat_css, pal_name)
                if t is not None:
                    out.append(Item(key, "Rank scoreboard (table)", "Avg rank is shaded by the average within-period "
                                    "score (best = 100).", table=t))
            else:
                t = periods_table(r, w, mode, anchor, heat_css, pal_name)
                if t is not None:
                    out.append(Item(key, f"Period returns · {w}M windows{unit(w)}, {span}",
                                    "Return of each fund in each window (%), shaded by its rank within that window "
                                    "(best = darkest green); the benchmark is grey and not ranked.", table=t))
        elif key in ("path", "drawdown"):
            w = g("cmp_w", avail[0])
            out.append(Item(key, f"Rolling {w}-month return through time{unit(w)}" if key == "path"
                            else "Drawdown from peak", chart=ch.path_chart(r, w, key)))
        elif key == "correlation":
            out.append(Item(key, "Correlation of monthly returns",
                            "Over the months each pair shares (12+). Lower = more diversification between the two.",
                            chart=ch.correlation_chart(r)))
        elif key == "stats":
            out.append(Item(key, "Statistics", "Same values and colours as the workbook's Rolling Returns tab; "
                            "violet metrics are calculated by FundLens.", table=stats_table(r, pal_name, heat_css)))
        elif key == "method":
            out.append(Item(key, "Methodology", table=method_table()))
    return [i for i in out if i.chart is not None or i.table is not None]


def title_of(r: Rolling) -> str:
    end = r.end.strftime("%b %Y") if r.end is not None else "undated"
    return f"Rolling returns comparison · {len(r.peers)} funds · to {end}"


def file_stem(r: Rolling) -> str:
    end = r.end.strftime("%Y-%m") if r.end is not None else "undated"
    return f"FundLens - Rolling Report - {len(r.labels)} funds - {end}"


# --------------------------------------------------------------------------- HTML
def _table_html(t: Table, pal: dict, theme: str) -> str:
    out = ['<table class="t"><thead><tr>']
    out += [f"<th>{html.escape(h)}</th>" for h in t.header]
    out.append("</tr></thead><tbody>")
    for i, row in enumerate(t.rows):
        out.append("<tr>")
        for j, v in enumerate(row):
            st = []
            fl = t.fills[i][j] if t.fills else None
            ik = t.inks[i][j] if t.inks else None
            if fl:
                st.append(f"background:{relight(fl, theme)}")
            if ik:
                st.append(f"color:{relight(ik, theme)}")
            cls = "l" if j < t.label_cols else "n"
            out.append(f'<td class="{cls}" style="{";".join(st)}">{html.escape(str(v))}</td>')
        out.append("</tr>")
    out.append("</tbody></table>")
    return "".join(out)


def html_report(r: Rolling, items: list[Item], theme: str = "dark", generated: dt.datetime | None = None) -> str:
    pal = palette(theme)
    when = (generated or dt.datetime.now()).strftime("%d %b %Y %H:%M")
    css = f"""
    @page {{ size: letter landscape; margin: 10mm; }}
    * {{ box-sizing: border-box; }}
    body {{ background:{pal['bg']}; color:{pal['text']}; margin:0; padding:28px 34px;
           font-family:'JetBrains Mono','IBM Plex Mono',Consolas,Menlo,monospace; font-size:12px;
           -webkit-print-color-adjust:exact; print-color-adjust:exact; }}
    header {{ border-bottom:1px solid {pal['line']}; padding-bottom:12px; margin-bottom:18px; }}
    .brand {{ color:{pal['accent']}; letter-spacing:.18em; font-size:11px; }}
    h1 {{ font-weight:500; font-size:19px; margin:6px 0 4px; }}
    .meta {{ color:{pal['muted']}; font-size:11px; }}
    section {{ border:1px solid {pal['line']}; background:{pal['panel']}; padding:14px 16px 16px; margin:0 0 16px;
              break-inside:avoid; page-break-inside:avoid; }}
    section.long {{ break-inside:auto; page-break-inside:auto; }}
    h2 {{ font-size:13px; font-weight:600; margin:0 0 4px; letter-spacing:.02em; }}
    .cap {{ color:{pal['muted']}; margin:0 0 10px; font-size:11px; line-height:1.45; }}
    .chart {{ overflow-x:auto; }}
    table.t {{ border-collapse:collapse; width:100%; font-size:10.5px; }}
    table.t th {{ background:{pal['raised']}; color:{pal['muted']}; font-weight:600; padding:5px 6px; text-align:center;
                 border:1px solid {pal['line']}; position:sticky; top:0; }}
    table.t td {{ padding:4px 6px; border:1px solid {pal['line']}; }}
    table.t td.n {{ text-align:center; font-variant-numeric:tabular-nums; }}
    table.t td.l {{ text-align:left; }}
    footer {{ color:{pal['faint']}; font-size:10px; margin-top:18px; border-top:1px solid {pal['line']};
              padding-top:10px; }}
    @media print {{ body {{ padding:0; }} table.t th {{ position:static; }} }}
    """
    specs, body = {}, []
    for n, it in enumerate(items):
        long = it.table is not None and len(it.table.rows) > 30
        body.append(f'<section class="{"long" if long else ""}"><h2>{html.escape(it.title)}</h2>')
        if it.caption:
            body.append(f'<p class="cap">{html.escape(it.caption)}</p>')
        if it.chart is not None:
            cid = f"c{n}"
            specs[cid] = export_spec(it.chart, theme)
            body.append(f'<div class="chart" id="{cid}"></div>')
        if it.table is not None:
            body.append(_table_html(it.table, pal, theme))
        body.append("</section>")
    try:
        bundle = _js_bundle() if specs else ""
    except Exception:                                   # noqa: BLE001  (fall back to static pictures)
        bundle = ""
    if specs and not bundle:                            # no renderer: embed static SVGs instead
        import vl_convert as vlc
        _fonts()
        for cid, sp in specs.items():
            svg = vlc.vegalite_to_svg(sp)
            body = [b.replace(f'<div class="chart" id="{cid}"></div>', f'<div class="chart">{svg}</div>') for b in body]
        specs = {}
    script = ""
    if specs:
        js = json.dumps(specs).replace("</", "<\\/")
        safe = bundle.replace("</script", "<\\/script")
        script = (f"<script>{safe}</script>"
                  f"<script>const SPECS={js};for(const [id,s] of Object.entries(SPECS)){{"
                  "vegaEmbed('#'+id,s,{actions:false,renderer:'svg'});}</script>")
    return (f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>{html.escape(title_of(r))}</title>'
            f"<style>{css}</style></head><body><header><div class=\"brand\">FUNDLENS · ROLLING RETURNS</div>"
            f"<h1>{html.escape(title_of(r))}</h1><div class=\"meta\">Generated {when} · "
            f"{html.escape(SOURCE_NOTE)}</div></header>{''.join(body)}"
            f"<footer>{html.escape(SOURCE_NOTE)}</footer>{script}</body></html>")


# --------------------------------------------------------------------------- PDF
_FONT_CANDIDATES = [
    ("C:/Windows/Fonts/consola.ttf", "C:/Windows/Fonts/consolab.ttf"),
    ("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"),
    ("/usr/share/fonts/dejavu/DejaVuSansMono.ttf", "/usr/share/fonts/dejavu/DejaVuSansMono-Bold.ttf"),
    ("/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
     "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf"),
    ("/Library/Fonts/Menlo.ttc", None),
]
_LATIN = {"σ": "sd", "ƒ": "f", "–": "-", "—": "-", "Δ": "d", "…": "...", "≥": ">=", "≤": "<=", "’": "'",
          "“": '"', "”": '"', "↑": "^", "·": "·"}


def _rgb(h: str | None) -> tuple[int, int, int] | None:
    if not h:
        return None
    h = h.lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def pdf_report(r: Rolling, items: list[Item], theme: str = "dark", generated: dt.datetime | None = None) -> bytes:
    from fpdf import FPDF
    from fpdf.fonts import FontFace
    from PIL import Image

    pal = {k: _rgb(v) for k, v in palette(theme).items()}
    when = (generated or dt.datetime.now()).strftime("%d %b %Y %H:%M")
    title = title_of(r)

    class _PDF(FPDF):
        unicode = False

        def header(self):
            self.set_fill_color(*pal["bg"])
            self.rect(0, 0, self.w, self.h, "F")
            self.set_y(6)
            self.set_font(FAM, "", 7)
            self.set_text_color(*pal["accent"])
            self.cell(0, 4, txt("FUNDLENS · ROLLING RETURNS"), align="L")
            self.set_text_color(*pal["muted"])
            self.set_x(self.l_margin)
            self.cell(0, 4, txt(f"{title} · generated {when}"), align="R")
            self.set_draw_color(*pal["line"])
            self.line(self.l_margin, 11.5, self.w - self.r_margin, 11.5)
            self.set_y(15)

        def footer(self):
            self.set_y(-9)
            self.set_font(FAM, "", 6.5)
            self.set_text_color(*pal["faint"])
            self.cell(0, 4, txt(SOURCE_NOTE), align="L")
            self.set_x(self.l_margin)
            self.cell(0, 4, f"{self.page_no()}", align="R")

    pdf = _PDF(orientation="L", unit="mm", format="Letter")
    FAM = "Courier"
    for reg, bold in _FONT_CANDIDATES:
        if Path(reg).is_file() and not reg.endswith(".ttc"):
            try:
                pdf.add_font("mono", "", reg)
                pdf.add_font("mono", "B", bold if bold and Path(bold).is_file() else reg)
                FAM, pdf.unicode = "mono", True
                break
            except Exception:                           # noqa: BLE001  (try the next font)
                continue

    def txt(s) -> str:
        s = str(s)
        if pdf.unicode:
            return s
        for a, b in _LATIN.items():
            s = s.replace(a, b)
        return s.encode("latin-1", "replace").decode("latin-1")

    pdf.set_auto_page_break(True, margin=12)
    pdf.set_margins(10, 15, 10)
    pdf.set_title(title)
    pdf.set_creator("FundLens")
    pdf.add_page()
    usable_w = pdf.w - pdf.l_margin - pdf.r_margin
    bottom = pdf.h - 12

    pdf.set_font(FAM, "B", 15)
    pdf.set_text_color(*pal["text"])
    pdf.cell(0, 8, txt(title), new_x="LMARGIN", new_y="NEXT")
    pdf.set_font(FAM, "", 8)
    pdf.set_text_color(*pal["muted"])
    pdf.multi_cell(0, 4, txt(f"Generated {when}. {SOURCE_NOTE}"), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)

    def heading(it: Item, need: float):
        if pdf.get_y() + need > bottom:
            pdf.add_page()
        pdf.set_font(FAM, "B", 10.5)
        pdf.set_text_color(*pal["text"])
        pdf.cell(0, 6, txt(it.title), new_x="LMARGIN", new_y="NEXT")
        if it.caption:
            pdf.set_font(FAM, "", 7.5)
            pdf.set_text_color(*pal["muted"])
            pdf.multi_cell(0, 3.6, txt(it.caption), new_x="LMARGIN", new_y="NEXT")
        pdf.ln(1.5)

    for it in items:
        if it.chart is not None:
            img = png(it.chart, theme, 2.0)
            wpx, hpx = Image.open(io.BytesIO(img)).size
            wmm = min(usable_w, wpx / 2 * 0.2646)
            hmm = hpx / wpx * wmm
            max_h = bottom - 15 - 14
            if hmm > max_h:
                wmm, hmm = wmm * max_h / hmm, max_h
            heading(it, hmm + 12)
            pdf.image(io.BytesIO(img), x=pdf.l_margin, y=pdf.get_y(), w=wmm, h=hmm)
            pdf.set_y(pdf.get_y() + hmm + 6)
        elif it.table is not None:
            t = it.table
            heading(it, 30)
            ncol = len(t.header)
            size = 7 if ncol <= 12 else (6 if ncol <= 18 else 5)
            pdf.set_font(FAM, "", size)
            widths = t.widths or [1] * ncol
            head = FontFace(family=FAM, emphasis="B", size_pt=size, color=pal["muted"], fill_color=pal["raised"])
            pdf.set_draw_color(*pal["line"])
            pdf.set_text_color(*pal["text"])
            show_head = any(h for h in t.header)
            with pdf.table(col_widths=widths, width=usable_w, text_align="LEFT" if t.wrap else "CENTER",
                           headings_style=head, first_row_as_headings=show_head, line_height=size * 0.48,
                           padding=0.9, repeat_headings=1) as tab:
                if show_head:
                    hr = tab.row()
                    for h in t.header:
                        hr.cell(txt(h))
                for i, row in enumerate(t.rows):
                    tr = tab.row()
                    for j, v in enumerate(row):
                        fl = _rgb(relight(t.fills[i][j], theme)) if t.fills and t.fills[i][j] else None
                        ik = _rgb(relight(t.inks[i][j], theme)) if t.inks and t.inks[i][j] else pal["text"]
                        tr.cell(txt(v), align="LEFT" if j < t.label_cols else "CENTER",
                                style=FontFace(family=FAM, size_pt=size, color=ik, fill_color=fl,
                                               emphasis="B" if j == 0 and t.label_cols < 3 else None))
            pdf.ln(5)
    return bytes(pdf.output())
