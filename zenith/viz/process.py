"""Process signatures for PROCESS ARCHITECT, as pure SVG builders.

orbit         -- radial partition of a decision tree (stage ring -> questions -> options ...)
cycle_clock   -- the quarterly review cycle as a dial from the first proposal week to week +N
funnel        -- universe -> screens -> composite -> 10-slot shortlist, slot plan and batches
paired_bars   -- two tests side by side across categories (e.g. firing rates by manager skill)

Colours arrive on the data (THEME tokens chosen by the caller); chrome uses hairline tokens.
Deterministic, no Streamlit imports, every coordinate finite.
"""

from __future__ import annotations

import html
import math

from ..config import THEME as T

_MONO = '"JetBrains Mono",monospace'


def _e(x) -> str:
    return html.escape(str(x))


def _f(x: float) -> str:
    return f"{x:.2f}" if math.isfinite(x) else "0"


def _style() -> str:
    return (f"<style>.zp-t{{font:9px {_MONO};fill:{T.muted};letter-spacing:.08em}}"
            f".zp-s{{font:600 9.5px {_MONO};fill:{T.text};letter-spacing:.06em}}"
            f".zp-f{{font:8px {_MONO};fill:{T.faint};letter-spacing:.1em}}"
            f".zp-big{{font:300 26px {_MONO};fill:{T.text}}}"
            f".zp-mid{{font:300 15px {_MONO};fill:{T.text}}}"
            f".zp-seg{{transition:opacity .2s}}</style>")


def _sector(cx: float, cy: float, r0: float, r1: float, a0: float, a1: float) -> str:
    """Annular sector path from angle a0 to a1 (radians, clockwise from +x)."""
    if a1 - a0 >= 2 * math.pi - 1e-6:
        a1 = a0 + 2 * math.pi - 1e-4
    big = 1 if a1 - a0 > math.pi else 0
    p = lambda r, a: f"{_f(cx + r * math.cos(a))} {_f(cy + r * math.sin(a))}"   # noqa: E731
    return (f"M {p(r0, a0)} L {p(r1, a0)} A {r1:.2f} {r1:.2f} 0 {big} 1 {p(r1, a1)} "
            f"L {p(r0, a1)} A {r0:.2f} {r0:.2f} 0 {big} 0 {p(r0, a0)} Z")


def _arc(cx: float, cy: float, r: float, a0: float, a1: float) -> str:
    big = 1 if a1 - a0 > math.pi else 0
    return (f"M {_f(cx + r * math.cos(a0))} {_f(cy + r * math.sin(a0))} "
            f"A {r:.2f} {r:.2f} 0 {big} 1 {_f(cx + r * math.cos(a1))} {_f(cy + r * math.sin(a1))}")


# --------------------------------------------------------------------- orbit --

def _leaves(nd: dict) -> float:
    kids = nd.get("children") or []
    return max(float(nd.get("weight", 0) or 0), sum(_leaves(k) for k in kids) if kids else 1.0)


def _depth(nodes: list[dict]) -> int:
    return 0 if not nodes else 1 + max(_depth(n.get("children") or []) for n in nodes)


def orbit(tree: list[dict], size: int = 420, hole: float = 0.27, big: str = "", sub: str = "",
          ring_labels: bool = True, ring_weights: tuple[float, ...] = (0.85, 0.32, 1.0, 0.32, 1.0)) -> str:
    """Radial partition. tree: [{"label", "color", "alpha"? (fill opacity, default 0.85),
    "stroke"? (outline colour), "text"? (short label drawn on ring 0), "tip"?, "children"?}].

    Angle share = leaves below a node (or its "weight", if larger). Ring d is ring_weights[d] thick
    relative to the others (thin rings for questions, thick for choices); leaf segments get a hairline
    angular gap so each choice reads as its own tick."""
    c = size / 2
    outer = c - 8
    r_hole = c * hole
    depth = max(1, _depth(tree))
    wts = [ring_weights[min(d, len(ring_weights) - 1)] for d in range(depth)]
    unit = (outer - r_hole) / sum(wts)
    bounds = [r_hole]
    for w_ in wts:
        bounds.append(bounds[-1] + w_ * unit)
    segs, labels, spokes = [], [], []
    gap0 = 0.010                                      # breathing room between top-level segments

    def walk(nodes, d, a0, a1):
        tot = sum(_leaves(n) for n in nodes) or 1.0
        a = a0
        for nd in nodes:
            span = (a1 - a0) * _leaves(nd) / tot
            s0, s1 = a, a + span
            if d == 0:
                s0, s1 = s0 + gap0, s1 - gap0
                spokes.append(a)
            elif span > 0.012:
                s0, s1 = s0 + 0.0022, s1 - 0.0022
            if s1 - s0 > 1e-4:
                r0, r1 = bounds[d] + (0 if d == 0 else 0.8), bounds[d + 1] - 0.8
                col = nd.get("color") or T.faint
                alpha = nd.get("alpha", 0.85)
                stroke = nd.get("stroke")
                sw = nd.get("stroke_width", 1.2)
                st = (f' stroke="{stroke}" stroke-width="{sw}"' if stroke else ' stroke="none"')
                segs.append(f'<path class="zp-seg" d="{_sector(c, c, r0, r1, s0, s1)}" fill="{col}" '
                            f'fill-opacity="{alpha:.3f}"{st}><title>{_e(nd.get("tip") or nd.get("label", ""))}'
                            f'</title></path>')
                if d == 0 and ring_labels and nd.get("text") and s1 - s0 > 0.12:
                    m = (s0 + s1) / 2
                    rr = (r0 + r1) / 2
                    labels.append(f'<text x="{_f(c + rr * math.cos(m))}" y="{_f(c + rr * math.sin(m))}" '
                                  f'text-anchor="middle" dominant-baseline="central" class="zp-s" '
                                  f'style="fill:{nd.get("text_color") or T.text}">{_e(nd["text"])}</text>')
            if nd.get("children"):
                walk(nd["children"], d + 1, a, a + span)
            a += span

    walk(tree, 0, -math.pi / 2, 3 * math.pi / 2)
    guides = "".join(f'<circle cx="{c}" cy="{c}" r="{r:.2f}" fill="none" stroke="{T.grid}" stroke-width="1"/>'
                     for r in bounds[1:])
    rays = "".join(f'<line x1="{_f(c + r_hole * math.cos(a))}" y1="{_f(c + r_hole * math.sin(a))}" '
                   f'x2="{_f(c + (outer + 5) * math.cos(a))}" y2="{_f(c + (outer + 5) * math.sin(a))}" '
                   f'stroke="{T.line}" stroke-width="1"/>' for a in spokes)
    centre = (f'<circle cx="{c}" cy="{c}" r="{r_hole - 4:.2f}" fill="{T.bg}" stroke="{T.line}"/>'
              f'<text x="{c}" y="{c + 3}" text-anchor="middle" class="zp-big">{_e(big)}</text>'
              f'<text x="{c}" y="{c + 19}" text-anchor="middle" class="zp-f">{_e(sub)}</text>')
    return (f'<svg class="zv" width="100%" viewBox="0 0 {size} {size}" xmlns="http://www.w3.org/2000/svg">'
            f'{_style()}{guides}{rays}{"".join(segs)}{"".join(labels)}{centre}</svg>')


# --------------------------------------------------------------- cycle clock --

def cycle_clock(lo: int, hi: int, spans: list[dict], points: list[dict], size: int = 360,
                period: int = 13, centre: tuple[str, str] = ("WK 0", "DECISION")) -> str:
    """The review cycle as a quarterly dial: `period` weeks to a full turn (13 = one quarter), week 0
    (the decision) at twelve o'clock, earlier weeks running anticlockwise. Where the cycle wraps
    (week +4 of this quarter is week -9 of the next) the two labels share a tick.
    spans: [{"start", "end", "color", "label"}] as arcs on inner lanes;
    points: [{"week", "color", "label", "strong"?}] as rings on the week circle."""
    c = size / 2
    R = c - 36
    lo, hi = int(lo), int(hi)
    n = max(int(period), hi - lo)
    a_of = lambda w: math.radians(-90 + w * 360.0 / n)   # noqa: E731
    out = [f'<circle cx="{c}" cy="{c}" r="{R}" fill="none" stroke="{T.line}" stroke-width="1"/>',
           f'<circle cx="{c}" cy="{c}" r="{R - 70:.1f}" fill="none" stroke="{T.grid}" stroke-width="1"/>']
    labels: dict[int, list[int]] = {}
    for w in range(lo, hi + 1):
        labels.setdefault(w % n, []).append(w)
    for _, ws in sorted(labels.items()):
        w = ws[0]
        a = a_of(w)
        zero = 0 in ws
        r_in = R - (9 if zero else 4)
        out.append(f'<line x1="{_f(c + r_in * math.cos(a))}" y1="{_f(c + r_in * math.sin(a))}" '
                   f'x2="{_f(c + (R + 3) * math.cos(a))}" y2="{_f(c + (R + 3) * math.sin(a))}" '
                   f'stroke="{T.text if zero else T.faint}" stroke-width="{1.4 if zero else 1}"/>')
        lab = " / ".join("0" if x == 0 else (f"+{x}" if x > 0 else f"−{-x}") for x in sorted(ws, reverse=True))
        out.append(f'<text x="{_f(c + (R + 16) * math.cos(a))}" y="{_f(c + (R + 16) * math.sin(a))}" '
                   f'text-anchor="middle" dominant-baseline="central" class="{"zp-s" if zero else "zp-t"}">'
                   f'{lab}</text>')
    lanes: list[list[tuple[float, float]]] = []
    for sp in sorted(spans, key=lambda s_: (s_["start"], s_["end"])):
        s0, s1 = float(sp["start"]), float(sp["end"])
        k = next((i for i, ln in enumerate(lanes) if all(s0 >= e or s1 <= b_ for b_, e in ln)), len(lanes))
        if k == len(lanes):
            lanes.append([])
        lanes[k].append((s0, s1))
        r = R - 15 - k * 11
        a0, a1 = a_of(s0), a_of(s1)
        if a1 - a0 < 0.03:
            a1 = a0 + 0.03
        out.append(f'<path d="{_arc(c, c, r, a0, a1)}" fill="none" stroke="{sp["color"]}" stroke-width="6" '
                   f'stroke-opacity="0.9"><title>{_e(sp.get("label", ""))}</title></path>')
    for p in points:
        a = a_of(float(p["week"]))
        rad = 4.4 if p.get("strong") else 3.3
        x, y = c + R * math.cos(a), c + R * math.sin(a)
        out.append(f'<circle cx="{_f(x)}" cy="{_f(y)}" r="{rad}" fill="{T.bg}" stroke="{p["color"]}" '
                   f'stroke-width="1.6"><title>{_e(p.get("label", ""))}</title></circle>')
        if p.get("strong"):
            out.append(f'<circle cx="{_f(x)}" cy="{_f(y)}" r="1.9" fill="{p["color"]}"/>')
    out.append(f'<line x1="{c}" y1="{c - 26}" x2="{c}" y2="{_f(c - R + 10)}" stroke="{T.faint}" '
               f'stroke-width="1" stroke-dasharray="2 3"/>')
    out.append(f'<text x="{c}" y="{c + 2}" text-anchor="middle" class="zp-mid">{_e(centre[0])}</text>'
               f'<text x="{c}" y="{c + 18}" text-anchor="middle" class="zp-f">{_e(centre[1])}</text>')
    return (f'<svg class="zv" width="100%" viewBox="0 0 {size} {size}" xmlns="http://www.w3.org/2000/svg">'
            f'{_style()}{"".join(out)}</svg>')


# -------------------------------------------------------------------- funnel --

def funnel(bands: list[dict], slots: list[dict], batches: int = 1, width: int = 640,
           band_h: int = 40) -> str:
    """bands: [{"title", "detail", "color", "on"?}] narrowing top to bottom;
    slots: [{"code", "label", "color"}] the shortlist cells; batches > 1 draws stacked exports
    that share the first slot (the common anchor)."""
    pad, gap = 10, 5
    n = max(1, len(bands))
    w_top, w_bot = width - 2 * pad, (width - 2 * pad) * 0.42
    out = []
    y = 6
    for k, b in enumerate(bands):
        t0 = w_top - (w_top - w_bot) * k / n
        t1 = w_top - (w_top - w_bot) * (k + 1) / n
        x0, x1 = (width - t0) / 2, (width - t1) / 2
        col = b.get("color") or T.teal
        on = b.get("on", True)
        out.append(f'<path d="M {_f(x0)} {y} L {_f(x0 + t0)} {y} L {_f(x1 + t1)} {y + band_h} L {_f(x1)} '
                   f'{y + band_h} Z" fill="{col}" fill-opacity="{0.16 if on else 0.04}" stroke="{col}" '
                   f'stroke-opacity="{0.9 if on else 0.3}" stroke-width="1"/>')
        out.append(f'<text x="{width / 2}" y="{y + band_h / 2 - 4}" text-anchor="middle" class="zp-s">'
                   f'{_e(b["title"])}</text>'
                   f'<text x="{width / 2}" y="{y + band_h / 2 + 10}" text-anchor="middle" class="zp-t">'
                   f'{_e(b.get("detail", ""))}</text>')
        y += band_h + gap
    # shortlist strip(s)
    m = max(1, len(slots))
    cell = min(52.0, (w_bot + 160) / m)
    sw = cell * m
    sx = (width - sw) / 2
    out.append(f'<line x1="{width / 2}" y1="{y - gap}" x2="{width / 2}" y2="{y + 14}" stroke="{T.faint}" '
               f'stroke-dasharray="2 3"/>')
    nb = max(1, min(int(batches), 4))
    y += 14 + (nb - 1) * 8
    for b in range(nb - 1, 0, -1):                      # ghost batches behind, offset up-right
        ox, oy = b * 8, -b * 8
        out.append(f'<rect x="{_f(sx + ox)}" y="{_f(y + oy)}" width="{_f(sw)}" height="{_f(cell * 0.8)}" '
                   f'fill="{T.bg}" stroke="{T.line}" stroke-width="1"/>')
        if slots:
            out.append(f'<rect x="{_f(sx + ox)}" y="{_f(y + oy)}" width="{_f(cell)}" height="{_f(cell * 0.8)}" '
                       f'fill="{slots[0]["color"]}" fill-opacity="0.25" stroke="{slots[0]["color"]}" '
                       f'stroke-opacity="0.6"/>')
    out.append(f'<rect x="{_f(sx)}" y="{_f(y)}" width="{_f(sw)}" height="{_f(cell * 0.8)}" fill="{T.bg}"/>')
    for i, s in enumerate(slots):
        x = sx + i * cell
        out.append(f'<rect x="{_f(x + 1)}" y="{_f(y)}" width="{_f(cell - 2)}" height="{_f(cell * 0.8)}" '
                   f'fill="{s["color"]}" fill-opacity="0.18" stroke="{s["color"]}" stroke-width="1">'
                   f'<title>{_e(s.get("label", ""))}</title></rect>'
                   f'<text x="{_f(x + cell / 2)}" y="{_f(y + cell * 0.4)}" text-anchor="middle" '
                   f'dominant-baseline="central" class="zp-s" style="fill:{s["color"]}">{_e(s["code"])}</text>')
    y2 = y + cell * 0.8
    if nb > 1 and slots:
        out.append(f'<text x="{_f(sx)}" y="{_f(y2 + 14)}" class="zp-f">{nb if batches <= 4 else "N"} EXPORTS · '
                   f'COMMON ANCHOR IN SLOT 1</text>')
        y2 += 14
    out.append(f'<text x="{_f(sx + sw)}" y="{_f(y2 + 14)}" text-anchor="end" class="zp-f">'
               f'{len(slots)} SLOTS PER EXPORT</text>')
    h = y2 + 22
    return (f'<svg class="zv" width="100%" viewBox="0 0 {width} {_f(h)}" xmlns="http://www.w3.org/2000/svg">'
            f'{_style()}{"".join(out)}</svg>')


# --------------------------------------------------------------- paired bars --

def paired_bars(cats: list[tuple[str, str]], series: list[dict], width: int = 560, bar: int = 9) -> str:
    """cats: [(label, sub)]; series: [{"label", "values" (0..1), "color", "dim"?}] -> grouped
    horizontal bars on a 0-100% axis with quarter hairlines and end labels."""
    left, right = 120, 44
    inner = width - left - right
    grp = bar * len(series) + 4 * (len(series) - 1) + 16
    top = 14
    h = top + grp * len(cats) + 8
    out = []
    for q in range(5):
        x = left + inner * q / 4
        out.append(f'<line x1="{_f(x)}" y1="{top - 4}" x2="{_f(x)}" y2="{h - 6}" stroke="{T.grid}"/>'
                   f'<text x="{_f(x)}" y="{top - 6}" text-anchor="middle" class="zp-f">{q * 25}%</text>')
    for i, (lab, sub) in enumerate(cats):
        y = top + i * grp + 6
        out.append(f'<text x="{left - 10}" y="{y + bar - 1}" text-anchor="end" class="zp-s">{_e(lab)}</text>'
                   f'<text x="{left - 10}" y="{y + bar + 11}" text-anchor="end" class="zp-f">{_e(sub)}</text>')
        for k, s in enumerate(series):
            v = max(0.0, min(1.0, float(s["values"][i])))
            yy = y + k * (bar + 4)
            op = 0.35 if s.get("dim") else 0.9
            out.append(f'<rect x="{left}" y="{_f(yy)}" width="{_f(inner * v)}" height="{bar}" fill="{s["color"]}" '
                       f'fill-opacity="{op}"><title>{_e(s["label"])} · {_e(lab)}: {v:.0%}</title></rect>'
                       f'<text x="{_f(left + inner * v + 5)}" y="{_f(yy + bar - 1.5)}" class="zp-t" '
                       f'style="fill:{s["color"]}">{v:.0%}</text>')
    return (f'<svg class="zv" width="100%" viewBox="0 0 {width} {h}" xmlns="http://www.w3.org/2000/svg">'
            f'{_style()}{"".join(out)}</svg>')
