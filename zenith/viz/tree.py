"""Outline tree: an indented hierarchy with hairline elbow connectors, as one SVG.

Used by PROCESS ARCHITECT's decision map (stage -> question -> option -> child
question). Pure and deterministic; colours come in on the nodes (THEME tokens),
long labels are cut to the width with the full text kept in a <title> tooltip.
"""

from __future__ import annotations

import html

from ..config import THEME as T


def _e(x) -> str:
    return html.escape(str(x))


def _flatten(nodes: list[dict], depth: int, rows: list, parent: int | None) -> None:
    for nd in nodes:
        rows.append((depth, nd, parent))
        me = len(rows) - 1
        _flatten(nd.get("children") or [], depth + 1, rows, me)


def outline_tree(nodes: list[dict], width: int = 340, row: int = 17, indent: int = 13,
                 font: float = 10.5) -> str:
    """nodes: [{"label", "color"?, "mark"?: dot|ring|tick|None, "strong"?: bool, "dim"?: bool,
    "prefix"?: str, "tip"?: str, "children"?: [...]}] -> SVG string.

    mark: dot = filled circle (chosen), ring = hollow circle (not chosen), tick = short bar (a
    heading such as a stage), None = text only. prefix is drawn in `color` before the label."""
    rows: list[tuple[int, dict, int | None]] = []
    _flatten(nodes, 0, rows, None)
    if not rows:
        return (f'<svg class="zv" width="100%" viewBox="0 0 {width} {row}" xmlns="http://www.w3.org/2000/svg">'
                f'<text x="6" y="{row * 0.7:.1f}" class="zt-q">—</text></svg>')
    cw = font * 0.6                                     # monospace advance
    h = row * len(rows) + 6
    x_of = [6 + d * indent for d, _, _ in rows]
    y_of = [row * (k + 0.5) + 3 for k in range(len(rows))]
    lines, marks, texts = [], [], []
    last_child: dict[int, int] = {}
    for k, (_, _, p) in enumerate(rows):
        if p is not None:
            last_child[p] = k
    for k, (d, nd, p) in enumerate(rows):
        x, y = x_of[k], y_of[k]
        if p is not None:                               # elbow from the parent's spine
            sx = x_of[p] + 3
            lines.append(f'<path d="M {sx:.1f} {y:.1f} H {x - 2:.1f}" class="zt-l"/>')
        if k in last_child:
            sx = x + 3
            lines.append(f'<path d="M {sx:.1f} {y + 4:.1f} V {y_of[last_child[k]]:.1f}" class="zt-l"/>')
        col = nd.get("color") or T.muted
        mark = nd.get("mark")
        tx = x + 9 if mark else x
        if mark == "dot":
            marks.append(f'<circle cx="{x + 3:.1f}" cy="{y:.1f}" r="2.8" fill="{col}"/>')
        elif mark == "ring":
            marks.append(f'<circle cx="{x + 3:.1f}" cy="{y:.1f}" r="2.6" fill="{T.bg}" stroke="{col}" '
                         f'stroke-width="0.9" opacity="0.7"/>')
        elif mark == "tick":
            marks.append(f'<rect x="{x + 2:.1f}" y="{y - 5:.1f}" width="2" height="10" fill="{col}"/>')
        prefix = nd.get("prefix") or ""
        room = max(4, int((width - tx - 4) / cw) - len(prefix) - (1 if prefix else 0))
        label = str(nd.get("label", ""))
        shown = label if len(label) <= room else label[:room - 1].rstrip() + "…"
        cls = "zt-s" if nd.get("strong") else "zt-q"
        fill = T.text if nd.get("strong") else (T.faint if nd.get("dim") else
                                                (col if mark == "dot" else T.muted))
        pre = f'<tspan fill="{col}">{_e(prefix)} </tspan>' if prefix else ""
        tip = nd.get("tip") or label
        texts.append(f'<text x="{tx:.1f}" y="{y + font * 0.35:.1f}" class="{cls}" fill="{fill}">'
                     f'<title>{_e(tip)}</title>{pre}{_e(shown)}</text>')
    style = (f'<style>.zt-l{{stroke:{T.line};stroke-width:1;fill:none}}'
             f'.zt-q{{font:{font}px "JetBrains Mono",monospace}}'
             f'.zt-s{{font:600 {font}px "JetBrains Mono",monospace;letter-spacing:.04em}}</style>')
    return (f'<svg class="zv" width="100%" viewBox="0 0 {width} {h}" xmlns="http://www.w3.org/2000/svg">'
            f'{style}{"".join(lines)}{"".join(marks)}{"".join(texts)}</svg>')
