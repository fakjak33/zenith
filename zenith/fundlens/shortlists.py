"""Named shortlists with an optional focused set of metrics.

A shortlist never changes scores: it only selects which funds (and which columns) appear on an
``SL - <name>`` tab. Ranks and 0-100 scores on that tab are the full comparison's; the value colours
compare the funds inside the list.

Focus keys (stable strings so they can be saved in a profile .yaml):
    score:<composite|raw|coverage|tier|breadth|rank_range|robust|weakest|recency>
    pillar:<pillar id>
    col:<canonical column>        e.g. col:sharpe_3y, col:net_er, col:nav_annual_2022
    mscore:<metric id>            the metric's blended 0-100 score
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

SCORE_FIELDS = {
    "composite": "Composite (Adjusted)", "raw": "Raw Score", "coverage": "Coverage", "tier": "Tier",
    "breadth": "Breadth", "rank_range": "Rank Range", "robust": "Robust Leader", "weakest": "Weakest Pillar",
    "recency": "Recency Flag",
}
SHEET_PREFIX = "SL - "
MAX_SHEET = 31


@dataclass
class Shortlist:
    name: str
    tickers: list[str] = field(default_factory=list)
    metrics: list[str] = field(default_factory=list)     # focus keys; empty = the full Master Ranking column set

    def to_dict(self) -> dict:
        return {"name": self.name, "tickers": list(self.tickers), "metrics": list(self.metrics)}


def clean_name(name: str, fallback: str = "Shortlist") -> str:
    name = re.sub(r"[\[\]:*?/\\]", "-", str(name or "")).strip()
    return name or fallback


def normalise(raw, known: set[str] | None = None) -> list[Shortlist]:
    """Lists from dicts / Shortlist objects / a bare ticker list (legacy single shortlist).

    Names are made unique *after* sheet-name truncation; tickers are upper-cased and de-duplicated
    (unknown tickers dropped when ``known`` is given); empty lists are dropped.
    """
    if not raw:
        return []
    if isinstance(raw, (list, tuple)) and raw and all(isinstance(x, str) for x in raw):
        raw = [{"name": "Shortlist", "tickers": list(raw)}]
    out: list[Shortlist] = []
    seen: set[str] = set()
    for i, x in enumerate(raw, start=1):
        x = x.to_dict() if isinstance(x, Shortlist) else dict(x)
        tick = list(dict.fromkeys(str(t).strip().upper() for t in x.get("tickers") or [] if str(t).strip()))
        if known is not None:
            tick = [t for t in tick if t in known]
        if not tick:
            continue
        base = clean_name(x.get("name"), f"Shortlist {i}")
        name, n = base, 2
        while sheet_title(name).lower() in seen:
            name = f"{base[:MAX_SHEET - len(SHEET_PREFIX) - 4]} ({n})"
            n += 1
        seen.add(sheet_title(name).lower())
        out.append(Shortlist(name, tick, [str(m) for m in x.get("metrics") or []]))
    return out


def sheet_title(name: str) -> str:
    return (SHEET_PREFIX + name)[:MAX_SHEET]


def parse_cli(values: list[str] | None) -> list[dict]:
    """``--shortlist "Requested=AAA,BBB"`` (repeatable) or ``--shortlist AAA,BBB``."""
    out = []
    for i, v in enumerate(values or [], start=1):
        name, _, rest = v.partition("=") if "=" in v else (f"Shortlist {i}" if len(values) > 1 else "Shortlist", "", v)
        out.append({"name": name.strip(), "tickers": [t for t in rest.split(",") if t.strip()]})
    return out


def focus_options(c, data_only: bool = False) -> dict[str, str]:
    """Every focus key available for this comparison -> display label (grouped by prefix, in a useful order).

    ``data_only``: only data columns (``col:`` keys), labelled with their metric family - no scores or pillars."""
    s, d = c.scores, c.d
    if data_only:
        from .datamode import data_columns
        return {f"col:{col}": f"{d.column_label(col)} · {fam}" for fam, col in data_columns(c)}
    # labels lead with the metric name (what chips show first); the group follows after " · "
    opts: dict[str, str] = {f"score:{k}": f"{v} · score" for k, v in SCORE_FIELDS.items()}
    opts.update({f"pillar:{p}": f"{s.pillar_labels[p]} · pillar score" for p in s.pillar_weights})
    listed: set[str] = set()
    for stt in s.statuses:
        if stt.status != "scored":
            continue
        for col in stt.columns:
            opts[f"col:{col}"] = f"{d.column_label(col)} · {s.pillar_labels[stt.pillar]}"
            listed.add(col)
    for stt in s.statuses:
        if stt.status == "scored" and stt.metric in d.by_id:
            opts[f"mscore:{stt.metric}"] = f"{d.by_id[stt.metric].label} · metric score 0-100"
    other = []
    for col in c.df.columns:
        if col in listed or str(col).startswith("_") or col in ("name", "ticker"):
            continue
        m, _, _ = d.column_meta(col)
        if m is None or m.kind == "id" or not c.df[col].notna().any():
            continue
        other.append((d.column_label(col), col))
    for lab, col in sorted(other, key=lambda x: x[0].lower()):
        opts[f"col:{col}"] = f"{lab} · data"
    return opts
