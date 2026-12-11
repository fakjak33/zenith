"""FUNDLENS · "Data only" mode: the upload as it is - no priorities, weights, screens, composite or ranks.

The engine still runs (it derives capture spread, worst year, history, ...), but with a neutral profile:
no screens (every fund is kept), recency control off and no direction overrides, so each metric is
coloured by its dictionary direction only (green = better where a metric has a good direction, neutral
blue where it has none). Nothing here is weighted or ranked, and no score is shown or exported.

Columns are grouped by the section headings of ``metrics.yaml`` (Trailing Returns, Risk, Fixed Income, ...),
so a metric added to the dictionary lands in the right group without any extra mapping.
"""
from __future__ import annotations

import copy
import re
from functools import lru_cache

from .dictionary import HORIZON_ORDER, METRICS_PATH
from .profile import load_profile

DATA_ONLY = "__data_only__"
DATA_ONLY_NAME = "Data only — no scoring"
DATA_ONLY_DESC = ("Every metric in the upload, as it is: no priorities, weights, screens, composite or ranks. Columns "
                  "are colour-coded (green = better where a metric has a good direction, blue = neutral) and sortable; "
                  "build shortlists and export a filterable workbook from there.")

FAMILY_ORDER = ["Fund", "Basics & Cost", "Trailing Returns", "Calendar Years", "Risk", "Derived", "Fixed Income",
                "Sectors", "Portfolio", "Medalist Inputs", "Other", "Dates"]
# workbook band colour (render_xlsx.BAND_COLORS key) per family
FAMILY_BAND = {"Fund": "identity", "Basics & Cost": "cost", "Trailing Returns": "returns",
               "Calendar Years": "consistency", "Risk": "risk_adjusted", "Derived": "composite",
               "Fixed Income": "rate_credit", "Sectors": "fit", "Portfolio": "fit", "Medalist Inputs": "pillars",
               "Other": "display", "Dates": "display"}
EXCLUDED_FAMILIES = {"Recency"}          # recency diagnostics depend on scoring settings - not raw data

# metrics.yaml section heading (first keyword found, in this order) -> family
_HEADINGS = [("identity", "Fund"), ("dates", "Dates"), ("basics", "Basics & Cost"),
             ("trailing returns", "Trailing Returns"), ("calendar-year", "Calendar Years"),
             ("risk analysis", "Risk"), ("fixed income", "Fixed Income"), ("derived by the engine", "Derived"),
             ("recency", "Recency"), ("copy-paste", "_mixed"), ("sector exposure", "Sectors"),
             ("equity portfolio", "Portfolio"), ("medalist", "Medalist Inputs"),
             ("derived from the portfolio", "Portfolio")]
_ID_RX = re.compile(r"\bid:\s*([A-Za-z0-9_]+)")


@lru_cache(maxsize=1)
def metric_families() -> dict[str, str]:
    """{metric id: family} from the section headings in metrics.yaml."""
    from .dictionary import load_dictionary
    by_id = load_dictionary().by_id
    fam, out = "Other", {}
    for line in METRICS_PATH.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s.startswith("#"):
            if s.startswith("# ----") or "copy-paste" in s.lower():
                low = s.lower()
                fam = next((f for k, f in _HEADINGS if k in low), fam)
            continue
        m = _ID_RX.search(line)
        if not m:
            continue
        mid = m.group(1)
        f = fam
        if f == "_mixed":                       # the pasted-grid section mixes several kinds of data point
            meta = by_id.get(mid)
            kind = meta.kind if meta else ""
            f = ("Fund" if kind == "text" else "Dates" if kind == "date" else
                 "Trailing Returns" if meta is not None and meta.horizons else "Basics & Cost")
        out.setdefault(mid, f)
    return out


def family_of(metric_id: str) -> str:
    return metric_families().get(metric_id, "Other")


def data_columns(c) -> list[tuple[str, str]]:
    """[(family, canonical column)] for every column of the comparison that holds data, in a stable order:
    family, then dictionary order, then horizon (YTD ... 15Y, since inception), then newest calendar year first."""
    d = c.d
    pos = {m.id: i for i, m in enumerate(d.metrics)}
    rows = []
    for col in c.df.columns:
        if str(col).startswith("_") or col in ("name", "ticker") or not c.df[col].notna().any():
            continue
        m, h, y = d.column_meta(col)
        if m is None or m.kind == "id":
            continue
        f = family_of(m.id)
        if f in EXCLUDED_FAMILIES:
            continue
        key = (FAMILY_ORDER.index(f) if f in FAMILY_ORDER else len(FAMILY_ORDER), pos.get(m.id, 10 ** 6),
               HORIZON_ORDER.index(h) if h in HORIZON_ORDER else len(HORIZON_ORDER), -(y or 0), str(col))
        rows.append((key, f, col))
    return [(f, col) for _, f, col in sorted(rows)]


def neutral_profile(base: dict) -> dict:
    """``base`` with every screen off, recency off and no direction overrides (dictionary directions only)."""
    p = copy.deepcopy(base)
    p["id"], p["name"] = "data_only", DATA_ONLY_NAME
    p["description"] = DATA_ONLY_DESC
    p["screens"] = {}
    p["overrides"] = {}
    p["recency"] = dict(p.get("recency") or {}, mode="off")
    return load_profile(p)
