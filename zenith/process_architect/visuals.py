"""PROCESS ARCHITECT · choices -> signature visuals (zenith.viz builders, THEME tokens).

No Streamlit here: each function takes the choice state and returns an SVG string (or the
rows a legend needs), so the page and the tests share one mapping.
"""
from __future__ import annotations

from ..config import THEME as T
from ..viz.process import cycle_clock, funnel, orbit, paired_bars
from ..viz.tree import outline_tree
from . import model as M
from . import sop as S

RC = {"rec": T.teal, "ok": T.ice, "cau": T.amber, "no": T.coral}
STATUS_FILL = {"done": (T.teal, 0.30), "part": (T.amber, 0.22), "": (T.faint, 0.10)}


def _num(v, default: float) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def _all_leaves(q: dict) -> int:
    """Outer segments under a question when every branch is open (children included)."""
    return sum(max(1, sum(_all_leaves(ch) for ch in o.get("children") or [])) for o in q["options"])


# ---------------------------------------------------------------------- orbit --

def orbit_tree(state: dict, all_branches: bool, cur: str | None) -> list[dict]:
    """Stages -> questions -> options (-> child questions -> options). Stage and question spans are
    fixed by the full tree, so the dial keeps its shape when switching path / all branches."""
    ratings = M.content()["ratings"]

    def q_node(q: dict) -> dict:
        sel = set(M.selected(state, q))
        kids = []
        for o in q["options"]:
            on = o["id"] in sel
            if not (all_branches or on):
                continue
            kids.append({"label": o["label"], "color": RC[o["rating"]], "alpha": 0.8 if on else 0.10,
                         "tip": f"{q['title']} → {o['label']} · {ratings[o['rating']]}{'' if on else ' (not chosen)'}",
                         "children": [q_node(ch) for ch in o.get("children") or []] if on else []})
        if not kids:
            kids = [{"label": "unanswered", "color": T.faint, "alpha": 0.06, "tip": f"{q['title']} · unanswered"}]
        return {"label": q["title"], "color": T.muted, "alpha": 0.20 if sel else 0.05,
                "weight": _all_leaves(q), "tip": q["title"], "children": kids}

    out = []
    for st in M.content()["stages"]:
        status = M.stage_status(state, st)
        col, a = STATUS_FILL[status]
        node = {"label": st["title"], "text": st["num"], "color": col, "alpha": a,
                "tip": f"{st['num']} {st['title']} · {({'done': 'complete', 'part': 'partly answered'}).get(status, 'open')}",
                "weight": sum(_all_leaves(q) for q in st["questions"]),
                "children": [q_node(q) for q in st["questions"]]}
        if st["id"] == cur:
            node.update(stroke=T.text, stroke_width=1.4)
        out.append(node)
    return out


def defined_share(state: dict) -> float:
    vis = [r for st in M.content()["stages"] for r in M.active(state, st)]
    return sum(1 for r in vis if M.chosen(state, r.q)) / len(vis) if vis else 0.0


def orbit_svg(state: dict, all_branches: bool, cur: str | None, size: int = 400) -> str:
    return orbit(orbit_tree(state, all_branches, cur), size=size,
                 big=f"{defined_share(state):.0%}", sub="DEFINED")


def outline_svg(state: dict, stage: dict | None, width: int = 330) -> str:
    """The text tree: one stage (chosen path) or, with stage None, every stage."""
    def q_node(q: dict) -> dict:
        sel = set(M.selected(state, q))
        kids = [{"label": o["label"], "mark": "dot", "color": RC[o["rating"]],
                 "children": [q_node(ch) for ch in o.get("children") or []]}
                for o in q["options"] if o["id"] in sel]
        return {"label": q["title"], "children": kids or [{"label": "— unanswered", "dim": True}]}
    stages = [stage] if stage else M.content()["stages"]
    return outline_tree([{"label": s["title"].split(":")[0], "prefix": s["num"], "mark": "tick", "strong": True,
                          "color": T.teal, "children": [q_node(q) for q in s["questions"]]} for s in stages],
                        width=width)


# --------------------------------------------------------------------- clock --

def clock_parts(state: dict) -> tuple[int, int, list[dict], list[dict], list[tuple[str, str, str]]]:
    """(lo, hi, spans, points, legend rows (colour, when, what)) for the review-cycle dial."""
    wk = S.calendar_weeks(state)
    form, dl = _num(wk["form"], 8), _num(wk["deadline"], 6)
    whole, short = _num(wk["wholesale"], 5), _num(wk["shortlist"], 4)
    spans = [
        {"start": -form, "end": -dl, "color": T.amber, "label": "02 · proposal window (form → deadline)"},
        {"start": -whole, "end": -short, "color": T.cyan, "label": "03–04 · universes, screens, shortlist"},
        {"start": -4, "end": -2, "color": T.violet, "label": "05 · comparative analysis"},
        {"start": -3, "end": -1, "color": T.magenta, "label": "06 · qualitative diligence"},
        {"start": 1, "end": 4, "color": T.mint, "label": "08 · implementation"},
    ]
    points = [
        {"week": -form, "color": T.amber, "label": f"Week −{form:g} · send proposal form"},
        {"week": -dl, "color": T.amber, "label": f"Week −{dl:g} · proposal deadline"},
        {"week": -whole, "color": T.orange, "label": f"Week −{whole:g} · wholesale day"},
        {"week": -short, "color": T.cyan, "label": f"Week −{short:g} · 10-slot shortlist"},
        {"week": 0, "color": T.text, "label": "Week 0 · decision meeting", "strong": True},
    ]
    lo = int(min(-8, -form)) - 1
    legend = [(T.amber, f"−{form:g} → −{dl:g}", "Proposal form out → deadline"),
              (T.orange, f"−{whole:g}", "Wholesale day; universes; hard screens"),
              (T.cyan, f"−{short:g}", "Composite ranking; 10-slot shortlist"),
              (T.violet, "−4 → −2", "Comparative analysis; finalists"),
              (T.magenta, "−3 → −1", "Qualitative diligence; independent scoring"),
              (T.text, "0", "Decision meeting; premortem; memo"),
              (T.mint, "+1 → +4", "Implementation; communications; log")]
    return lo, 4, spans, points, legend


def clock_svg(state: dict, size: int = 360) -> str:
    lo, hi, spans, points, _ = clock_parts(state)
    return cycle_clock(lo, hi, spans, points, size=size)


# -------------------------------------------------------------------- funnel --

SLOT_COLORS = {"A": T.teal, "I": T.ice, "P": T.amber, "C": T.violet, "W": T.magenta, "?": T.faint}
SLOT_NAMES = {"A": "Passive anchor", "I": "Incumbent", "P": "Screened proposal", "C": "Composite leader",
              "W": "Wild card", "?": "Not yet planned"}


def _chosen_ids(state: dict, qid: str) -> list[str]:
    q = M.find_question(qid)
    return [o["id"] for o in M.chosen(state, q)] if q else []


def _param(state: dict, oid: str, pid: str, default: float) -> float:
    for _, o in M.all_options():
        if o["id"] == oid:
            p = next(p for p in o["params"] if p["id"] == pid)
            return _num(M.param_value(state, o, p), default)
    return default


def slot_plan(state: dict) -> list[str]:
    """Ten slot codes from the slot-allocation choice (s3): A anchor, I incumbent, P proposal,
    C composite leader, W wild card, ? unplanned."""
    s3 = _chosen_ids(state, "s3")
    if "s3a" in s3:
        p = int(max(0, min(4, _param(state, "s3a", "p", 2))))
        w = int(max(0, min(3, _param(state, "s3a", "w", 1))))
        head = ["A", "I"] + ["P"] * p
        tail = ["W"] * w
        return (head + ["C"] * max(0, 10 - len(head) - len(tail)) + tail)[:10]
    if "s3b" in s3:
        return ["A"] + ["C"] * 9
    return ["?"] * 10


def funnel_svg(state: dict, width: int = 640) -> str:
    def label(qid: str, fallback: str) -> tuple[str, bool]:
        q = M.find_question(qid)
        os_ = M.chosen(state, q)
        return (os_[0]["label"] if os_ else fallback), bool(os_)

    u, u_on = label("u1", "peer group not yet defined")
    s1 = len(_chosen_ids(state, "s1"))
    rank, r_on = label("s2", "ranking method not yet chosen")
    if "s2a" in _chosen_ids(state, "s2"):
        rank = (f"composite · {len(_chosen_ids(state, 's2a1'))} metrics × "
                f"{len(_chosen_ids(state, 's2a2'))} horizons")
    bands = [
        {"title": "UNIVERSE", "detail": u, "color": T.cyan, "on": u_on},
        {"title": "HARD SCREENS", "detail": f"{s1} pass / fail screens" if s1 else "no screens chosen",
         "color": T.teal, "on": bool(s1)},
        {"title": "RANKING", "detail": rank, "color": T.violet, "on": r_on},
        {"title": "SHORTLIST", "detail": "one rolling-return export", "color": T.amber,
         "on": bool(_chosen_ids(state, "s3"))},
    ]
    plan = slot_plan(state)
    slots = [{"code": c, "label": SLOT_NAMES[c], "color": SLOT_COLORS[c]} for c in plan]
    batches = 3 if "s4a" in _chosen_ids(state, "s4") else 1
    return funnel(bands, slots, batches=batches, width=width)


# --------------------------------------------------------------- strike sim --

def strike_svg(state: dict, width: int = 560) -> str:
    sim = M.content()["evidence"]["strike_simulation"]
    cols = {"strike": T.coral, "rolling_ir": T.teal}
    series = [{"label": t["label"], "values": t["values"], "color": cols[t["id"]]} for t in sim["tests"]]
    return paired_bars([(lv["label"], lv["sub"]) for lv in sim["levels"]], series, width=width)
