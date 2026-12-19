"""PROCESS ARCHITECT · content model and choice state (no Streamlit).

The content (stages -> questions -> options -> params / child questions, sleeves,
calendar, records) lives in ``content.json`` next to this file. The standalone
builder at ``docs/allocator-process/decision_tree.html`` embeds the same JSON
(``python -m zenith.process_architect.sync_html`` refreshes it), so both read one
source.

The choice state has the shape the HTML builder saves with SAVE JSON, so a file
saved in one loads in the other::

    {"ans": {qid: [oid, ...]}, "par": {"oid.pid": value}, "notes": {qid: text},
     "prof": {field: text}, "veh": [vehicle, ...], "sleeves": [sleeve id, ...]}
"""
from __future__ import annotations

import copy
import datetime as dt
import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Iterator

CONTENT_PATH = Path(__file__).with_name("content.json")
RATINGS = ("rec", "ok", "cau", "no")
PLACEHOLDER = re.compile(r"\{(\w+)\}")


@lru_cache(maxsize=1)
def _cached() -> dict:
    return json.loads(CONTENT_PATH.read_text(encoding="utf-8"))


def content() -> dict:
    """The parsed content model (shared, treat as read-only)."""
    return _cached()


# ------------------------------------------------------------------ walking --

@dataclass(frozen=True)
class QRef:
    q: dict                       # the question
    stage: dict
    depth: int                    # 0 = top-level question of the stage
    parent_opt: dict | None       # option whose selection reveals this question
    parent_q: dict | None


def walk(stage: dict) -> Iterator[QRef]:
    """Every question of a stage in document order, children right after their parent question."""
    def rec(qs, depth, po, pq):
        for q in qs:
            yield QRef(q, stage, depth, po, pq)
            for o in q["options"]:
                if o.get("children"):
                    yield from rec(o["children"], depth + 1, o, q)
    yield from rec(stage["questions"], 0, None, None)


def all_questions(c: dict | None = None) -> Iterator[QRef]:
    for st in (c or content())["stages"]:
        yield from walk(st)


def all_options(c: dict | None = None) -> Iterator[tuple[dict, dict]]:
    """(question, option) for every option, children included."""
    for r in all_questions(c):
        for o in r.q["options"]:
            yield r.q, o


def find_question(qid: str, c: dict | None = None) -> dict | None:
    return next((r.q for r in all_questions(c) if r.q["id"] == qid), None)


def stage_by_id(sid: str, c: dict | None = None) -> dict | None:
    return next((s for s in (c or content())["stages"] if s["id"] == sid), None)


# -------------------------------------------------------------------- state --

def today() -> str:
    return dt.date.today().isoformat()


def fresh(c: dict | None = None) -> dict:
    c = c or content()
    return {"ans": {}, "par": {}, "notes": {},
            "prof": {"date": today(), "version": "1.0", "firm": "", "approver": "Investment Committee"},
            "veh": list(c.get("default_vehicles", [])), "sleeves": []}


def normalise(raw: dict, c: dict | None = None) -> dict:
    """A loaded/saved state with every key present and the right container types.
    Unknown option ids are kept (they are ignored when read), like the HTML builder."""
    s = fresh(c)
    if not isinstance(raw, dict):
        return s
    for k in ("ans", "par", "notes", "prof"):
        if isinstance(raw.get(k), dict):
            s[k] = dict(raw[k])
    for k in ("veh", "sleeves"):
        if isinstance(raw.get(k), list):
            s[k] = [str(x) for x in raw[k]]
    s["ans"] = {str(q): [str(o) for o in v] for q, v in s["ans"].items() if isinstance(v, list)}
    return s


def from_json(text: str, c: dict | None = None) -> dict:
    """Parse a SAVE JSON file (from either builder); ValueError if it is not one."""
    try:
        raw = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError("not JSON") from exc
    if not isinstance(raw, dict) or not isinstance(raw.get("ans"), dict):
        raise ValueError("not a saved Process Architect file")
    return normalise(raw, c)


def to_json(state: dict) -> str:
    return json.dumps(state, indent=2, ensure_ascii=False)


def recommended(state: dict, c: dict | None = None) -> dict:
    """Every recommended option selected; profile, vehicles, sleeves, notes and params kept.
    Single-choice questions take the first recommended option."""
    c = c or content()
    s = fresh(c)
    for k in ("prof", "veh", "sleeves", "notes", "par"):
        s[k] = copy.deepcopy(state.get(k, s[k]))
    for r in all_questions(c):
        ids = [o["id"] for o in r.q["options"] if o["rating"] == "rec"]
        s["ans"][r.q["id"]] = ids[:1] if r.q["type"] == "single" else ids
    return s


def selected(state: dict, q: dict) -> list[str]:
    return list(state.get("ans", {}).get(q["id"], []))


def chosen(state: dict, q: dict) -> list[dict]:
    """Selected options of q, in content order (unknown ids dropped)."""
    s = set(selected(state, q))
    return [o for o in q["options"] if o["id"] in s]


def is_active(state: dict, r: QRef) -> bool:
    """True when r's own parent option is selected (top-level questions always are). This checks one
    link only; active() follows the whole chain."""
    return r.parent_opt is None or r.parent_opt["id"] in selected(state, r.parent_q)


def active(state: dict, stage: dict) -> list[QRef]:
    """Questions of a stage that are visible: top-level ones plus children whose whole parent chain
    is selected."""
    out, live = [], set()
    for r in walk(stage):
        if r.parent_opt is None or (r.parent_q["id"] in live and is_active(state, r)):
            out.append(r)
            live.add(r.q["id"])
    return out


def toggle(state: dict, qid: str, oid: str, c: dict | None = None) -> None:
    """The HTML builder's click: single = select / clear; multi = add / remove."""
    q = find_question(qid, c)
    s = selected(state, q)
    if q["type"] == "single":
        s = [] if s[:1] == [oid] else [oid]
    else:
        s = [x for x in s if x != oid] if oid in s else s + [oid]
    state.setdefault("ans", {})[qid] = s


def param_value(state: dict, o: dict, p: dict):
    k = f'{o["id"]}.{p["id"]}'
    par = state.get("par", {})
    return par[k] if k in par else p["default"]


def fmt_value(v) -> str:
    """String(v) as JavaScript would print it, so both builders write identical clauses."""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float):
        if v != v:
            return "NaN"
        return str(int(v)) if v.is_integer() else repr(v)
    return "" if v is None else str(v)


def fill(state: dict, o: dict) -> str:
    """The option's SOP clause with every {param} replaced by its current value."""
    t = o.get("sop") or ""
    for p in o.get("params") or []:
        t = t.replace("{" + p["id"] + "}", fmt_value(param_value(state, o, p)))
    return t


def stage_status(state: dict, stage: dict) -> str:
    """'' (untouched), 'part' or 'done', over the visible questions."""
    qs = active(state, stage)
    done = sum(1 for r in qs if selected(state, r.q))
    return "" if done == 0 else "done" if done == len(qs) else "part"


def counts(state: dict, c: dict | None = None) -> dict[str, int]:
    """Selected options by rating, over visible questions only."""
    out = {k: 0 for k in RATINGS}
    for st in (c or content())["stages"]:
        for r in active(state, st):
            for o in chosen(state, r.q):
                out[o["rating"]] += 1
    return out


def undefined(state: dict, c: dict | None = None) -> list[QRef]:
    """Visible questions with nothing selected (they print 'Not yet defined' in the SOP)."""
    return [r for st in (c or content())["stages"] for r in active(state, st) if not chosen(state, r.q)]
