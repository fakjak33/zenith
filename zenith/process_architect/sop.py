"""PROCESS ARCHITECT · SOP generator: a port of buildSOP() in decision_tree.html.

build() returns the SOP as Markdown and as an HTML fragment; document() wraps the
fragment in a standalone, printable page (white paper, styles from sop.css).
tests/test_process_architect.py checks the Markdown against output captured from
the original JavaScript, so the two builders write the same procedure.
"""
from __future__ import annotations

import html
import re
from dataclasses import dataclass, field
from pathlib import Path

from . import model as M

CSS_PATH = Path(__file__).with_name("sop.css")
UNDEFINED = "Not yet defined"


def _e(x) -> str:
    return html.escape(str(x if x is not None else ""), quote=True)


def join_list(a: list[str]) -> str:
    if len(a) <= 1:
        return a[0] if a else ""
    if len(a) == 2:
        return f"{a[0]} and {a[1]}"
    return ", ".join(a[:-1]) + " and " + a[-1]


@dataclass
class Deviation:
    stage: dict
    q: dict
    o: dict


@dataclass
class SOP:
    md: str
    html: str
    deviations: list[Deviation] = field(default_factory=list)
    undefined: int = 0


def calendar_weeks(state: dict, c: dict | None = None) -> dict:
    """Week numbers behind the operating calendar: form, deadline, wholesale (weeks before the
    decision, from the chosen a3a / a4a params or their defaults) and shortlist = max(wholesale - 1, 1)."""
    c = c or M.content()
    vals = {}
    for name, ref in c["calendar"]["refs"].items():
        q = M.find_question(ref["question"], c)
        o = next((x for x in q["options"] if x["id"] == ref["option"]), None) if q else None
        if o is not None and o["id"] in M.selected(state, q):
            p = next(p for p in o["params"] if p["id"] == ref["param"])
            vals[name] = M.param_value(state, o, p)
        else:
            vals[name] = ref["default"]
    try:
        vals["shortlist"] = max(float(vals["wholesale"]) - 1, 1)
    except (TypeError, ValueError):
        vals["shortlist"] = 1
    return vals


def _calendar(state: dict, c: dict) -> list[tuple[str, str]]:
    txt = {k: M.fmt_value(v) for k, v in calendar_weeks(state, c).items()}
    return [(M.PLACEHOLDER.sub(lambda m: txt.get(m.group(1), m.group(0)), r["when"]), r["activity"])
            for r in c["calendar"]["rows"]]


def build(state: dict, rationale: bool = True, playbook: bool = True, c: dict | None = None,
          generated: str | None = None) -> SOP:
    c = c or M.content()
    rl = c["ratings"]
    pf = state.get("prof", {})
    notes = state.get("notes", {})
    firm = pf.get("firm") or "[Firm / team]"
    H: list[str] = []
    D: list[str] = []      # markdown
    dev: list[Deviation] = []
    undefined = 0

    H.append(f"<h1>{_e(firm)}<br>Manager Selection &amp; Review: Standard Operating Procedure</h1>")
    H.append(f'<div class="meta"><b>VERSION</b> {_e(pf.get("version") or "1.0")} &nbsp;·&nbsp; '
             f'<b>EFFECTIVE</b> {_e(pf.get("date") or "")} &nbsp;·&nbsp; <b>APPROVED BY</b> '
             f'{_e(pf.get("approver") or "")}<br><b>PREPARED BY</b> {_e(pf.get("author") or "")} &nbsp;·&nbsp; '
             f'<b>GENERATED</b> {_e(generated or M.today())} with Process Architect</div>')
    D += [f"# {firm} — Manager Selection & Review: Standard Operating Procedure", "",
          f'Version {pf.get("version") or "1.0"} · Effective {pf.get("date") or ""} · Approved by '
          f'{pf.get("approver") or ""} · Prepared by {pf.get("author") or ""}', ""]

    # 1 purpose
    sleeves = [s["name"] for s in c["sleeves"] if s["id"] in state.get("sleeves", [])]
    models, data, system = pf.get("models"), pf.get("data"), pf.get("system")
    vehicles = join_list(list(state.get("veh", []))) or "all vehicles"
    purpose = (f"This procedure governs how {firm} monitors, compares, selects and replaces the investment "
               f"vehicles held in its model portfolios{f' ({models} models)' if models else ''}. It covers "
               f"{vehicles}{' across the following sleeves: ' + ', '.join(sleeves) if sleeves else ''}. "
               "It standardizes the inputs and the order of judgment, not the answer: discretion is applied "
               "where it adds value, and every departure from the scorecard is documented. "
               f"{f'Primary data sources: {data}.' if data else ''} "
               f"{f'Model tracking system: {system}.' if system else ''}")
    H.append(f"<h2>1 · Purpose &amp; scope</h2><p>{_e(purpose)}</p>")
    D += ["## 1. Purpose & scope", "", purpose, ""]

    # 2 calendar
    cal = _calendar(state, c)
    H.append("<h2>2 · Operating calendar</h2><table><tr><th>When</th><th>Activity</th></tr>"
             + "".join(f'<tr><td class="when">{_e(w)}</td><td>{_e(a)}</td></tr>' for w, a in cal) + "</table>")
    D += ["## 2. Operating calendar", "", "| When | Activity |", "|---|---|", *[f"| {w} | {a} |" for w, a in cal], ""]

    # stages
    sec = 3
    for st in c["stages"]:
        H.append(f'<h2>{sec} · Stage {_e(st["num"])}: {_e(st["title"])} <span class="when-h">({_e(st["when"])})</span></h2>')
        D += [f'## {sec}. Stage {st["num"]} — {st["title"]} ({st["when"]})', ""]

        def clause(q: dict, num: str, depth: int) -> None:
            nonlocal undefined
            os_ = M.chosen(state, q)
            cls = "cl sub" if depth else "cl"
            ind = "  " * depth
            if not os_:
                undefined += 1
                H.append(f'<div class="{cls}"><span class="h">{num} {_e(q["title"])}.</span> '
                         f'<i class="undef">{UNDEFINED}.</i></div>')
                D.extend([f'{ind}**{num} {q["title"]}.** _{UNDEFINED}._', ""])
                return
            ttl = _e(q["title"]) + ("" if re.search(r"[?.!:]$", q["title"]) else ".")
            if q["type"] == "multi":
                lead = q.get("lead") or "Applies:"
                items = []
                for o in os_:
                    f = M.fill(state, o).strip()
                    items.append(f[:1].upper() + f[1:])
                H.append(f'<div class="{cls}"><span class="h">{num} {ttl}</span> {_e(lead)}<ul>'
                         + "".join(f"<li>{_e(x)}</li>" for x in items) + "</ul></div>")
                D.extend([f'{ind}**{num} {q["title"]}** {lead}', "", *[f"{ind}- {x}" for x in items], ""])
            else:
                txt = " ".join(M.fill(state, o) for o in os_)
                H.append(f'<div class="{cls}"><span class="h">{num} {ttl}</span> {_e(txt)}</div>')
                D.extend([f'{ind}**{num} {q["title"]}** {txt}', ""])
            note = notes.get(q["id"])
            if note:
                H.append(f'<div class="{cls} note"><i>Firm note:</i> {_e(note)}</div>')
                D.extend([f"{ind}_Firm note:_ {note}", ""])
            if rationale and q.get("why"):
                H.append(f'<div class="rat{" sub" if depth else ""}">Rationale: {_e(q["why"])}</div>')
                D.extend([f'{ind}> Rationale: {q["why"]}', ""])
            dev.extend(Deviation(st, q, o) for o in os_ if o["rating"] in ("cau", "no"))
            k = 1
            for o in os_:
                for ch in o.get("children") or []:
                    clause(ch, f"{num}.{k}", depth + 1)
                    k += 1

        for n, q in enumerate(st["questions"], 1):
            clause(q, f"{sec}.{n}", 0)
        sec += 1

    # playbook
    if playbook:
        rows = [s for s in c["sleeves"] if s["id"] in state.get("sleeves", [])]
        H.append(f"<h2>{sec} · Sleeve playbook</h2>")
        D += [f"## {sec}. Sleeve playbook", ""]
        if rows:
            H.append("<table><tr><th>Sleeve</th><th>Role · default</th><th>Metrics that matter</th>"
                     "<th>Red flags</th><th>Key question</th></tr>"
                     + "".join(f'<tr><td><b>{_e(r["name"])}</b></td><td>{_e(r["role"])}</td><td>{_e(r["metrics"])}'
                               f'</td><td>{_e(r["red_flags"])}</td><td>{_e(r["question"])}</td></tr>' for r in rows)
                     + "</table>")
            D += ["| Sleeve | Role · default | Metrics that matter | Red flags | Key question |",
                  "|---|---|---|---|---|",
                  *[f'| {r["name"]} | {r["role"]} | {r["metrics"]} | {r["red_flags"]} | {r["question"]} |'
                    for r in rows], ""]
        else:
            H.append("<p><i>No sleeves selected in the firm profile.</i></p>")
            D += ["_No sleeves selected._", ""]
        sec += 1

    # deviations
    H.append(f"<h2>{sec} · Deviations from recommended practice</h2>")
    D += [f"## {sec}. Deviations from recommended practice", ""]
    if dev:
        for d in dev:
            t = (f'Stage {d.stage["num"]} · {d.q["title"]}: “{d.o["label"]}” ({rl[d.o["rating"]].lower()}). '
                 f'{d.o.get("desc") or ""}')
            note = notes.get(d.q["id"])
            H.append(f'<div class="dev">{_e(t)}<br><i>Justification:</i> {_e(note)}</div>' if note else
                     f'<div class="dev">{_e(t)}<br><i>Justification: record why this choice suits the firm.</i></div>')
            D.append(f"- {t}" + (f" Justification: {note}" if note else " _Justification required._"))
        D.append("")
    else:
        H.append("<p>None. Every selected option is rated recommended or acceptable.</p>")
        D += ["None.", ""]
    sec += 1

    # records
    recs = c["records"]
    H.append(f"<h2>{sec} · Required records &amp; templates</h2><ul>" + "".join(f"<li>{_e(r)}</li>" for r in recs)
             + f'</ul><p class="small">{_e(c.get("records_note", ""))}</p>')
    D += [f"## {sec}. Required records & templates", "", *[f"- {r}" for r in recs], ""]
    H.append('<div class="sig"><div>Prepared by</div><div>Approved by</div><div>Date</div></div>')
    H.append(f'<p class="disc">{_e(c.get("disclaimer", ""))}</p>')
    return SOP(md="\n".join(D), html="\n".join(H), deviations=dev, undefined=undefined)


def document(sop: SOP, firm: str = "") -> str:
    """A standalone printable HTML page around the SOP fragment (no scripts; fonts fall back
    to the system monospace / sans when offline)."""
    css = CSS_PATH.read_text(encoding="utf-8")
    t = f"{firm} Manager Selection SOP".strip()
    return (f'<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8"><title>{_e(t)}</title>'
            f"<style>\n{css}\n</style></head><body><div class=\"paper\">\n{sop.html}\n</div></body></html>\n")


def filename(state: dict, ext: str) -> str:
    firm = (state.get("prof") or {}).get("firm") or "firm"
    stem = re.sub(r"[^a-z0-9]+", "_", firm, flags=re.I).strip("_") or "firm"
    return f"{stem}_Manager_Selection_SOP.{ext}"
