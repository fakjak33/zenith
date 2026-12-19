"""PROCESS ARCHITECT -- content integrity, SOP generation, the shared HTML copy and the page.

Offline. The golden Markdown in tests/fixtures/process_architect was produced by running
buildSOP() from the original docs/allocator-process/decision_tree.html headless (node), so
the parity tests pin the Python port to the JavaScript builder's output.
"""
from __future__ import annotations

import re
import xml.dom.minidom as minidom
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from zenith.process_architect import model as M
from zenith.process_architect import sop as SOP
from zenith.process_architect import sync_html
from zenith.process_architect import visuals as V
from zenith.viz import process as PV
from zenith.viz.tree import outline_tree

FIX = Path(__file__).parent / "fixtures" / "process_architect"


# ------------------------------------------------------------------ content --

def test_every_option_id_is_unique():
    ids = [o["id"] for _, o in M.all_options()]
    dupes = sorted({i for i in ids if ids.count(i) > 1})
    assert not dupes, dupes
    assert len(ids) > 200


def test_every_question_id_is_unique():
    ids = [r.q["id"] for r in M.all_questions()]
    assert len(ids) == len(set(ids))


def test_every_placeholder_has_a_matching_param():
    bad = []
    for q, o in M.all_options():
        params = {p["id"] for p in o.get("params") or []}
        for name in M.PLACEHOLDER.findall(o.get("sop", "")):
            if name not in params:
                bad.append(f"{q['id']}/{o['id']}: {{{name}}}")
    assert not bad, bad


def test_every_param_is_used_by_its_clause():
    unused = [f"{o['id']}.{p['id']}" for _, o in M.all_options() for p in o.get("params") or []
              if "{" + p["id"] + "}" not in o.get("sop", "")]
    assert not unused, unused


def test_content_shapes_are_valid():
    c = M.content()
    for r in M.all_questions():
        assert r.q["type"] in ("single", "multi"), r.q["id"]
        assert r.q["options"], r.q["id"]
        assert any(o["rating"] == "rec" for o in r.q["options"]), f"{r.q['id']} has no recommended option"
        for o in r.q["options"]:
            assert o["rating"] in M.RATINGS and o["label"] and o["sop"], o["id"]
            for p in o.get("params") or []:
                assert p["type"] in ("number", "text"), (o["id"], p)
                if p["type"] == "number":
                    assert isinstance(p["default"], (int, float)), (o["id"], p)
    assert set(c["ratings"]) == set(M.RATINGS)
    for name, ref in c["calendar"]["refs"].items():           # calendar weeks read real params
        o = next(o for q, o in M.all_options() if q["id"] == ref["question"] and o["id"] == ref["option"])
        assert any(p["id"] == ref["param"] for p in o["params"]), name
    sleeves = [s["id"] for s in c["sleeves"]]
    assert len(sleeves) == len(set(sleeves)) == 16


def test_html_builder_embeds_the_same_content():
    """docs/allocator-process/decision_tree.html carries content.json inline; run
    `python -m zenith.process_architect.sync_html` after editing the JSON."""
    html_text = sync_html.HTML_PATH.read_text(encoding="utf-8")
    assert sync_html.embedded(html_text) == M.content()
    assert "const STAGES = CONTENT.stages" in html_text      # the page reads it, not a stale literal
    assert "O(\"g1a\"" not in html_text


# ------------------------------------------------------------------- state --

def test_recommended_selects_rec_options_and_keeps_profile():
    s = M.fresh()
    s["prof"]["firm"] = "Acme"
    s["notes"]["g1"] = "keep me"
    s["par"]["g1a.n"] = 4
    r = M.recommended(s)
    assert r["prof"]["firm"] == "Acme" and r["notes"] == {"g1": "keep me"} and r["par"] == {"g1a.n": 4}
    assert r["ans"]["g1"] == ["g1a"]                                   # single: first rec only
    assert r["ans"]["g3"] == ["g3a", "g3b", "g3c", "g3d", "g3e", "g3f", "g3g"]
    assert sum(M.counts(r).values()) == M.counts(r)["rec"]


def test_toggle_follows_single_and_multi_rules():
    s = M.fresh()
    M.toggle(s, "g1", "g1a")
    M.toggle(s, "g1", "g1b")
    assert s["ans"]["g1"] == ["g1b"]
    M.toggle(s, "g1", "g1b")
    assert s["ans"]["g1"] == []
    M.toggle(s, "g3", "g3a")
    M.toggle(s, "g3", "g3c")
    M.toggle(s, "g3", "g3a")
    assert s["ans"]["g3"] == ["g3c"]


def test_child_questions_count_only_while_parent_option_is_chosen():
    s = M.fresh()
    st_m = M.stage_by_id("m")
    assert "m1b1" not in [r.q["id"] for r in M.active(s, st_m)]
    s["ans"]["m1"] = ["m1b"]
    assert "m1b1" in [r.q["id"] for r in M.active(s, st_m)]
    s["ans"]["m1b1"] = ["m1b1c"]                       # a not-advised child answer
    assert M.counts(s)["no"] == 1 and M.counts(s)["cau"] == 1
    s["ans"]["m1"] = ["m1a"]                           # parent switched: the child answer drops out
    assert M.counts(s)["no"] == 0
    assert "m1b1" not in [r.q["id"] for r in M.undefined(s)]


def test_fill_uses_params_and_prints_numbers_like_javascript():
    o = next(o for _, o in M.all_options() if o["id"] == "m2a")
    s = M.fresh()
    assert M.fill(s, o) == ("Rolling 36-month information ratio vs. the style benchmark below -0.5, "
                            "confirmed for 2 consecutive quarters.")
    s["par"]["m2a.w"] = 60.0
    s["par"]["m2a.t"] = -0.25
    assert "Rolling 60-month" in M.fill(s, o) and "below -0.25" in M.fill(s, o)
    assert [M.fmt_value(v) for v in (3, 3.0, 0.8, "12, 36", None)] == ["3", "3", "0.8", "12, 36", ""]


def test_saved_json_round_trips_and_junk_is_refused():
    s = M.recommended(M.fresh())
    s["notes"]["x1"] = "Präferenz — notes survive"
    assert M.from_json(M.to_json(s)) == s
    with pytest.raises(ValueError):
        M.from_json("not json")
    with pytest.raises(ValueError):
        M.from_json('{"hello": 1}')
    loose = M.from_json('{"ans": {"g1": ["g1a"]}}')             # older / partial file
    assert loose["ans"] == {"g1": ["g1a"]} and loose["veh"] == ["Mutual funds", "ETFs"]


# --------------------------------------------------------------------- SOP --

def test_all_recommended_sop_has_nothing_undefined():
    s = M.recommended(M.fresh())
    doc = SOP.build(s)
    assert SOP.UNDEFINED not in doc.md and SOP.UNDEFINED not in doc.html
    assert doc.undefined == 0 and not M.undefined(s)
    assert not doc.deviations and "None. Every selected option" in doc.html
    assert not re.search(r"\{\w+\}", doc.md), "unfilled placeholder"


def test_empty_state_marks_every_top_level_clause_undefined():
    doc = SOP.build(M.fresh())
    top = sum(len(st["questions"]) for st in M.content()["stages"])
    assert doc.undefined == top == doc.md.count(SOP.UNDEFINED)


def _golden_states():
    s = M.fresh()
    s["prof"] = {"firm": "Test Team", "author": "A. Analyst", "approver": "Investment Committee",
                 "date": "2026-01-02", "version": "2.1", "models": "12", "data": "Morningstar Direct",
                 "system": "Orion"}
    s["veh"] = ["Mutual funds", "ETFs", "CITs"]
    s["sleeves"] = ["uslc", "em", "core"]
    s["notes"] = {"g1": "Rotation follows the IC calendar."}
    rec = M.recommended(s)
    m = M.fresh()
    m["prof"] = {"firm": "", "date": "2026-03-04", "version": "1.0", "approver": "CIO"}
    m["veh"], m["sleeves"] = [], []
    m["ans"] = {"g1": ["g1d"], "g2": ["g2a"], "g3": ["g3a", "g3c"], "m1": ["m1b"], "m1b1": ["m1b1c"],
                "m2": ["m2a", "m2g"], "a3": ["a3a"], "a4": ["a4a"], "s2": ["s2a"], "s2a1": ["m_ir", "m_ret"],
                "u1": ["u1d"], "x1": ["x1a"], "x1a1": ["w1", "w6"], "n1": ["L_q"], "nq": ["q1", "q11"],
                "m1b": ["ignored-stale"]}
    m["par"] = {"g2a.q": 5, "m2a.w": 60, "m2a.t": -0.25, "a3a.w": 10, "a3a.d": 7, "a4a.w": 2, "m_ir.w": 35,
                "q1.w": "24, 48", "w6.w": 7.5}
    m["notes"] = {"u1": "Small team; vendor peer groups only.", "m1b1": "Kept for continuity."}
    return rec, m


@pytest.mark.parametrize("name, which, rationale, playbook", [
    ("recommended.md", 0, True, True),
    ("mixed_rationale.md", 1, True, False),
    ("mixed_playbook.md", 1, False, True),
])
def test_markdown_matches_the_javascript_builder(name, which, rationale, playbook):
    state = _golden_states()[which]
    got = SOP.build(state, rationale=rationale, playbook=playbook).md
    assert got == (FIX / name).read_text(encoding="utf-8")


def test_deviations_and_calendar_follow_choices():
    _, m = _golden_states()
    doc = SOP.build(m)
    labels = [d.o["id"] for d in doc.deviations]
    assert labels == ["g1d", "m1b", "m1b1c", "m2g", "u1d", "m_ret", "q11"]
    assert "Justification: Small team; vendor peer groups only." in doc.md
    assert "| Week −10 | Send standard proposal form |" in doc.md
    assert "| Week −1 | Composite ranking" in doc.md            # max(wholesale − 1, 1) with wholesale = 2


def test_html_document_is_standalone_escaped_and_scriptless():
    s = M.recommended(M.fresh())
    s["prof"]["firm"] = "R&D <Team>"
    s["notes"]["g1"] = "<script>alert(1)</script>"
    page = SOP.document(SOP.build(s, generated="2026-12-18"), s["prof"]["firm"])
    assert page.startswith("<!DOCTYPE html>") and "<style>" in page and ".paper" in page
    assert "<script" not in page and "&lt;script&gt;" in page
    assert "R&amp;D &lt;Team&gt;" in page and "GENERATED</b> 2026-12-18" in page
    assert "http" not in page.split("<style>")[1].split("</style>")[0]      # no web fonts / imports
    assert SOP.filename(s, "md") == "R_D_Team_Manager_Selection_SOP.md"
    assert SOP.filename(M.fresh(), "html") == "firm_Manager_Selection_SOP.html"


# --------------------------------------------------------------------- viz --

def test_outline_tree_is_well_formed_and_truncates_with_tooltip():
    long = "A very long option label that cannot possibly fit inside a narrow side panel"
    svg = outline_tree([{"label": "Stage", "prefix": "00", "mark": "tick", "strong": True, "children": [
        {"label": "Question", "children": [
            {"label": long, "mark": "dot", "color": "currentColor"},
            {"label": "Other", "mark": "ring", "dim": True}]}]}], width=220)
    minidom.parseString(svg)
    assert "…" in svg and f"<title>{long}</title>" in svg
    assert not re.search(r"(?<![a-z])(nan|-?inf)(?![a-z])", svg.lower())
    minidom.parseString(outline_tree([]))


def _clean_svg(svg: str) -> None:
    minidom.parseString(svg)
    assert not re.search(r"(?<![a-z])(nan|-?inf)(?![a-z])", svg.lower())


@pytest.mark.parametrize("which", ["fresh", "recommended"])
def test_signature_visuals_are_well_formed(which):
    s = M.fresh() if which == "fresh" else M.recommended(M.fresh())
    for svg in (V.orbit_svg(s, False, None), V.orbit_svg(s, True, "m"), V.outline_svg(s, None),
                V.outline_svg(s, M.stage_by_id("s")), V.clock_svg(s), V.funnel_svg(s), V.strike_svg(s)):
        _clean_svg(svg)
    assert ">0%<" in V.orbit_svg(M.fresh(), False, None)
    assert ">100%<" in V.orbit_svg(M.recommended(M.fresh()), False, None)


def test_orbit_keeps_its_shape_between_path_and_all_branches():
    s = M.recommended(M.fresh())
    path, every = V.orbit_tree(s, False, "m"), V.orbit_tree(s, True, "m")
    assert [n["weight"] for n in path] == [n["weight"] for n in every]
    assert [q["weight"] for n in path for q in n["children"]] == \
           [q["weight"] for n in every for q in n["children"]]
    assert sum(1 for n in path if n.get("stroke")) == 1                 # current stage outlined
    leaves = lambda t: sum(len(q["children"]) for n in t for q in n["children"])   # noqa: E731
    assert leaves(every) > leaves(path)


def test_slot_plan_follows_the_allocation_choice():
    assert V.slot_plan(M.fresh()) == ["?"] * 10
    s = M.recommended(M.fresh())
    assert V.slot_plan(s) == ["A", "I", "P", "P", "C", "C", "C", "C", "C", "W"]
    s["par"].update({"s3a.p": 9, "s3a.w": 3})                          # clamped to 4 and 3
    assert V.slot_plan(s) == ["A", "I", "P", "P", "P", "P", "C", "W", "W", "W"]
    s["par"]["s3a.p"] = "abc"                                          # bad input falls back to default
    assert V.slot_plan(s).count("P") == 2
    M.toggle(s, "s3", "s3b")
    assert V.slot_plan(s) == ["A"] + ["C"] * 9


def test_clock_follows_calendar_weeks_and_widens_for_an_early_form():
    s = M.recommended(M.fresh())
    lo, hi, spans, points, legend = V.clock_parts(s)
    assert (lo, hi) == (-9, 4) and len(legend) == 7
    assert [p["week"] for p in points] == [-8, -6, -5, -4, 0]
    s["par"]["a3a.w"] = 11
    lo, _, spans, points, _ = V.clock_parts(s)
    assert lo == -12 and spans[0]["start"] == -11 and points[0]["week"] == -11
    _clean_svg(V.clock_svg(s))


def test_process_viz_handles_edge_inputs():
    _clean_svg(PV.orbit([], big="0%"))
    _clean_svg(PV.cycle_clock(-9, 4, [], []))
    _clean_svg(PV.funnel([], [], batches=1))
    _clean_svg(PV.paired_bars([("A", "a")], [{"label": "x", "values": [1.4], "color": "currentColor"}]))


# ----------------------------------------------------------------- the page --

SRC = "from zenith.process_architect import view\nview.render()\n"


def _app() -> AppTest:
    at = AppTest.from_string(SRC, default_timeout=120)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def test_page_smoke_choose_calibrate_generate():
    at = _app()
    md = " ".join(str(m.value) for m in at.markdown)
    assert "FIRM PROFILE" in md and "DECISION MAP" in md
    assert len(at.radio[0].options) == len(M.content()["stages"]) + 2

    at.radio[0].set_value("m").run()
    assert not at.exception, [e.value for e in at.exception]
    keys = {c.key for c in at.checkbox}
    assert "pa:o:m1b" in keys and "pa:o:m1b1a" not in keys          # child hidden until parent chosen
    at.checkbox(key="pa:o:m1b").check().run()
    assert "pa:o:m1b1a" in {c.key for c in at.checkbox}
    at.checkbox(key="pa:o:m1a").check().run()                         # single choice: m1b cleared
    assert at.session_state["pa_state"]["ans"]["m1"] == ["m1a"]
    assert at.checkbox(key="pa:o:m1b").value is False
    assert "pa:o:m1b1a" not in {c.key for c in at.checkbox}

    at.checkbox(key="pa:o:m2a").check().run()                          # params appear once chosen
    at.number_input(key="pa:p:m2a.w").set_value(48).run()
    assert at.session_state["pa_state"]["par"]["m2a.w"] == 48
    at.text_area(key="pa:n:m2").input("Escalate via the monthly risk call.").run()
    assert at.session_state["pa_state"]["notes"]["m2"] == "Escalate via the monthly risk call."

    at.radio[0].set_value("g").run()                                   # leave and come back: kept
    at.radio[0].set_value("m").run()
    assert at.checkbox(key="pa:o:m1a").value is True
    assert at.number_input(key="pa:p:m2a.w").value == 48

    at.radio[0].set_value("OUT").run()
    assert not at.exception, [e.value for e in at.exception]
    md = " ".join(str(m.value) for m in at.markdown)
    md += " ".join(h.proto.body for h in at.get("html"))              # the SOP preview
    assert "Rolling 48-month information ratio" in md and "Escalate via the monthly risk call." in md
    assert "GENERATE SOP" in md


def test_page_shows_fundlens_pointer_on_the_shortlist_stage():
    at = _app()
    at.radio[0].set_value("s").run()
    md = " ".join(str(m.value) for m in at.markdown)
    assert "IN ZENITH" in md and "FUNDLENS" in md and "common anchor" in md
