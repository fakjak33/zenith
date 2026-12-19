"""PROCESS ARCHITECT · Streamlit page: build the manager-selection SOP stage by stage.

Left: stage navigation. Centre: the open stage's questions as option cards (rating tag,
editable params once chosen, child questions only while their parent option is chosen,
a notes box). Right: the decision map. The last stage, GENERATE SOP, previews the SOP
and offers Markdown / HTML downloads.

The canonical choices live in ``st.session_state[STATE]`` in the HTML builder's SAVE JSON
shape (see model.py). Widgets are seeded from it and write back through callbacks, so
choices survive moving between stages (Streamlit drops the widget keys of a stage that
is not on screen). Offline: no network calls, nothing paid.
"""
from __future__ import annotations

import datetime as dt
import html
import re

import streamlit as st

from .. import ui_kit as uk
from ..config import THEME as T
from ..viz.tree import outline_tree
from . import model as M
from . import sop as SOPGEN

STATE = "pa_state"
CUR = "pa_cur"                    # canonical open stage ("P" = profile, stage id, "OUT")
W = "pa:"                         # prefix of every widget key on this page
RC = {"rec": T.teal, "ok": T.ice, "cau": T.amber, "no": T.coral}
RSHORT = {"rec": "REC", "ok": "OK", "cau": "CAUTION", "no": "NOT ADV."}
STATUS = {"": "○", "part": "◐", "done": "●"}

# Zenith-only pointers shown under a question (the standalone builder has no FUNDLENS).
ZENITH_NOTES = {
    "u2": "FUNDLENS → Rolling takes an uploaded index ETF as the benchmark, so the passive anchor can sit "
          "in every export and every chart.",
    "s4": "FUNDLENS → Rolling accepts several Morningstar Hypothetical exports in one upload. Put the same "
          "index ETF in each 10-fund batch and pick it as the benchmark: batches with a common anchor then "
          "compare like-for-like.",
}


# --------------------------------------------------------------------- state --
def _s() -> dict:
    if STATE not in st.session_state:
        st.session_state[STATE] = M.fresh()
    return st.session_state[STATE]


def _clear_widgets() -> None:
    for k in [k for k in st.session_state.keys() if isinstance(k, str) and k.startswith(W)]:
        del st.session_state[k]


def _replace(state: dict) -> None:
    st.session_state[STATE] = state
    _clear_widgets()


def _seed(key: str, value) -> None:
    if key not in st.session_state:
        st.session_state[key] = value


def _go(target: str) -> None:
    st.session_state[CUR] = target
    st.session_state[W + "stage"] = target


# ----------------------------------------------------------------- callbacks --
def _cb_option(qid: str, oid: str) -> None:
    s = _s()
    on = bool(st.session_state.get(f"{W}o:{oid}"))
    q = M.find_question(qid)
    cur = M.selected(s, q)
    if q["type"] == "single":
        new = [oid] if on else [x for x in cur if x != oid]
        for o in q["options"]:
            if o["id"] != oid and f"{W}o:{o['id']}" in st.session_state:
                st.session_state[f"{W}o:{o['id']}"] = False
    else:
        new = [x for x in cur if x != oid] + ([oid] if on else [])
    s["ans"][qid] = new


def _cb_param(oid: str, pid: str) -> None:
    _s()["par"][f"{oid}.{pid}"] = st.session_state[f"{W}p:{oid}.{pid}"]


def _cb_note(qid: str) -> None:
    v = st.session_state[f"{W}n:{qid}"]
    notes = _s()["notes"]
    if v:
        notes[qid] = v
    else:
        notes.pop(qid, None)


def _cb_prof(field: str) -> None:
    v = st.session_state[f"{W}f:{field}"]
    _s()["prof"][field] = v.isoformat() if isinstance(v, dt.date) else v


def _cb_list(field: str) -> None:
    _s()[field] = list(st.session_state[f"{W}{field}"] or [])


def _cb_stage() -> None:
    st.session_state[CUR] = st.session_state[W + "stage"]


def _cb_recommended() -> None:
    _replace(M.recommended(_s()))


def _cb_reset() -> None:
    _replace(M.fresh())
    _go("P")


def _cb_load() -> None:
    f = st.session_state.get("pa_upload")
    if f is None:
        return
    try:
        _replace(M.from_json(f.getvalue().decode("utf-8-sig")))
        st.session_state["pa_msg"] = ("ok", f"Loaded {f.name}.")
    except (ValueError, UnicodeDecodeError):
        st.session_state["pa_msg"] = ("err", f"{f.name} is not a saved Process Architect JSON.")


# -------------------------------------------------------------------- pieces --
_MD = re.compile(r"([\\`*_{}\[\]<>#+!|$~])")


def _md(text: str) -> str:
    """Plain text for a markdown-rendering widget label."""
    return _MD.sub(r"\\\1", str(text))


def _e(x) -> str:
    return html.escape(str(x))


def _css(state: dict, stage: dict | None) -> str:
    rules = [
        f".pa-tag{{font-size:.55rem;letter-spacing:.12em;padding:1px 5px;border:1px solid;white-space:nowrap;"
        f"display:inline-block;margin-top:.35rem}}",
        f".pa-d{{font-size:.7rem;color:{T.muted};margin:-.55rem 0 .15rem 1.75rem;line-height:1.45}}",
        f".pa-ev{{font-size:.62rem;color:{T.faint};margin:0 0 .1rem 1.75rem}}",
        f".pa-prompt{{font-size:.76rem;color:{T.muted};margin:-.3rem 0 .35rem 0}}",
        f".pa-why{{font-size:.7rem;color:{T.muted};border-left:2px solid {T.line};padding:2px 0 2px 10px;"
        f"margin:0 0 .7rem 0;line-height:1.5}}",
        f".pa-why b{{font-size:.56rem;letter-spacing:.16em;color:{T.faint};font-weight:600}}",
        f".pa-head{{display:flex;align-items:baseline;gap:.9rem;border-bottom:1px solid {T.line};"
        f"padding-bottom:.55rem;margin-bottom:.35rem}}",
        f".pa-head .n{{font-size:1.9rem;font-weight:600;color:{T.teal};line-height:1}}",
        f".pa-head .t{{font-size:1.05rem;letter-spacing:.04em}}",
        f".pa-head .w{{margin-left:auto;font-size:.6rem;letter-spacing:.16em;color:{T.muted}}}",
        f".pa-intro{{font-size:.78rem;color:{T.muted};max-width:60rem;margin:.5rem 0 1rem 0;line-height:1.6}}",
        f".pa-zn{{font-size:.7rem;color:{T.text};border:1px solid {T.line};border-left:2px solid {T.violet};"
        f"padding:.45rem .7rem;margin:.2rem 0 .6rem 0;line-height:1.5}}",
        f".pa-zn b{{color:{T.violet};font-size:.58rem;letter-spacing:.16em;font-weight:600}}",
        f".pa-leg{{display:flex;gap:.8rem;flex-wrap:wrap;font-size:.6rem;color:{T.muted};margin:.4rem 0}}",
        f".pa-how{{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:2px;margin:.2rem 0 1rem 0}}",
        f".pa-how div{{border:1px solid {T.line};background:{T.panel};padding:.6rem .75rem;font-size:.7rem;"
        f"color:{T.muted};line-height:1.5}}",
        f".pa-how b{{display:block;color:{T.text};font-size:.62rem;letter-spacing:.16em;margin-bottom:.2rem}}",
        f".pa-open{{font-size:.7rem;color:{T.muted};line-height:1.7}}",
        f".pa-open b{{color:{T.amber};font-weight:400}}",
        # stage list and decision map stay in view while the cards scroll
        'div[data-testid="stColumn"]:has(.st-key-pa_navbox),div[data-testid="stColumn"]:has(.st-key-pa_mapbox)'
        '{align-self:stretch}',
        'div[data-testid="stColumn"]:has(.st-key-pa_navbox)>div[data-testid="stVerticalBlock"],'
        'div[data-testid="stColumn"]:has(.st-key-pa_mapbox)>div[data-testid="stVerticalBlock"]{height:100%}',
        'div[data-testid="stLayoutWrapper"]:has(>.st-key-pa_navbox),'
        'div[data-testid="stLayoutWrapper"]:has(>.st-key-pa_mapbox){position:sticky;top:3.9rem;z-index:2}',
        ".st-key-pa_mapscroll{height:auto !important;max-height:calc(100vh - 21rem) !important}",
    ]
    if stage is not None:              # chosen cards take their rating's colour
        for r in M.active(state, stage):
            for o in M.chosen(state, r.q):
                c = RC[o["rating"]]
                rules.append(f".st-key-pa_c_{o['id']}{{border-color:{c} !important;"
                             f"background:{uk.rgba(c, 0.045)} !important}}")
    return "<style>" + "".join(rules) + "</style>"


def _tag(rating: str) -> str:
    c = RC[rating]
    return f'<div style="text-align:right"><span class="pa-tag" style="color:{c}">{_e(M.content()["ratings"][rating])}</span></div>'


def _param_widget(o: dict, p: dict, state: dict) -> None:
    key = f"{W}p:{o['id']}.{p['id']}"
    v = M.param_value(state, o, p)
    label = p["label"] + (f" ({p['unit']})" if p.get("unit") else "")
    if p.get("type") == "text":
        _seed(key, M.fmt_value(v))
        st.text_input(label, key=key, on_change=_cb_param, args=(o["id"], p["id"]))
        return
    is_int = isinstance(p["default"], int) and not isinstance(p["default"], bool)
    try:
        v = int(v) if is_int else float(v)
    except (TypeError, ValueError):
        v = p["default"]
    _seed(key, v)
    if is_int:
        st.number_input(label, key=key, step=1, on_change=_cb_param, args=(o["id"], p["id"]))
    else:
        st.number_input(label, key=key, step=0.05, format="%.2f", on_change=_cb_param, args=(o["id"], p["id"]))


def _option_card(q: dict, o: dict, state: dict) -> None:
    on = o["id"] in M.selected(state, q)
    key = f"{W}o:{o['id']}"
    _seed(key, on)
    with st.container(border=True, key=f"pa_c_{o['id']}"):
        a, b = st.columns([4.2, 1.5], vertical_alignment="top")
        a.checkbox(_md(o["label"]), key=key, on_change=_cb_option, args=(q["id"], o["id"]))
        b.markdown(_tag(o["rating"]), unsafe_allow_html=True)
        extra = ""
        if o.get("desc"):
            extra += f'<div class="pa-d">{_e(o["desc"])}</div>'
        if o.get("evidence"):
            extra += f'<div class="pa-ev">↳ {_e(o["evidence"])}</div>'
        if extra:
            st.markdown(extra, unsafe_allow_html=True)
        if on and o.get("params"):
            cols = st.columns(min(3, len(o["params"])))
            for k, p in enumerate(o["params"]):
                with cols[k % len(cols)]:
                    _param_widget(o, p, state)


def _question(q: dict, state: dict, depth: int = 0) -> None:
    kind = "CHOOSE ONE" if q["type"] == "single" else "SELECT ALL THAT APPLY"
    accent = T.teal if depth == 0 else T.cyan
    with st.container(border=True, key=f"pa_q_{q['id']}"):
        st.markdown(uk.title(f"{q['id'].upper()}  ·  {q['title']}", accent, kind), unsafe_allow_html=True)
        head = ""
        if q.get("prompt"):
            head += f'<div class="pa-prompt">{_e(q["prompt"])}</div>'
        if q.get("why"):
            head += f'<div class="pa-why"><b>WHY IT MATTERS ·</b> {_e(q["why"])}</div>'
        st.markdown(head, unsafe_allow_html=True)
        if q["id"] in ZENITH_NOTES:
            _zenith_note(q["id"])
        opts = q["options"]
        for i in range(0, len(opts), 2):
            cols = st.columns(2)
            for col, o in zip(cols, opts[i:i + 2]):
                with col:
                    _option_card(q, o, state)
        for o in M.chosen(state, q):          # child questions: only while their parent option is chosen
            for ch in o.get("children") or []:
                pad, body = st.columns([0.025, 0.975])
                pad.markdown(f'<div style="border-left:1px solid {T.line};height:3rem;margin-left:40%"></div>',
                             unsafe_allow_html=True)
                with body:
                    _question(ch, state, depth + 1)
        nkey = f"{W}n:{q['id']}"
        _seed(nkey, state["notes"].get(q["id"], ""))
        st.text_area("Notes", key=nkey, on_change=_cb_note, args=(q["id"],), height=68,
                     label_visibility="collapsed",
                     placeholder="Notes / firm-specific detail (included in the SOP)…")


def _zenith_note(qid: str) -> None:
    st.markdown(f'<div class="pa-zn"><b>IN ZENITH ·</b> {_e(ZENITH_NOTES[qid])}</div>', unsafe_allow_html=True)
    from .. import nav
    if "fundlens" in nav.PAGES:
        st.page_link(nav.PAGES["fundlens"], label="Open FUNDLENS", icon=":material/insights:")


def _stage_label(sid: str, state: dict) -> str:
    if sid == "P":
        return f"{'●' if state['prof'].get('firm') else '○'}  ··  Firm profile"
    if sid == "OUT":
        return "→  ··  GENERATE SOP"
    st_ = M.stage_by_id(sid)
    return f"{STATUS[M.stage_status(state, st_)]}  {st_['num']}  {st_['title'].split(':')[0]}"


def _nav(state: dict) -> None:
    ids = ["P"] + [s["id"] for s in M.content()["stages"]] + ["OUT"]
    cur = st.session_state.get(CUR, "P")
    _seed(W + "stage", cur if cur in ids else "P")
    with st.container(border=True, key="pa_navbox"):
        st.markdown(uk.title("STAGES", T.teal, "TIME ORDER"), unsafe_allow_html=True)
        st.radio("Stage", ids, key=W + "stage", format_func=lambda s: _stage_label(s, state),
                 on_change=_cb_stage, label_visibility="collapsed")
        st.caption("○ open · ◐ partly answered · ● complete")


def _toolbar(state: dict) -> None:
    c = st.columns([1.3, 0.8, 1.0, 1.0, 3.0])
    with c[0].popover("LOAD RECOMMENDED", width="stretch"):
        st.markdown("Select every recommended option? Parameters, notes and the firm profile are kept.")
        st.button("Load recommended", key="pa_btn_rec", on_click=_cb_recommended, type="primary")
    with c[1].popover("RESET", width="stretch"):
        st.markdown("Clear all selections, parameters, notes and the profile?")
        st.button("Clear everything", key="pa_btn_reset", on_click=_cb_reset)
    c[2].download_button("SAVE JSON", M.to_json(state), file_name=SOPGEN.filename(state, "json")
                         .replace("_SOP.json", "_SOP_choices.json"), mime="application/json",
                         width="stretch", key="pa_dl_json")
    with c[3].popover("LOAD JSON", width="stretch"):
        st.file_uploader("A file saved here or in the standalone builder", type=["json"], key="pa_upload",
                         on_change=_cb_load)
    msg = st.session_state.pop("pa_msg", None)
    if msg:
        (c[4].success if msg[0] == "ok" else c[4].error)(msg[1])


def _profile(state: dict) -> None:
    c = M.content()
    st.markdown('<div class="pa-head"><span class="n">··</span><span class="t">FIRM PROFILE</span>'
                '<span class="w">SETUP</span></div>', unsafe_allow_html=True)
    st.markdown('<div class="pa-intro">Build a standard operating procedure for manager selection by working '
                'through ten stages in time order. Each step shows every institutionally sound option, rated '
                'against the evidence. Your choices, parameters and notes become an SOP you can download as '
                'Markdown or print from HTML. Choices live in this browser session only: SAVE JSON keeps them, '
                'and the file also opens in the standalone builder (docs/allocator-process/decision_tree.html).'
                '</div><div class="pa-how"><div><b>1 · CHOOSE</b>Pick options at each step. Some choices open '
                'sub-branches, for example which lenses apply and the techniques inside each.</div><div><b>2 · '
                'CALIBRATE</b>Chosen options show editable thresholds (track record, IR trigger, weights). '
                'Defaults are common institutional starting points.</div><div><b>3 · GENERATE</b>The SOP records '
                'your choices, the rationale for each, and a deviations section for any CAUTION or NOT ADVISED '
                'choice.</div></div>', unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown(uk.title("PROFILE", T.teal, "PRINTED ON THE SOP"), unsafe_allow_html=True)
        cols = st.columns(3)
        for k, f in enumerate(c["profile_fields"]):
            key = f"{W}f:{f['id']}"
            with cols[k % 3]:
                if f["type"] == "date":
                    try:
                        d = dt.date.fromisoformat(state["prof"].get(f["id"]) or "")
                    except ValueError:
                        d = dt.date.today()
                    _seed(key, d)
                    st.date_input(f["label"], key=key, on_change=_cb_prof, args=(f["id"],))
                else:
                    _seed(key, state["prof"].get(f["id"], ""))
                    st.text_input(f["label"], key=key, placeholder=f.get("placeholder", ""),
                                  on_change=_cb_prof, args=(f["id"],))
    with st.container(border=True):
        st.markdown(uk.title("SCOPE", T.amber, "VEHICLES · SLEEVES"), unsafe_allow_html=True)
        _seed(W + "veh", [v for v in state["veh"] if v in c["vehicles"]])
        st.pills("Vehicles in scope", c["vehicles"], selection_mode="multi", key=W + "veh",
                 on_change=_cb_list, args=("veh",))
        names = {s["id"]: s["name"] for s in c["sleeves"]}
        _seed(W + "sleeves", [x for x in state["sleeves"] if x in names])
        st.pills("Sleeves in your models · each chosen sleeve gets a playbook row in the SOP", list(names),
                 selection_mode="multi", format_func=names.get, key=W + "sleeves",
                 on_change=_cb_list, args=("sleeves",))
    st.button("00 Governance foundation →", key="pa_next_P", on_click=_go, args=("g",), type="primary")


def _stage(stage: dict, state: dict) -> None:
    stages = M.content()["stages"]
    i = next(k for k, s in enumerate(stages) if s["id"] == stage["id"])
    st.markdown(f'<div class="pa-head"><span class="n">{_e(stage["num"])}</span><span class="t">'
                f'{_e(stage["title"].upper())}</span><span class="w">{_e(stage["when"])}</span></div>'
                f'<div class="pa-intro">{_e(stage["intro"])}</div>', unsafe_allow_html=True)
    for q in stage["questions"]:
        _question(q, state)
    a, _, b = st.columns([1, 1, 1])
    prev = stages[i - 1] if i > 0 else None
    a.button(f"← {prev['num']} {prev['title'].split(':')[0]}" if prev else "← Firm profile",
             key=f"pa_prev_{stage['id']}", on_click=_go, args=(prev["id"] if prev else "P",),
             width="stretch")
    nxt = stages[i + 1] if i + 1 < len(stages) else None
    b.button(f"{nxt['num']} {nxt['title'].split(':')[0]} →" if nxt else "GENERATE SOP →",
             key=f"pa_next_{stage['id']}", on_click=_go, args=(nxt["id"] if nxt else "OUT",),
             type="primary", width="stretch")


def _output(state: dict) -> None:
    st.markdown('<div class="pa-head"><span class="n">→</span><span class="t">GENERATE SOP</span>'
                '<span class="w">OUTPUT</span></div>', unsafe_allow_html=True)
    o1, o2, _ = st.columns([1, 1, 2])
    rat = o1.toggle("Include rationale", value=True, key="pa_opt_rat")
    play = o2.toggle("Sleeve playbook", value=True, key="pa_opt_play")
    doc = SOPGEN.build(state, rationale=rat, playbook=play)
    cnt = M.counts(state)
    st.markdown(uk.kpis([
        {"label": "Open clauses", "value": doc.undefined, "sub": "print 'Not yet defined'",
         "color": T.amber if doc.undefined else T.teal},
        {"label": "Deviations", "value": len(doc.deviations), "sub": "caution / not advised",
         "color": T.coral if doc.deviations else T.teal},
        {"label": "Recommended", "value": cnt["rec"], "sub": "options chosen", "color": T.teal},
        {"label": "Acceptable", "value": cnt["ok"], "sub": "options chosen", "color": T.ice},
    ]), unsafe_allow_html=True)
    if doc.undefined:
        open_ = M.undefined(state)
        by_stage: dict[str, int] = {}
        for r in open_:
            by_stage[r.stage["num"]] = by_stage.get(r.stage["num"], 0) + 1
        st.markdown('<div class="pa-open">Still open by stage: ' + " &nbsp;·&nbsp; ".join(
            f"<b>{_e(k)}</b> {v}" for k, v in by_stage.items()) + "</div>", unsafe_allow_html=True)
        with st.expander(f"Open clauses ({len(open_)})"):
            st.markdown("\n".join(f"- **{r.stage['num']}** · {_md(r.q['title'])}" for r in open_))
    firm = state["prof"].get("firm", "")
    d1, d2, _ = st.columns([1, 1, 2])
    d1.download_button("DOWNLOAD .MD", doc.md, file_name=SOPGEN.filename(state, "md"), mime="text/markdown",
                       width="stretch", key="pa_dl_md", type="primary")
    d2.download_button("DOWNLOAD .HTML", SOPGEN.document(doc, firm), file_name=SOPGEN.filename(state, "html"),
                       mime="text/html", width="stretch", key="pa_dl_html")
    st.caption("The .html file is a printable page: open it and use Print → Save as PDF.")
    with st.container(border=True, height=760):
        st.markdown(uk.title("PREVIEW", T.teal, "MARKDOWN"), unsafe_allow_html=True)
        # headings two levels down so the preview reads at panel scale; $ is not maths here
        st.markdown(re.sub(r"^(#{1,2}) ", lambda m: "#" * (len(m.group(1)) + 2) + " ", doc.md, flags=re.M)
                    .replace("$", "\\$"))


def _tree_nodes(state: dict, all_branches: bool, cur: str) -> list[dict]:
    def q_node(q: dict) -> dict:
        sel = set(M.selected(state, q))
        shown = [o for o in q["options"] if all_branches or o["id"] in sel]
        kids = []
        for o in shown:
            on = o["id"] in sel
            kids.append({"label": o["label"], "mark": "dot" if on else "ring", "color": RC[o["rating"]],
                         "dim": not on, "tip": f"{o['label']} · {M.content()['ratings'][o['rating']]}",
                         "children": [q_node(ch) for ch in (o.get("children") or [])] if on else []})
        if not kids:
            kids = [{"label": "— unanswered", "dim": True}]
        return {"label": q["title"], "children": kids}
    return [{"label": s["title"].split(":")[0], "prefix": s["num"], "mark": "tick", "strong": True,
             "color": T.amber if s["id"] == cur else T.teal,
             "children": [q_node(q) for q in s["questions"]]} for s in M.content()["stages"]]


def _map(state: dict, cur: str) -> None:
    with st.container(border=True, key="pa_mapbox"):
        st.markdown(uk.title("DECISION MAP", T.teal), unsafe_allow_html=True)
        cnt = M.counts(state)
        st.markdown(uk.kpis([{"label": RSHORT[k], "value": cnt[k], "color": RC[k]} for k in M.RATINGS]),
                    unsafe_allow_html=True)
        _seed(W + "map", "MY PATH")
        mode = st.segmented_control("Map", ["MY PATH", "ALL BRANCHES"], key=W + "map",
                                    label_visibility="collapsed") or "MY PATH"
        with st.container(height=640, border=False, key="pa_mapscroll"):
            st.markdown(outline_tree(_tree_nodes(state, mode == "ALL BRANCHES", cur), width=330),
                        unsafe_allow_html=True)
        st.markdown('<div class="pa-leg">' + "".join(
            f'<span style="color:{RC[k]}">● {_e(M.content()["ratings"][k].lower())}</span>' for k in M.RATINGS)
            + "</div>", unsafe_allow_html=True)


# ---------------------------------------------------------------------- page --
def render() -> None:
    state = _s()
    cur = st.session_state.get(CUR, "P")
    stage = M.stage_by_id(cur)
    st.markdown(_css(state, stage), unsafe_allow_html=True)
    _toolbar(state)
    left, main, right = st.columns([1.05, 3.2, 1.55], gap="medium")
    with left:
        _nav(state)
    with main:
        if stage is not None:
            _stage(stage, state)
        elif cur == "OUT":
            _output(state)
        else:
            _profile(state)
    with right:
        _map(state, cur)
    if st.session_state.get("pa_last_cur", cur) != cur:      # new stage: start it at the top
        st.html(f'<script data-stage="{_e(cur)}">(document.querySelector(\'[data-testid="stMain"]\')'
                f"||document.scrollingElement).scrollTo({{top:0}});</script>", unsafe_allow_javascript=True)
    st.session_state["pa_last_cur"] = cur
