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
from . import model as M
from . import sop as SOPGEN
from . import visuals as V

STATE = "pa_state"
CUR = "pa_cur"                    # canonical open stage ("P" = profile, stage id, "OUT")
W = "pa:"                         # prefix of every widget key on this page
RC = {"rec": T.teal, "ok": T.ice, "cau": T.amber, "no": T.coral}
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
        ".st-key-pa_mapscroll{height:auto !important;max-height:max(9rem, calc(100vh - 43rem)) !important}",
        # cards: quiet until chosen; chips stay small mono outlines
        f'div[class*="st-key-pa_c_"] .pa-tag{{opacity:.55}}',
        f'div[class*="st-key-pa_c_"] [data-testid="stCheckbox"] p{{font-size:.8rem;font-weight:600;'
        f'letter-spacing:.01em;line-height:1.4}}',
        f".pa-cap{{font-size:.62rem;color:{T.faint};line-height:1.55;margin:.35rem 0 0 0}}",
        f".pa-cap b{{color:{T.muted};font-weight:400}}",
        f".pa-chips{{display:flex;flex-wrap:wrap;gap:.35rem 1rem;margin:.45rem 0 .1rem 0}}",
        f".pa-chip{{display:inline-flex;gap:.4rem;align-items:center;font-size:.6rem;letter-spacing:.12em;"
        f"color:{T.muted};text-transform:uppercase}}",
        f".pa-chip i{{width:.6rem;height:.6rem;display:block;border:1px solid}}",
        f".pa-cal{{display:grid;grid-template-columns:.55rem 5.2rem 1fr;gap:.42rem .6rem;font-size:.66rem;"
        f"color:{T.muted};align-items:center;margin-top:.4rem}}",
        f".pa-cal i{{width:.55rem;height:.55rem;display:block}}",
        f".pa-cal b{{color:{T.text};font-weight:400;white-space:nowrap}}",
        f".pa-sub{{font-size:.6rem;letter-spacing:.18em;color:{T.faint};margin:.1rem 0 .2rem 0}}",
    ]
    if stage is not None:              # chosen cards take their rating's colour
        for r in M.active(state, stage):
            for o in M.chosen(state, r.q):
                c = RC[o["rating"]]
                rules.append(f".st-key-pa_c_{o['id']}{{border-color:{c} !important;"
                             f"background:{uk.rgba(c, 0.045)} !important;box-shadow:inset 2px 0 0 {c}}}"
                             f".st-key-pa_c_{o['id']} .pa-tag{{opacity:1}}")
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
    _signature(stage["id"], state)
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


def _chips(items: list[tuple[str, str]]) -> str:
    return '<div class="pa-chips">' + "".join(
        f'<span class="pa-chip"><i style="border-color:{c};background:{uk.rgba(c, 0.25)}"></i>{_e(t)}</span>'
        for c, t in items) + "</div>"


def _calendar_panel(state: dict, tag: str = "LIVE FROM YOUR WEEKS") -> None:
    with st.container(border=True, key="pa_sig_clock"):
        st.markdown(uk.title("REVIEW CYCLE", T.amber, tag), unsafe_allow_html=True)
        a, b = st.columns([1.05, 1], vertical_alignment="center")
        a.markdown(V.clock_svg(state), unsafe_allow_html=True)
        legend = V.clock_parts(state)[4]
        b.markdown('<div class="pa-cal">' + "".join(
            f'<i style="background:{c}"></i><b>WK {_e(w)}</b><span>{_e(t)}</span>' for c, w, t in legend)
            + '</div><div class="pa-cap">Weeks count back from the decision meeting (week 0). The proposal '
              'form, deadline and wholesale-day weeks follow your choices in stage 02. Monitoring runs '
              'continuously; the policy review and decision audit are annual.</div>', unsafe_allow_html=True)


def _signature(sid: str, state: dict) -> None:
    """One signature visual for the stages where a picture carries the argument."""
    if sid == "m":
        sim = M.content()["evidence"]["strike_simulation"]
        with st.container(border=True, key="pa_sig_strike"):
            st.markdown(uk.title("WHY STRIKES ARE A FLAG, NOT AN EXIT", T.coral, "FIRED WITHIN 5 YRS"),
                        unsafe_allow_html=True)
            st.markdown(V.strike_svg(state), unsafe_allow_html=True)
            st.markdown(_chips([(T.coral, sim["tests"][0]["label"]), (T.teal, sim["tests"][1]["label"])])
                        + f'<div class="pa-cap">The 3-strike rule removes a strong manager (IR +0.5) more than '
                          f'half the time and barely separates skill from luck. The rolling-IR test flags 8% of '
                          f'skilled managers but half of the negative-skill ones. <b>{_e(sim["note"])}</b></div>',
                        unsafe_allow_html=True)
    elif sid == "a":
        _calendar_panel(state)
    elif sid == "s":
        with st.container(border=True, key="pa_sig_funnel"):
            st.markdown(uk.title("THE FUNNEL", T.violet, "UNIVERSE → 10 SLOTS"), unsafe_allow_html=True)
            st.markdown(V.funnel_svg(state), unsafe_allow_html=True)
            plan = V.slot_plan(state)
            codes = [c for c in V.SLOT_NAMES if c in plan]
            st.markdown(_chips([(V.SLOT_COLORS[c], f"{c} · {V.SLOT_NAMES[c]} ×{plan.count(c)}") for c in codes])
                        + '<div class="pa-cap">Bands and slots redraw as you choose the universe (stage 03), '
                          'screens, ranking and slot plan below. With batches on, every export carries the '
                          'same anchor in slot 1, so results compare across batches.</div>',
                        unsafe_allow_html=True)


def _sop_css() -> str:
    """The SOP preview in the app's own type: tokens only (the download keeps white paper)."""
    return (f"<style>.pa-sop{{font-family:{T.font_body};color:{T.text};font-size:.78rem;line-height:1.65;"
            f"padding:.4rem .9rem 1rem .9rem}}"
            f".pa-sop h1{{font-size:1.35rem;font-weight:300;letter-spacing:.06em;line-height:1.3;margin:.2rem 0 .4rem 0}}"
            f".pa-sop h2{{font-size:.74rem;font-weight:600;letter-spacing:.18em;text-transform:uppercase;"
            f"margin:1.6rem 0 .6rem 0;padding:0 0 .35rem .6rem;border-bottom:1px solid {T.line};"
            f"border-left:2px solid {T.teal}}}"
            f".pa-sop h2 .when-h{{color:{T.faint};font-weight:400;letter-spacing:.1em}}"
            f".pa-sop .meta{{font-size:.62rem;letter-spacing:.12em;color:{T.muted};border-top:1px solid {T.line};"
            f"border-bottom:1px solid {T.line};padding:.45rem 0;margin:.4rem 0 1rem 0;line-height:1.9}}"
            f".pa-sop .meta b{{color:{T.faint};font-weight:400}}"
            f".pa-sop .cl{{margin:0 0 .6rem 0}}.pa-sop .cl .h{{color:{T.teal};font-weight:600}}"
            f".pa-sop .sub{{margin-left:1.4rem}}.pa-sop .undef{{color:{T.amber}}}"
            f".pa-sop .rat{{font-size:.68rem;color:{T.muted};border-left:1px solid {T.line};padding-left:.6rem;"
            f"margin:.1rem 0 .7rem 0}}"
            f".pa-sop ul{{margin:.25rem 0 .4rem 0;padding-left:1.1rem}}.pa-sop li::marker{{color:{T.faint}}}"
            f".pa-sop table{{width:100%;border-collapse:collapse;font-size:.68rem;margin:.3rem 0 .8rem 0}}"
            f".pa-sop th{{font-size:.58rem;letter-spacing:.14em;color:{T.muted};text-align:left;font-weight:400;"
            f"border-bottom:1px solid {T.faint};padding:.3rem .4rem;text-transform:uppercase}}"
            f".pa-sop td{{border-bottom:1px solid {T.line};padding:.3rem .4rem;vertical-align:top}}"
            f".pa-sop td.when{{white-space:nowrap;color:{T.amber}}}"
            f".pa-sop .dev{{border-left:2px solid {T.amber};background:{uk.rgba(T.amber, 0.06)};"
            f"padding:.4rem .7rem;margin:.35rem 0}}"
            f".pa-sop .sig{{display:grid;grid-template-columns:1fr 1fr 1fr;gap:1.4rem;margin-top:1.6rem;"
            f"font-size:.6rem;letter-spacing:.14em;color:{T.faint}}}"
            f".pa-sop .sig div{{border-top:1px solid {T.muted};padding-top:.3rem}}"
            f".pa-sop .small,.pa-sop .disc{{font-size:.62rem;color:{T.faint}}}</style>")


def _output(state: dict) -> None:
    st.markdown('<div class="pa-head"><span class="n">→</span><span class="t">GENERATE SOP</span>'
                '<span class="w">OUTPUT</span></div>', unsafe_allow_html=True)
    o1, o2, _ = st.columns([1, 1, 2])
    rat = o1.toggle("Include rationale", value=True, key="pa_opt_rat")
    play = o2.toggle("Sleeve playbook", value=True, key="pa_opt_play")
    doc = SOPGEN.build(state, rationale=rat, playbook=play)
    f1, f2 = st.columns([1, 1.35], gap="small")
    with f1, st.container(border=True, key="pa_sig_print"):
        st.markdown(uk.title("PROCESS FINGERPRINT", T.teal, "YOUR PATH"), unsafe_allow_html=True)
        st.markdown(V.orbit_svg(state, False, None, size=420), unsafe_allow_html=True)
        st.markdown('<div class="pa-cap">Inner ring: stages 00–09 (teal = complete, amber = partly answered). '
                    'Middle: questions. Outer: your choices, coloured by rating.</div>', unsafe_allow_html=True)
    with f2:
        _calendar_panel(state, "OPERATING CALENDAR")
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
    with st.container(border=True, height=820):
        st.markdown(uk.title("PREVIEW", T.teal, "AS IT WILL READ"), unsafe_allow_html=True)
        st.html(_sop_css() + f'<div class="pa-sop">{doc.html}</div>')


def _map(state: dict, cur: str) -> None:
    stage = M.stage_by_id(cur)
    with st.container(border=True, key="pa_mapbox"):
        st.markdown(uk.title("DECISION MAP", T.teal, "LIVE"), unsafe_allow_html=True)
        _seed(W + "map", "MY PATH")
        mode = st.segmented_control("Map", ["MY PATH", "ALL"], key=W + "map",
                                    label_visibility="collapsed") or "MY PATH"
        st.markdown(V.orbit_svg(state, mode == "ALL", cur, size=400), unsafe_allow_html=True)
        st.markdown(_chips([(RC[k], M.content()["ratings"][k].lower()) for k in M.RATINGS]),
                    unsafe_allow_html=True)
        st.markdown(f'<div class="pa-sub">{"STAGE " + _e(stage["num"]) + " · YOUR PATH" if stage else "ALL STAGES · YOUR PATH"}</div>',
                    unsafe_allow_html=True)
        with st.container(height=640, border=False, key="pa_mapscroll"):
            st.markdown(V.outline_svg(state, stage, width=330), unsafe_allow_html=True)


def _health(state: dict) -> None:
    """Process-health strip: rating mix, stages complete, open clauses."""
    cnt = M.counts(state)
    stages = M.content()["stages"]
    done = sum(1 for s_ in stages if M.stage_status(state, s_) == "done")
    open_ = len(M.undefined(state))
    st.markdown(uk.kpis(
        [{"label": "Recommended", "value": cnt["rec"], "sub": "choices", "color": T.teal},
         {"label": "Acceptable", "value": cnt["ok"], "sub": "choices", "color": T.ice},
         {"label": "Caution", "value": cnt["cau"], "sub": "need a justification", "color": T.amber},
         {"label": "Not advised", "value": cnt["no"], "sub": "need a justification", "color": T.coral},
         {"label": "Stages complete", "value": f"{done}/{len(stages)}", "sub": "every visible question answered",
          "color": T.text},
         {"label": "Open clauses", "value": open_, "sub": "print 'Not yet defined'",
          "color": T.amber if open_ else T.teal}]), unsafe_allow_html=True)
    st.markdown('<div style="height:.6rem"></div>', unsafe_allow_html=True)


# ---------------------------------------------------------------------- page --
def render() -> None:
    state = _s()
    cur = st.session_state.get(CUR, "P")
    stage = M.stage_by_id(cur)
    st.markdown(_css(state, stage), unsafe_allow_html=True)
    _toolbar(state)
    _health(state)
    if cur == "OUT":        # the fingerprint replaces the map: give the output the full width
        left, main = st.columns([0.95, 4.65], gap="medium")
        right = None
    else:
        left, main, right = st.columns([0.95, 2.95, 1.7], gap="medium")
    with left:
        _nav(state)
    with main:
        if stage is not None:
            _stage(stage, state)
        elif cur == "OUT":
            _output(state)
        else:
            _profile(state)
    if right is not None:
        with right:
            _map(state, cur)
    if st.session_state.get("pa_last_cur", cur) != cur:      # new stage: start it at the top
        st.html(f'<script data-stage="{_e(cur)}">(document.querySelector(\'[data-testid="stMain"]\')'
                f"||document.scrollingElement).scrollTo({{top:0}});</script>", unsafe_allow_javascript=True)
    st.session_state["pa_last_cur"] = cur
