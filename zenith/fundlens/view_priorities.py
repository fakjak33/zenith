"""FUNDLENS · Priorities tab.

The metric picker keeps its own state (one multiselect per pillar + a weights dict) and runs
inside a fragment, so ticking metrics is instant: it never collapses a menu, never re-scores
the whole list and never jumps to another tab. Scoring picks the new selection up the next
time Results / Data check / Export is opened.
"""
from __future__ import annotations

import copy
import hashlib
import re

import pandas as pd
import streamlit as st

from .dictionary import SCORING_HORIZONS
from .profile import PROFILE_DIR, to_yaml
from .view_shortlists import for_export

# Optional metrics offered per pillar (scored only if present in the data).
CANDIDATES = {
    "returns": ["nav_ret", "yield_12m"],
    "risk_adjusted": ["sharpe", "sortino", "capture_spread", "alpha", "info_ratio", "treynor", "best_fit_alpha"],
    "downside": ["down_capture", "std_dev", "bear_market_pct", "worst_year_5y", "worst_3m_eligible", "kurtosis", "skew"],
    "consistency": ["batting_avg", "top_half_pct"],
    "cost": ["net_er", "aum", "avg_daily_vol", "abs_prem_disc", "turnover", "index_te", "manager_tenure", "star_rating"],
    "fit": ["beta", "r_squared", "te_ratio", "corr_est"],
    "income": ["sec_yield", "yield_12m"],
    "rate_credit": ["eff_duration", "credit_score", "below_ig_pct", "avg_maturity"],
    "stewardship": ["med_mgr_ir_rk", "med_success_rk", "med_mgr_exp_rk", "med_brand_retention_rk", "med_brand_tenure_rk",
                    "med_parent_success", "med_obsolete", "med_fee_rank", "med_pas_te_rk", "med_ap_ir_rk",
                    "med_mgr_ownership", "med_brand_ir_rk", "med_proc_ir_rk", "med_fee_rk"],
}
_ALL_CANDIDATES = {x for v in CANDIDATES.values() for x in v}


# --------------------------------------------------------------------------- metric-selection state
def ms_key(k: str, pk: str) -> str:
    return f"{k}:ms:{pk}"


def _w_key(k: str) -> str:
    return f"{k}:weights"


def _gen_key(k: str) -> str:
    return f"{k}:wgen"


def init_state(k: str, base: dict) -> None:
    """Seed the picker from the base profile once per profile (``k`` changes with the profile)."""
    for pk, p in base["pillars"].items():
        if ms_key(k, pk) not in st.session_state:
            st.session_state[ms_key(k, pk)] = list(p["metrics"])
    if _w_key(k) not in st.session_state:
        st.session_state[_w_key(k)] = _base_weights(base)
        st.session_state[_gen_key(k)] = 0


def _base_weights(base: dict) -> dict[str, float]:
    return {f"{pk}|{m}": float(w) for pk, p in base["pillars"].items() for m, w in p["metrics"].items()}


def selected_metrics(k: str, base: dict) -> dict[str, dict[str, float]]:
    """{pillar: {metric_id: weight}} as currently picked (what the scorer receives)."""
    w = st.session_state.get(_w_key(k), {})
    return {pk: {m: float(w.get(f"{pk}|{m}", 1.0)) for m in st.session_state.get(ms_key(k, pk), [])}
            for pk in base["pillars"]}


def metric_options(pk: str, base: dict, d, available) -> list[str]:
    """Profile metrics, then this pillar's usual candidates, then any other directional metric in the data."""
    prof_m = list(base["pillars"][pk]["metrics"])
    others = sorted((m.id for m in d.metrics if m.kind == "directional" and m.id not in _ALL_CANDIDATES
                     and m.id not in prof_m and available(m.id)), key=lambda x: d.by_id[x].label.lower())
    return list(dict.fromkeys(prof_m + CANDIDATES.get(pk, []) + others))


def _usual_available(pk: str, base: dict, available) -> list[str]:
    return [m for m in dict.fromkeys(list(base["pillars"][pk]["metrics"]) + CANDIDATES.get(pk, [])) if available(m)]


# callbacks (run before the next render, so they may set widget keys)
def _cb_set(k: str, pk: str, ids: list[str]) -> None:
    st.session_state[ms_key(k, pk)] = list(ids)


def _cb_bulk(k: str, base: dict, mode: str, available) -> None:
    for pk, p in base["pillars"].items():
        ids = [] if mode == "clear" else list(p["metrics"]) if mode == "reset" else _usual_available(pk, base, available)
        st.session_state[ms_key(k, pk)] = ids
    if mode == "reset":
        st.session_state[_w_key(k)] = _base_weights(base)
        st.session_state[_gen_key(k)] = st.session_state.get(_gen_key(k), 0) + 1


# --------------------------------------------------------------------------- picker (fragment)
@st.fragment
def metric_picker(k: str, base: dict, d, available) -> None:
    label = lambda m: d.by_id[m].label if m in d.by_id else m
    fmt = lambda m: label(m) if available(m) else f"{label(m)}  · not in data"

    sel = selected_metrics(k, base)
    n_sel = sum(len(v) for v in sel.values())
    n_avail = sum(1 for v in sel.values() for m in v if available(m))
    t1, t2, t3, t4 = st.columns([1, 1, 0.8, 2.2])
    t1.button("Select all available", key=f"{k}:all", on_click=_cb_bulk, args=(k, base, "all", available),
              width="stretch", help="Every metric usually used for each pillar that exists in your data.")
    t2.button("Reset all to profile", key=f"{k}:reset", on_click=_cb_bulk, args=(k, base, "reset", available),
              width="stretch", help="Back to the selected profile's metrics and weights.")
    t3.button("Clear all", key=f"{k}:clear", on_click=_cb_bulk, args=(k, base, "clear", available), width="stretch")
    t4.markdown(f"**{n_avail}** metric(s) will be scored across "
                f"**{sum(1 for v in sel.values() if any(available(m) for m in v))}** pillar(s)"
                + (f" · {n_sel - n_avail} picked but not in this data" if n_sel > n_avail else ""))
    if not n_avail:
        st.warning("No metrics selected - nothing will be scored. Pick metrics below or press *Reset all to profile*.")

    pillars = list(base["pillars"].items())
    for row in range(0, len(pillars), 3):
        cols = st.columns(3)
        for col, (pk, p) in zip(cols, pillars[row:row + 3]):
            with col.container(border=True):
                st.markdown(f"**{p['label']}**")
                st.multiselect(p["label"], metric_options(pk, base, d, available), key=ms_key(k, pk),
                               format_func=fmt, label_visibility="collapsed", placeholder="Type to search metrics…",
                               filter_mode="contains")
                b1, b2, b3 = st.columns(3)
                b1.button("All", key=f"{k}:all:{pk}", type="tertiary", width="stretch",
                          on_click=_cb_set, args=(k, pk, _usual_available(pk, base, available)),
                          help="All usual metrics for this pillar that are in your data")
                b2.button("Default", key=f"{k}:def:{pk}", type="tertiary", width="stretch",
                          on_click=_cb_set, args=(k, pk, list(p["metrics"])), help="This profile's metrics")
                b3.button("Clear", key=f"{k}:clr:{pk}", type="tertiary", width="stretch",
                          on_click=_cb_set, args=(k, pk, []))

    # weights: one editor, fixed label + key so it never collapses while editing
    with st.expander("Fine-tune metric weights (optional)", key=f"{k}:wexp"):
        st.caption("Relative weight of each metric inside its pillar (0 = keep listed but do not score).")
        w = st.session_state[_w_key(k)]
        rows = [{"id": f"{pk}|{m}", "Pillar": base["pillars"][pk]["label"], "Metric": fmt(m),
                 "Weight": float(w.get(f"{pk}|{m}", 1.0))} for pk, ms in sel.items() for m in ms]
        if not rows:
            st.caption("Nothing selected yet.")
            return
        ids = [r["id"] for r in rows]
        ekey = (f"{k}:wed:{st.session_state.get(_gen_key(k), 0)}:"
                f"{hashlib.sha1('|'.join(ids).encode()).hexdigest()[:8]}")

        def _commit():
            for i, ch in st.session_state[ekey]["edited_rows"].items():
                if "Weight" in ch:
                    w[ids[int(i)]] = float(ch["Weight"] or 0.0)

        st.data_editor(pd.DataFrame(rows), key=ekey, on_change=_commit, hide_index=True, width="stretch",
                       disabled=["Pillar", "Metric"],
                       column_config={"id": None, "Weight": st.column_config.NumberColumn(min_value=0.0, max_value=5.0,
                                                                                          step=0.25)})


# --------------------------------------------------------------------------- whole tab
def render_priorities(k: str, base: dict, prof: dict, d, ds, available) -> dict:
    """Draw the tab and return the profile to score with."""
    init_state(k, base)
    st.subheader("What matters for this comparison?")
    st.caption("Pillar weights are relative (they are normalised). Pick the metrics to score inside each pillar - "
               "changes apply when you open Results or Export. Everything here is recorded in the workbook's "
               "Methodology tab.")
    cols = st.columns(len(prof["pillars"]))
    for c, (pk, p) in zip(cols, prof["pillars"].items()):
        with c:
            p["weight"] = float(st.slider(p["label"], 0, 50, int(round(p["weight"])), key=f"{k}:pw:{pk}"))
    tot = sum(p["weight"] for p in prof["pillars"].values()) or 1
    st.caption("Normalised: " + " · ".join(f"{p['label']} {p['weight'] / tot:.0%}" for p in prof["pillars"].values()))

    st.markdown("##### Metrics inside each pillar")
    metric_picker(k, base, d, available)
    for pk, ms in selected_metrics(k, base).items():
        prof["pillars"][pk]["metrics"] = ms

    c1, c2, c3 = st.columns([1.2, 1.2, 1])
    with c1:
        st.markdown("##### Horizon emphasis")
        st.caption("How the 3/5/10/15-year versions of a metric are blended (renormalised when a fund lacks a horizon).")
        hc = st.columns(4)
        for col, h in zip(hc, SCORING_HORIZONS):
            prof["horizon_weights"][h] = col.number_input(h.upper(), 0.0, 1.0, float(prof["horizon_weights"][h]), 0.05,
                                                          key=f"{k}:hw:{h}")
    with c2:
        st.markdown("##### Beta & correlation preference")
        ov = prof["overrides"]
        b = ov.get("beta") or {"direction": "target", "target": 1.0}
        opts = ["target", "lower", "higher", "none"]
        bl = {"target": "Closest to a target", "lower": "Lower is better", "higher": "Higher is better", "none": "Ignore (neutral)"}
        bd = st.radio("Beta", opts, index=opts.index(b.get("direction", "target")), format_func=bl.get, horizontal=True,
                      key=f"{k}:beta")
        bt = st.number_input("Beta target", -1.0, 2.0, float(b.get("target", 1.0) or 0.0), 0.05, key=f"{k}:bt",
                             disabled=bd != "target")
        ov["beta"] = {"direction": bd, "target": bt} if bd == "target" else {"direction": bd}
        r2 = (ov.get("r_squared") or {}).get("direction", "higher")
        r2d = st.radio("R-squared / correlation to index", ["higher", "lower", "none"], index=["higher", "lower", "none"].index(r2),
                       format_func={"higher": "Higher (want beta exposure)", "lower": "Lower (want diversification)",
                                    "none": "Ignore"}.get, horizontal=True, key=f"{k}:r2")
        ov["r_squared"] = {"direction": r2d}
        ov["corr_est"] = {"direction": r2d}
    with c3:
        st.markdown("##### Screens")
        scr = prof["screens"]
        v = st.number_input("Min AUM ($MM)", 0.0, value=float(scr.get("min_aum_mm") or 0.0), step=25.0, key=f"{k}:aum")
        scr["min_aum_mm"] = v or None
        v = st.number_input("Max net expense (%)", 0.0, 5.0, float(scr.get("max_net_er") or 0.0), 0.05, key=f"{k}:er",
                            help="0 = no limit")
        scr["max_net_er"] = v or None
        v = st.selectbox("Min track record", [None, 3, 5, 10], index=[None, 3, 5, 10].index(scr.get("min_history_years")),
                         format_func=lambda x: "None" if x is None else f"{x} years", key=f"{k}:hist")
        scr["min_history_years"] = v
        scr["exclude_leveraged"] = st.checkbox("Exclude leveraged funds", bool(scr.get("exclude_leveraged", True)),
                                               key=f"{k}:lev")
        objs = sorted(ds.df["objective"].dropna().unique()) if "objective" in ds.df else []
        scr["exclude_objectives"] = st.multiselect("Exclude objectives", objs,
                                                   [o for o in scr.get("exclude_objectives", []) if o in objs], key=f"{k}:obj")

    st.markdown("##### Recency bias")
    rc = prof.setdefault("recency", {"mode": "off", "surge_flag": 35})
    r1c, r2c = st.columns([3, 1])
    rc["mode"] = r1c.radio(
        "How much should the latest 12 months be allowed to drive the ranking?", ["off", "balanced", "strict"],
        index=["off", "balanced", "strict"].index(rc.get("mode", "off")), horizontal=True, key=f"{k}:rec",
        format_func={"off": "Off - standard trailing returns",
                     "balanced": "Balanced - blend in ex-latest-year returns + penalise one-year surges",
                     "strict": "Strict - ex-latest-year returns only"}.get,
        help="Use when one style (e.g. momentum) had an outsized year and is lifting funds in every category. "
             "The Recency Check tab in the workbook shows each fund's rank with this off.")
    rc["surge_flag"] = r2c.slider("Flag 'Recent surge' at (pct pts)", 20, 60, int(rc.get("surge_flag", 35)), 5, key=f"{k}:sf")
    t1, t2 = st.columns(2)
    rc["theme_gap"] = t1.slider("Theme Scan: flag groups whose median 1Y return beats the comparison by (pts)", 2.0, 15.0,
                                float(rc.get("theme_gap", 5.0)), 0.5, key=f"{k}:tg")
    rc["theme_skew"] = t2.slider("...and whose median recency skew is at least (pct pts)", 5.0, 40.0,
                                 float(rc.get("theme_skew", 15.0)), 2.5, key=f"{k}:ts")

    with st.expander("Advanced scoring settings", key=f"{k}:adv"):
        sc = prof["scoring"]
        a1, a2, a3, a4 = st.columns(4)
        sc["shrinkage_k"] = a1.slider("Short-history shrinkage strength (k)", 0.0, 2.0, float(sc["shrinkage_k"]), 0.1,
                                      key=f"{k}:k", help="Adjusted = 50 + (Raw-50) x Coverage^k. 0 = no shrinkage.")
        sc["breadth_threshold"] = a2.slider("Breadth threshold", 50, 80, int(sc["breadth_threshold"]), 5, key=f"{k}:br")
        sc["min_funds_per_metric"] = a3.number_input("Min funds per metric", 2, 20, int(sc["min_funds_per_metric"]),
                                                     key=f"{k}:mn", help="Lowered automatically when fewer funds are "
                                                                         "uploaded than this.")
        sc["stress_year"] = a4.number_input("Crisis-tested year (worst 3M)", 2000, 2030, int(sc["stress_year"]), key=f"{k}:sy")
        prof["relative_metrics_basis"] = st.radio(
            "Risk statistics in the export are computed against...", ["standard_index", "prospectus"],
            index=["standard_index", "prospectus"].index(prof.get("relative_metrics_basis", "standard_index")),
            format_func={"standard_index": "Morningstar's standard index for the category (default)",
                         "prospectus": "Each fund's prospectus benchmark"}.get, horizontal=True, key=f"{k}:basis")

    st.markdown("##### Save these settings")
    s1, s2, s3 = st.columns([2, 1, 1])
    new_name = s1.text_input("Profile name", value=prof["name"], key=f"{k}:nm")
    out_prof = copy.deepcopy(prof)
    out_prof["name"] = new_name
    out_prof["id"] = re.sub(r"[^a-z0-9]+", "_", new_name.lower()).strip("_")[:40] or "custom"
    if s2.button("Save as profile", width="stretch", key=f"{k}:save"):
        (PROFILE_DIR / f"{out_prof['id']}.yaml").write_text(to_yaml(out_prof), encoding="utf-8")
        st.success(f"Saved profiles/{out_prof['id']}.yaml - it now appears in the Profile list "
                   "(on the hosted app this lasts until the next restart; download the .yaml to keep it).")
    s3.download_button("Download .yaml", to_yaml(dict(out_prof, shortlists=for_export())), f"{out_prof['id']}.yaml",
                       width="stretch", key=f"{k}:dl", help="Settings plus your shortlists - reload it with "
                                                            "'...or load a saved profile'.")
    return out_prof
