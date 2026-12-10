"""Dear LLM, Can You Explain my MongoDB Database?  Prediction-only demo.

Run locally:   streamlit run app/streamlit_app.py
Deploy:        Streamlit Community Cloud, main file app/streamlit_app.py

Without an API key the app shows precomputed predictions (hard10, sample_mflix).
With an OpenRouter key the user can analyze an example or their own database live.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from predict import Pipeline, infer_schema, load_inputs, normalize_prediction  # noqa: E402
from normalize import CANONICAL_PATTERNS  # noqa: E402

st.set_page_config(page_title="Dear LLM · MongoDB Explainer", page_icon="🍃", layout="wide")

EXAMPLES_DIR = Path(__file__).parent / "examples"
EXAMPLES = {"hard10": "hard10 · data centers (test set)",
            "sample_mflix": "sample_mflix · movies (Atlas)"}
MODELS = {"gemma": "Gemma 4 31B", "haiku": "Claude Haiku 5.5"}
MODELS_SHORT = {"gemma": "Gemma", "haiku": "Haiku"}
THRESHOLD = 0.51
CONFIRMED = 0.75
ALT_MIN = 0.20
DOCS_PER_COLLECTION = 5
MAX_ARRAY_ITEMS = 20

# pattern colors stay away from green / amber, which are kept for the confidence level
COLOR = {"Embedding": "#2563eb", "Referencing": "#475569", "ExtendedReference": "#7c3aed",
         "Subset": "#db2777", "Array": "#0891b2", "Bucket": "#8b5e34", "Conflict": "#a1a1aa"}
LEVEL_HEX = {"Confirmed": "#16a34a", "Plausible": "#d97706"}
DESCRIPTION = {
    "Embedding": "related data nested inside the document",
    "Referencing": "holds the id of a document in another collection",
    "ExtendedReference": "id of another document plus a few copied fields",
    "Subset": "a few full copies of documents of another collection",
    "Array": "a list of plain values",
    "Bucket": "many measurements grouped in one document",
}

st.html("""<style>
  .block-container {padding-top: 2.2rem; max-width: 1250px}
  [data-testid="stSidebar"] {border-right: 1px solid #e2e0d9; background: #efede8}
  [class*="st-key-card"] {background: #ffffff}
  [data-testid="stMetric"] {background: #ffffff}
  .stTabs [data-baseweb="tab-list"] {background: transparent}
  .pfield {border-left: 4px solid var(--c); padding: 0.15rem 0 0.15rem 0.7rem; border-radius: 2px}
  .chips {display:flex; flex-wrap:wrap; gap:8px; margin: 0.2rem 0 0.6rem 0}
  .chip {background:#fff; border:1px solid #e4e2dc; border-radius:999px; padding:3px 12px 3px 9px; font-size:0.88rem; color:#3f3f46}
  .chip b {color: var(--c); margin-right:4px}
  .chip i {display:inline-block; width:9px; height:9px; border-radius:50%; background: var(--c); margin-right:6px}
  [data-testid="stSidebar"] h3 {margin-bottom: 0}
  .muted {color: #71717a; font-size: 0.92rem}
  .hero {font-size: 1.05rem; color: #3f3f46; max-width: 760px}
  .legend span {display:inline-block; margin-right: 14px; font-size: 0.85rem; color:#52525b}
  .legend i {display:inline-block; width:10px; height:10px; border-radius:2px; margin-right:5px}
  .field {font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.95rem; font-weight: 600; color:#18181b}
  .why {color:#52525b; font-size:0.88rem; line-height:1.35; margin-top:-0.4rem}
  hr.sep {margin: 0.1rem 0 0.4rem 0; border: none; border-top: 1px solid #f0f0f2}
  .chead {display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;
           background:#eef0fb; border-left:5px solid #4f46e5; border-radius:6px; padding:10px 14px; margin-bottom:0.6rem}
  .chead > div:first-child {display:flex; align-items:baseline; gap:10px}
  .ctag {font-size:0.7rem; text-transform:uppercase; letter-spacing:0.08em; color:#4f46e5; font-weight:600}
  .pbadge {display:inline-block; padding:1px 9px; border-radius:6px; font-size:0.82rem; font-weight:600;
            color: var(--c); background: color-mix(in srgb, var(--c) 12%, white);
            border: 1px solid color-mix(in srgb, var(--c) 30%, white)}
  .prow {display:flex; justify-content:space-between; align-items:flex-start; gap:12px}
  .prow .left {display:flex; align-items:center; flex-wrap:wrap; gap:8px}
  .conf {display:inline-flex; align-items:center; gap:7px; white-space:nowrap; font-size:0.82rem; color:#52525b}
  .conf .bar {display:inline-block; width:64px; height:6px; border-radius:3px; background:#ececec; overflow:hidden}
  .conf .bar span {display:block; height:100%}
  .conf .num {font-variant-numeric: tabular-nums}
  .plaus {color:#b45309; background:#fef3c7; border-radius:5px; padding:0 7px; font-weight:600}
  .alt {font-size:0.8rem; color:#71717a}
  .stats {display:flex; gap:0; background:#fff; border:1px solid #e4e2dc; border-radius:10px; margin:0.2rem 0 0.7rem 0}
  .stats div {flex:1; padding:10px 18px; border-right:1px solid #efeee9}
  .stats div:last-child {border-right:none}
  .stats b {display:block; font-size:1.6rem; line-height:1.2; color:#18181b}
  .stats span {font-size:0.82rem; color:#71717a}
  .cname {font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size:1.2rem; font-weight:700; color:#1e1b4b}
</style>""")


# ================================================================ helpers
@st.cache_resource
def get_pipeline() -> Pipeline:
    pipe = Pipeline(ROOT / "config.yaml", log=lambda *_: None)
    pipe.cfg["defaults"]["normalize_mode"] = "strict"       # keep the user's names as written
    return pipe


def badge(p: str) -> str:
    c = COLOR.get(p, "#71717a")
    return f"<span class='pbadge' style='--c:{c}'>{p}</span>"


def conf_bar(conf: float) -> str:
    lv = level(conf)
    tag = f"<span class='plaus'>Plausible</span>" if lv == "Plausible" else ""
    return (f"<span class='conf' title='{lv}: confidence {conf:.2f}'>{tag}<span class='bar'>"
            f"<span style='width:{conf * 100:.0f}%; background:{LEVEL_HEX[lv]}'></span></span>"
            f"<span class='num'>{conf:.2f}</span></span>")


def field_types(schema: dict) -> dict[str, dict[str, str]]:
    """collection -> {path: bsonType}, paths in the prompt's notation (a.b, arr[], arr[].x)."""
    out: dict[str, dict[str, str]] = {}

    def name(t):
        return "/".join(t) if isinstance(t, list) else (t or "?")

    def walk(node: dict, prefix: str, acc: dict):
        for k, sub in (node.get("properties") or {}).items():
            path, t = f"{prefix}{k}", sub.get("bsonType", sub.get("type"))
            if t == "array" or (isinstance(t, list) and "array" in t):
                items = sub.get("items") or {}
                it = items.get("bsonType", items.get("type"))
                acc[f"{path}[]"] = f"array<{name(it)}>"
                if it == "object":
                    walk(items, f"{path}[].", acc)
            else:
                acc[path] = name(t)
                if t == "object":
                    walk(sub, f"{path}.", acc)

    for coll, s in (schema or {}).items():
        acc: dict[str, str] = {}
        walk(s.get("$jsonSchema", s), "", acc)
        out[coll] = acc
    return out


def pattern_of(norm: dict) -> dict[tuple[str, str], dict]:
    return {(p["collection"], p["field"]): p for p in norm["patterns"]}


def nearest_pattern(pats: dict, coll: str, field: str) -> str | None:
    """Pattern of the field or of its closest parent (an id inside an ExtendedReference)."""
    parts = field.split(".")
    for i in range(len(parts), 0, -1):
        p = pats.get((coll, ".".join(parts[:i])))
        if p:
            return p["pattern"]
    return None


def level(conf: float) -> str:
    return "Confirmed" if conf >= CONFIRMED else "Plausible"


def alternative(scores: dict, main: str) -> tuple[str, float] | None:
    rest = sorted(((k, v) for k, v in scores.items() if k != main), key=lambda kv: -kv[1])
    return rest[0] if rest and rest[0][1] >= ALT_MIN else None


@st.cache_data
def load_example(db: str, model: str) -> dict:
    d = EXAMPLES_DIR / db
    samples = json.loads((d / "sample_documents.json").read_text(encoding="utf-8"))
    schema_file = d / "json_schema.json"
    schema = json.loads(schema_file.read_text(encoding="utf-8")) if schema_file.exists() else None
    pred = json.loads((d / f"prediction_{model}.json").read_text(encoding="utf-8"))
    raw = {**pred["raw"], "truncated": False}
    norm = normalize_prediction(raw, THRESHOLD, "strict")
    return {"name": db, "samples": samples, "schema": schema, "raw": raw, "normalized": norm,
            "model": model, "slug": pred["slug"], "reasoning": True, "usage": pred["usage"],
            "notes": [], "warnings": [] if schema else ["No JSON schema given: inferred from the sample documents."],
            "live": False}


# ================================================================ sidebar
with st.sidebar:
    st.markdown("### 🍃 Dear LLM")
    st.caption("Can you explain my MongoDB database?")

    st.markdown("**1 · Database**")
    source = st.segmented_control("Source", ["Example", "Upload"], default="Example",
                                  label_visibility="collapsed") or "Example"
    if source == "Example":
        example = st.selectbox("Example database", list(EXAMPLES), format_func=EXAMPLES.get)
        doc_files = schema_files = None
    else:
        doc_files = st.file_uploader(
            "Sample documents", type=["json", "jsonl"], accept_multiple_files=True,
            help="One file per collection (e.g. users.json from mongoexport) or one file {collection: [documents]}.")
        schema_files = st.file_uploader(
            "JSON schema (optional)", type=["json"], accept_multiple_files=True,
            help="{collection: {\"$jsonSchema\": ...}}, or one file per collection. Inferred if missing.")
        st.caption(f"Up to {DOCS_PER_COLLECTION} documents per collection are sent to the model. "
                   "Consistent documents (ids that point to documents in the other files) give a better prediction.")

    st.markdown("**2 · Model**")
    model = st.segmented_control("Model", list(MODELS), default="gemma", format_func=MODELS_SHORT.get,
                                 label_visibility="collapsed") or "gemma"
    reasoning = st.toggle("Reasoning", value=True)
    st.caption("Gemma predicts better with reasoning, but it takes longer (about 1 to 2 minutes).")

    st.markdown("**3 · Run**")
    want_live = source == "Upload" or st.toggle("Run live with my OpenRouter key", value=False)
    api_key = st.text_input("OpenRouter API key", type="password", placeholder="sk-or-…",
                            help="Used for this session and never stored.") if want_live else ""
    live = bool(api_key)
    if source == "Upload" and not live:
        st.info("Add an OpenRouter key to analyze your own database.", icon=":material/key:")
    if source == "Example" and not live and not reasoning:
        st.info("Precomputed examples use reasoning. Add a key to run without it.", icon=":material/info:")
    can_run = live or (source == "Example" and reasoning)
    label = "Analyze" if live else "Show prediction"
    run = st.button(label, type="primary", width="stretch", icon=":material/play_arrow:", disabled=not can_run)
    st.caption("Without a key you see a saved prediction." if not live else "Live call through OpenRouter.")


# ================================================================ run
if run:
    try:
        if source == "Example" and not live:
            st.session_state.result = load_example(example, model)
        else:
            pipe = get_pipeline()
            if source == "Example":
                d = EXAMPLES_DIR / example
                samples, schema, notes = load_inputs([d / "sample_documents.json"],
                                                     [d / "json_schema.json"] if (d / "json_schema.json").exists() else None)
                name = example
            else:
                if not doc_files:
                    raise ValueError("Upload at least one file of sample documents.")
                samples, schema, notes = load_inputs(
                    [(f.name, f.getvalue()) for f in doc_files],
                    [(f.name, f.getvalue()) for f in schema_files or []],
                    sample_size=DOCS_PER_COLLECTION, max_array_items=MAX_ARRAY_ITEMS)
                name = Path(doc_files[0].name).stem.replace("_sample_documents", "") if len(doc_files) == 1 else "my_database"
            with st.status(f"Analyzing **{name}** with {MODELS[model]}…", expanded=True) as status:
                st.write(f"{len(samples)} collections, {sum(map(len, samples.values()))} documents"
                         + ("" if schema else " · schema inferred from the documents"))
                st.write("Waiting for the model" + (" (reasoning on: 1 to 2 minutes)…" if reasoning else "…"))
                res = pipe.predict(samples, schema, name=name, model=model,
                                   reasoning="medium" if reasoning else "none", api_key=api_key)
                status.update(label="Done", state="complete", expanded=False)
            full_schema = schema or {}
            missing = {c: samples[c] for c in samples if c not in full_schema}
            st.session_state.result = {
                "name": name, "samples": samples, "schema": {**full_schema, **infer_schema(missing)} if missing else full_schema,
                "raw": res.raw, "normalized": res.normalized, "model": model,
                "slug": get_pipeline().model(model)["slug"], "reasoning": reasoning, "usage": res.usage,
                "notes": notes, "warnings": res.warnings, "live": True}
        st.session_state.pop("pattern_table", None)
    except Exception as e:                                  # noqa: BLE001  shown to the user
        st.error(f"The analysis failed: {str(e)[:400]}", icon=":material/error:")


# ================================================================ landing page
r = st.session_state.get("result")
if not r:
    st.title("Can you explain my MongoDB database?")
    st.markdown("<p class='hero'>Give an LLM the JSON schema and a few sample documents of a MongoDB database: "
                "it reconstructs the <b>collections</b>, the <b>relationships</b> between them and the "
                "<b>data modeling patterns</b> used in each field, with a confidence and an explanation.</p>",
                unsafe_allow_html=True)
    cols = st.columns(3)
    for c, p in zip(cols * 2, CANONICAL_PATTERNS):
        c.markdown(f"{badge(p)}  \n<span class='muted'>{DESCRIPTION[p]}</span>", unsafe_allow_html=True)
    st.divider()
    st.markdown("<span class='muted'>Pick an example or upload your database in the sidebar, then press "
                "<b>Show prediction</b> (no key needed) or <b>Analyze</b>.</span>", unsafe_allow_html=True)
    st.stop()


# ================================================================ results
norm = r["normalized"]
pats = pattern_of(norm)
types = field_types(r["schema"] or infer_schema(r["samples"]))
colls = norm["collections"]
n_fields = sum(len(v) for v in norm["fields"].values())
uncertain = norm["below_threshold"] + [p for p in norm["patterns"] if p["pattern"] == "Conflict"]
confident = [p for p in norm["patterns"] if p["pattern"] != "Conflict"]

head, actions = st.columns([3, 1], vertical_alignment="bottom")
with head:
    st.title(r["name"])
    st.markdown(f"<span class='muted'>Predicted by <b>{MODELS[r['model']]}</b> · reasoning "
                f"{'on' if r['reasoning'] else 'off'} · {'live run' if r['live'] else 'saved prediction'}</span>",
                unsafe_allow_html=True)
with actions:
    out = {k: v for k, v in norm.items() if k not in ("threshold", "normalize_mode")}
    st.download_button("Download prediction", json.dumps(out, indent=2, ensure_ascii=False),
                       file_name=f"{r['name']}_prediction.json", mime="application/json",
                       width="stretch", icon=":material/download:")

st.html("<div class='stats'>"
        f"<div><b>{len(colls)}</b><span>collections</span></div>"
        f"<div><b>{n_fields}</b><span>fields, nested included</span></div>"
        f"<div><b>{len(norm['relationships'])}</b><span>relationships</span></div>"
        f"<div><b>{len(confident)}</b><span>patterns" + (f", {len(uncertain)} uncertain" if uncertain else "") + "</span></div>"
        "</div>")

counts = {p: sum(x["pattern"] == p for x in confident) for p in CANONICAL_PATTERNS}
st.html("<div class='chips'>" + "".join(
    f"<span class='chip' style='--c:{COLOR[p]}'><i></i><b>{n}</b>{p}</span>" for p, n in counts.items() if n)
    + (f"<span class='chip' style='--c:#a1a1aa'><i></i><b>{len(uncertain)}</b>Uncertain</span>" if uncertain else "")
    + "</div>")

tab_graph, tab_pat, tab_coll, tab_info = st.tabs(
    [":material/hub: Graph", f":material/category: Patterns ({len(confident)})",
     ":material/table_rows: Collections & fields", ":material/info: Prediction info"])

# ---------------------------------------------------------------- graph
with tab_graph:
    sel = st.pills("Select a collection", colls, default=None, key="graph_sel")
    nf = {c: len(v) for c, v in norm["fields"].items()}
    out_rels = {c: [x for x in norm["relationships"] if x["collection"] == c] for c in colls}
    in_rels = {c: [x for x in norm["relationships"] if x["to_collection"] == c] for c in colls}
    pats_of = {c: [x for x in confident if x["collection"] == c] for c in colls}

    def tooltip(c: str) -> str:
        cnt = {p: sum(x["pattern"] == p for x in pats_of[c]) for p in CANONICAL_PATTERNS}
        lines = [c, f"{nf.get(c, 0)} fields, {len(r['samples'].get(c, []))} sample docs"]
        if any(cnt.values()):
            lines.append("Patterns: " + ", ".join(f"{n} {p}" for p, n in cnt.items() if n))
        if out_rels[c]:
            lines.append("References: " + ", ".join(sorted({x["to_collection"] for x in out_rels[c]})))
        if in_rels[c]:
            lines.append("Referenced by: " + ", ".join(sorted({x["collection"] for x in in_rels[c]})))
        return "\\n".join(l.replace('"', "'") for l in lines)

    def dots(c: str) -> str:
        d = "".join(f'<font color="{COLOR[x["pattern"]]}">●</font>' for x in
                    sorted(pats_of[c], key=lambda x: CANONICAL_PATTERNS.index(x["pattern"])))
        return f'<br/><font point-size="13">{d}</font>' if d else ""

    dot = ['digraph G {', 'rankdir=TB; bgcolor="transparent"; pad=0.2; nodesep=0.6; ranksep=0.7;',
           'node [shape=box style="rounded,filled" fontname="Helvetica" fontsize=14 margin="0.2,0.1" penwidth=1.2];',
           'edge [fontname="Helvetica" fontsize=12 arrowsize=0.8];']
    for c in colls:
        on = c == sel
        dot.append(f'"{c}" [label=<<b>{c}</b><br/><font point-size="12" color="#71717a">{nf.get(c, 0)} fields · '
                   f'{len(r["samples"].get(c, []))} docs</font>{dots(c)}> tooltip="{tooltip(c)}" '
                   f'fillcolor="{"#eef2ff" if on else "white"}" '
                   f'color="{"#4f46e5" if on else "#d4d4d8"}" penwidth={2 if on else 1.2}];')
    for rel in norm["relationships"]:
        p = nearest_pattern(pats, rel["collection"], rel["field"])
        hot = sel is None or sel in (rel["collection"], rel["to_collection"])
        color = COLOR.get(p, "#a1a1aa") if hot else "#d4d4d8"
        style = "dashed" if p in ("ExtendedReference", "Subset") else "solid"
        dot.append(f'"{rel["collection"]}" -> "{rel["to_collection"]}" [label=< {rel["field"]}<br/>'
                   f'<font color="{color}">{p or "reference"}</font> > style={style} color="{color}" '
                   f'fontcolor="{"#18181b" if hot else "#a1a1aa"}" penwidth={1.8 if sel and hot else 1.4} '
                   f'tooltip="{rel["collection"]}.{rel["field"]} → {rel["to_collection"]} ({p or "reference"})"];')
    dot.append("}")

    g_col, d_col = st.columns([2.3, 1]) if sel else (st.container(), None)
    with g_col:
        with st.container(border=True, key="card_1"):
            st.graphviz_chart("\n".join(dot), width="stretch", height=520)
            st.html("<div class='legend'>" + "".join(
                f"<span><i style='background:{COLOR[p]}'></i>{p}</span>"
                for p in CANONICAL_PATTERNS) +
                "<span>Dots in a box = its patterns. Hover a box for a summary, select a collection above for details.</span></div>")
    if sel:
        with d_col, st.container(border=True, key="card_detail"):
            st.markdown(f"#### {sel}")
            st.markdown(f"<span class='muted'>{nf.get(sel, 0)} fields · {len(r['samples'].get(sel, []))} sample documents"
                        f"</span>", unsafe_allow_html=True)
            if pats_of[sel]:
                st.markdown("**Patterns**")
                for x in pats_of[sel]:
                    st.markdown(f"<div class='pfield' style='--c:{COLOR[x['pattern']]}; margin-bottom:6px'>"
                                f"<span class='field'>{x['field']}</span><br>"
                                f"{badge(x['pattern'])} {conf_bar(x['confidence'])}"
                                f"</div>", unsafe_allow_html=True)
            else:
                st.caption("No pattern: only plain fields.")
            if out_rels[sel]:
                st.markdown("**References**")
                for x in out_rels[sel]:
                    st.markdown(f"<span class='field'>{x['field']}</span> <span class='muted'>→ {x['to_collection']}</span>",
                                unsafe_allow_html=True)
            if in_rels[sel]:
                st.markdown("**Referenced by**")
                for x in in_rels[sel]:
                    st.markdown(f"<span class='muted'>{x['collection']}.</span><span class='field'>{x['field']}</span>",
                                unsafe_allow_html=True)
            with st.expander("Sample document"):
                docs = r["samples"].get(sel, [])
                st.json(docs[0] if docs else {}, expanded=1)

# ---------------------------------------------------------------- patterns
with tab_pat:
    present = [p for p in CANONICAL_PATTERNS if any(x["pattern"] == p for x in confident)]
    flt = st.pills("Pattern", present, selection_mode="multi", default=None, key="pat_flt")
    mid, right, _ = st.columns([1.2, 1.5, 2], vertical_alignment="bottom")
    lvl = mid.pills("Confidence", ["Confirmed", "Plausible"], selection_mode="multi", default=None, key="pat_lvl")
    coll_flt = right.selectbox("Collection", ["All collections"] + colls, key="pat_coll")
    rels = {(x["collection"], x["field"]): x["to_collection"] for x in norm["relationships"]}
    st.html(f"<div class='legend'><span><i style='background:#16a34a'></i>Confirmed: confidence ≥ {CONFIRMED}</span>"
            f"<span><i style='background:#d97706'></i>Plausible: {THRESHOLD} to {CONFIRMED} (tagged)</span>"
            "<span>Below that the field is listed under Uncertain.</span></div>")

    def target(p):
        t = rels.get((p["collection"], p["field"]))
        return t or next((v for (c, f), v in rels.items()
                          if c == p["collection"] and (f.startswith(p["field"] + ".") or f.startswith(p["field"] + "[]"))), None)

    shown = [x for x in confident if (not flt or x["pattern"] in flt)
             and (not lvl or level(x["confidence"]) in lvl)
             and (coll_flt == "All collections" or x["collection"] == coll_flt)]
    if not shown:
        st.info("No pattern matches the filters.")
    for c in colls:
        items = [x for x in shown if x["collection"] == c]
        if not items:
            continue
        with st.container(border=True, key=f"card_pat_{c}"):
            st.html(f"<div class='chead'><div><span class='ctag'>collection</span>"
                    f"<span class='cname'>{c}</span>"
                    f"<span class='muted'>{len(items)} pattern{'s' if len(items) > 1 else ''}</span></div></div>")
            for i, x in enumerate(items):
                if i:
                    st.html("<hr class='sep'>")
                t = target(x)
                alt = alternative(x["scores"], x["pattern"])
                st.html(f"<div class='pfield' style='--c:{COLOR[x['pattern']]}'><div class='prow'><div class='left'>"
                        f"<span class='field'>{x['field']}</span>"
                        + (f"<span class='muted'>→ {t}</span>" if t else "")
                        + badge(x["pattern"])
                        + (f"<span class='alt'>or {alt[0]} ({alt[1]:.2f})</span>" if alt else "")
                        + f"</div>{conf_bar(x['confidence'])}</div>"
                        f"<div class='why' style='margin-top:0.3rem'>{x['evidence']}</div></div>")

    if uncertain:
        st.markdown("#### Uncertain")
        st.caption(f"Fields where the model is not confident (no pattern above {THRESHOLD}) "
                   "or gave two different patterns. Worth a manual check.")
        with st.container(border=True, key="card_3"):
            for i, x in enumerate(uncertain):
                if i:
                    st.html("<hr class='sep'>")
                top = sorted(x["scores"].items(), key=lambda kv: -kv[1])[:2]
                opts = (" or ".join(x.get("candidates", [])) if x["pattern"] == "Conflict"
                        else " or ".join(f"{k} ({v:.2f})" for k, v in top))
                f, o = st.columns([2.2, 3])
                f.markdown(f"<div class='pfield' style='--c:#a1a1aa'><span class='field'>{x['collection']}.{x['field']}</span>"
                           f"<div class='why' style='margin-top:0.25rem'>{x['evidence']}</div></div>", unsafe_allow_html=True)
                o.markdown(f"<span class='pbadge' style='--c:#71717a'>Uncertain</span> <span class='muted'>{opts}</span>",
                           unsafe_allow_html=True)

# ---------------------------------------------------------------- collections and fields
with tab_coll:
    c_sel = st.pills("Collection", colls, default=colls[0] if colls else None, key="coll_sel") or (colls[0] if colls else None)
    if c_sel:
        fields = norm["fields"].get(c_sel, [])
        rels_c = {x["field"]: x["to_collection"] for x in norm["relationships"] if x["collection"] == c_sel}
        df = pd.DataFrame([{
            "Field": f, "Type": types.get(c_sel, {}).get(f, ""),
            "Pattern": pats[(c_sel, f)]["pattern"] if (c_sel, f) in pats else "",
            "References": rels_c.get(f, "")} for f in fields])
        st.markdown(f"**{c_sel}** <span class='muted'>· {len(fields)} fields · "
                    f"{len(r['samples'].get(c_sel, []))} sample documents</span>", unsafe_allow_html=True)
        st.dataframe(df, hide_index=True, width="stretch", height=min(36 * (len(df) + 1) + 3, 600))
        with st.expander("Sample documents"):
            st.json(r["samples"].get(c_sel, [])[:3], expanded=2)

# ---------------------------------------------------------------- technical info
with tab_info:
    u = r["usage"]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Time", f"{u['seconds']:.0f} s" if u.get("seconds") else "—", border=True)
    m2.metric("Input tokens", f"{u['input_tokens']:,}" if u.get("input_tokens") else "—", border=True)
    m3.metric("Output tokens", f"{u['output_tokens']:,}" if u.get("output_tokens") else "—", border=True)
    m4.metric("Cost", f"${u['cost_usd']:.4f}" if u.get("cost_usd") else "—", border=True)
    st.markdown(f"""
| Setting | Value |
|---|---|
| Model | {r['slug']} (OpenRouter) |
| Reasoning | {'medium' if r['reasoning'] else 'off'} |
| Prompt | final (pattern definitions) |
| Input | {len(r['samples'])} collections, {sum(map(len, r['samples'].values()))} sample documents |
| Run | {'live' if r['live'] else 'saved prediction'} |
""")
    st.markdown("**Post-processing**")
    st.caption(f"The model gives a score to each of the 6 patterns for every field. Scores are rescaled to sum 1 "
               f"and the highest one is the predicted pattern. Below {THRESHOLD} the field goes to Uncertain; "
               f"the second pattern is shown as alternative when its score is at least {ALT_MIN}. "
               "Names are kept as written by the model.")
    for w in r["warnings"] + r["notes"]:
        st.warning(w, icon=":material/warning:")
    if norm["issues"]:
        with st.expander(f"Fixes applied to the model output ({len(norm['issues'])})"):
            st.write("\n".join(f"- {i}" for i in norm["issues"]))
    with st.expander("Raw model output"):
        st.json(r["raw"], expanded=1)
