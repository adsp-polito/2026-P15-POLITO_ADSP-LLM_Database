"""BSONLens: Dear LLM, Can You Explain my MongoDB Database?  Prediction-only demo.

Run locally:   streamlit run app/streamlit_app.py
Deploy:        Streamlit Community Cloud, main file app/streamlit_app.py

Without an API key the app shows precomputed predictions (hard10, sample_mflix).
With an OpenRouter key the user can analyze an example or their own database live.
"""

from __future__ import annotations

import html
import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from predict import Pipeline, infer_schema, load_inputs, normalize_prediction  # noqa: E402
from normalize import CANONICAL_PATTERNS  # noqa: E402
sys.path.insert(0, str(Path(__file__).parent))
from doc_viewer import doc_viewer  # noqa: E402
from graph_clicks import graph_clicks  # noqa: E402

ASSETS = Path(__file__).parent / "assets"
st.set_page_config(page_title="BSONLens", page_icon=str(ASSETS / "icon.png"), layout="wide")
st.logo(str(ASSETS / "logo.svg"), icon_image=str(ASSETS / "icon.svg"), size="large")

EXAMPLES_DIR = Path(__file__).parent / "examples"
EXAMPLES = {"hard10": "hard10 · data centers (test set)",
            "sample_mflix": "sample_mflix · movies (Atlas)"}
TITLES = {"hard10": "Data centers", "sample_mflix": "Movies"}      # readable name of the examples
NO_PATTERN = "no pattern predicted"                                # a relationship whose field got no pattern
MODELS = {"gemma": "Gemma 4 31B", "haiku": "Claude Haiku 5.5"}
MODELS_SHORT = {"gemma": "Gemma", "haiku": "Haiku"}
MODEL_HEX = {"gemma": "#0a72c2", "haiku": "#bd4b0c"}               # model names on the light page
MODEL_HEX_DARK = {"gemma": "#7cc4ff", "haiku": "#ffab70"}          # and on the dark sidebar
THRESHOLD = 0.51
CONFIRMED = 0.75
ALT_MIN = 0.20
DOCS_PER_COLLECTION = 5
MAX_ARRAY_ITEMS = 20

# pattern colors stay away from green / amber, which are kept for the confidence level
COLOR = {"Embedding": "#2563eb", "Referencing": "#475569", "ExtendedReference": "#7c3aed",
         "Subset": "#db2777", "Array": "#0891b2", "Bucket": "#8b5e34", "Conflict": "#a1a1aa"}
LEVEL_HEX = {"Confirmed": "#16a34a", "Plausible": "#d97706"}
SHORT = {"Embedding": "nested inside", "Referencing": "id of another doc",
         "ExtendedReference": "id + copied fields", "Subset": "a few full copies",
         "Array": "list of values", "Bucket": "grouped measurements"}
DESCRIPTION = {
    "Embedding": "related data nested inside the document",
    "Referencing": "holds the id of a document in another collection",
    "ExtendedReference": "id of another document plus a few copied fields",
    "Subset": "a few full copies of documents of another collection",
    "Array": "a list of plain values",
    "Bucket": "many measurements grouped in one document",
}

st.html("""<style>
  .block-container {max-width: 1600px}
  .st-key-run_btn button:not(:disabled) {background:#6d5df0; border-color:#6d5df0; color:#fff}
  .st-key-run_btn button:not(:disabled):hover {background:#7b6cf4; border-color:#7b6cf4}
  [class*="st-key-card"] {background: #ffffff}
  .stTabs [data-baseweb="tab-list"] {background: transparent}
  .muted {color: #71717a; font-size: 0.92rem}
  .mono {font-family: ui-monospace, SFMono-Regular, Menlo, monospace}
  .field {font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.93rem; font-weight: 600; color:#18181b}
  .pbadge {display:inline-block; padding:1px 8px; border-radius:6px; font-size:0.8rem; font-weight:600; line-height:1.45;
           color: var(--c); background: color-mix(in srgb, var(--c) 10%, white);
           border: 1px solid color-mix(in srgb, var(--c) 28%, white)}
  /* legend */
  .legend {display:flex; flex-wrap:wrap; align-items:center; gap:4px 16px; font-size:0.84rem; color:#52525b}
  .legend i {display:inline-block; width:9px; height:9px; border-radius:2px; margin-right:6px}
  .legend .note {color:#71717a}
  /* summary card: numbers + pattern breakdown */
  .summary {background:#fff; border:1px solid #dedbea; border-radius:10px}
  .stats {display:grid; grid-template-columns: repeat(4, 1fr)}
  .stats div {padding:12px 18px; border-right:1px solid #ecebf3}
  .stats div:last-child {border-right:none}
  .stats b {display:block; font-size:1.5rem; line-height:1.15; font-weight:650; color:#18181b; font-variant-numeric: tabular-nums}
  .stats span {font-size:0.82rem; color:#71717a}
  .chips {display:flex; flex-wrap:wrap; gap:6px; padding:10px 18px; border-top:1px solid #ecebf3}
  .chip {display:inline-flex; align-items:center; gap:6px; border-radius:999px; padding:2px 10px 2px 8px;
         font-size:0.84rem; color:#3f3f46; background: color-mix(in srgb, var(--c) 7%, white)}
  .chip i {width:8px; height:8px; border-radius:50%; background: var(--c)}
  .chip b {color: var(--c); font-variant-numeric: tabular-nums}
  /* pattern cards */
  .chead {display:flex; align-items:baseline; gap:10px; padding:0 0 10px 0; border-bottom:1px solid #ecebf3}
  .cname {font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size:1.1rem; font-weight:700; color:#1e1b4b}
  .prow {display:grid; grid-template-columns: 1fr auto; column-gap:16px; align-items:center;
         border-left:3px solid var(--c); padding:2px 0 2px 12px; margin:12px 0 0 0}
  .prow .left {display:flex; align-items:center; flex-wrap:wrap; gap:8px; min-height:1.6rem}
  .prow .why {grid-column: 1 / -1; color:#52525b; font-size:0.88rem; line-height:1.4; margin-top:2px}
  .prow:first-child {margin-top:0}
  .alt {font-size:0.8rem; color:#71717a}
  .conf {display:inline-flex; align-items:center; gap:8px; white-space:nowrap; font-size:0.82rem; color:#52525b}
  .conf .bar {display:inline-block; width:64px; height:6px; border-radius:3px; background:#ececec; overflow:hidden}
  .conf .bar span {display:block; height:100%}
  .conf .num {font-variant-numeric: tabular-nums; width:2.2em; text-align:right}
  .plaus {color:#b45309; background:#fef3c7; border-radius:5px; padding:0 7px; font-weight:600}
  .opts {font-size:0.84rem; color:#52525b; white-space:nowrap}
  /* key-value list */
  .kv {display:grid; grid-template-columns: max-content 1fr; gap:8px 24px; font-size:0.92rem; margin:0; padding:0}
  .kv .mono {font-size:0.86rem}
  .kv dt {color:#3b3290; font-weight:600}
  .kv dd {margin:0; color:#18181b}
  .kv, .kv dt, .kv dd {margin:0 !important; padding:0 !important}
  .story {background:#fff; border:1px solid #dedbea; border-radius:12px; padding:26px 28px}
  .story h2 {margin:0; padding:0; font-size:1.6rem; line-height:1.3; font-weight:700; color:#16142b; text-wrap:balance}
  .story p {margin:8px 0 0 0; font-size:1.08rem; color:#3f3f46}
  .story p b {color:#5b4bdb}
  /* landing */
  .pgrid {display:grid; grid-template-columns: repeat(3, 1fr); gap:18px 28px}
  .pgrid div {display:flex; flex-direction:column; align-items:flex-start; gap:4px}
  .pgrid span.muted {font-size:0.88rem; color:#3f3f46}
  /* graph side panel */
  .dlist {display:flex; flex-direction:column; gap:8px; margin-bottom:4px; min-width:0}
  .dlist .row {display:grid; grid-template-columns: minmax(0, 1fr) auto; align-items:center; gap:8px;
               border-left:3px solid var(--c); padding-left:10px}
  .dlist .row > span:first-child {display:flex; flex-wrap:wrap; align-items:center; gap:4px 6px; min-width:0}
  .dlist .field {font-size:0.86rem; overflow-wrap:break-word}
  .dlist .muted {font-size:0.86rem}
  .dlist .conf .bar {width:40px}
  .dhead {font-size:0.8rem; font-weight:600; color:#52525b; margin:6px 0 2px 0}
  /* annotated document (mongo shell look) */
  .doc {background:#fff; border:1px solid #dedbea; border-radius:10px; padding:10px 0; overflow-x:auto}
  .ln {display:grid; grid-template-columns: minmax(0, 1fr) 21rem; align-items:center; min-height:1.7rem;
       padding-right:16px; border-left:3px solid transparent}
  details.ln {display:block; padding-right:0}
  details.ln > summary {display:grid; grid-template-columns: minmax(0, 1fr) 21rem; align-items:center; min-height:1.7rem;
       padding-right:16px; cursor:pointer; list-style:none}
  details.ln > summary::-webkit-details-marker {display:none}
  .ln.hit {border-left-color: var(--c); background: color-mix(in srgb, var(--c) 5%, white)}
  .ln.hit:hover, details.ln[open] {background: color-mix(in srgb, var(--c) 9%, white)}
  .doc code {font: 0.84rem/1.55 ui-monospace, SFMono-Regular, Menlo, monospace; color:#71717a; white-space:pre;
             background:none; padding:0; overflow:hidden; text-overflow:ellipsis}
  .doc .k {color:#18181b; font-weight:600} .doc .v {color:#0f766e} .doc .s {color:#a1a1aa}
  .hit .k {color: var(--c)}
  .doc.compact .ln, .doc.compact details.ln > summary {grid-template-columns: minmax(0, 1fr) auto; column-gap:12px}
  .doc.compact .ann .conf, .doc.compact .ann em, .doc.compact .ann .ref {display:none}
  .ann {display:flex; align-items:center; gap:8px; font-size:0.82rem; white-space:nowrap; min-width:0}
  .ann b {color: var(--c); font-weight:700}
  .ann em {font-style:normal; color:#52525b; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size:0.8rem}
  .ann .ref {color:#a1a1aa}
  .ann .conf {margin-left:auto}
  .doc .why {font-size:0.86rem; color:#3f3f46; padding:2px 16px 8px 0; margin-left:0.3rem; line-height:1.4; max-width:62rem}
  .doc .why::before {content:"Why: "; color: var(--c); font-weight:600}
  [class*="st-key-doc_coll"] label p {font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size:0.9rem}
  .hero h1 {font-size:2.6rem; line-height:1.1; margin:0 0 0.6rem 0; letter-spacing:-0.01em}
  .hero p {font-size:1.08rem; color:#3f3f46; margin:0; max-width:30rem; line-height:1.5}
  .plist {display:grid; grid-template-columns: max-content 1fr; gap:8px 14px; align-items:center; font-size:0.88rem; color:#52525b}
  .meta {display:inline-flex; flex-wrap:wrap; gap:6px; align-items:center}
  .meta span {background:#e6e3fa; color:#3b3290; border-radius:6px; padding:2px 9px; font-size:0.8rem;
              font-weight:600; line-height:1.5; font-variant-numeric: tabular-nums; white-space:nowrap}
  .chead {align-items:center !important}
  .plegend {display:grid; grid-template-columns: repeat(2, max-content); gap:6px 32px; white-space:nowrap; margin-top:12px; font-size:0.82rem; color:#3f3f46}
  .plegend i {display:inline-block; width:8px; height:8px; border-radius:2px; margin-right:6px}
  .plegend b {font-weight:600; margin-right:3px}
  .hmeta {display:flex; flex-wrap:wrap; align-items:center; gap:8px 18px; margin:-0.4rem 0 0.4rem 0}
  .meta.counts span {background:#fff; color:#3f3f46; border:1px solid #dedbea; font-weight:500}
  .meta.counts b {color:#16142b; font-weight:700}
  .found {display:flex; flex-wrap:wrap; gap:4px 26px; margin:-0.5rem 0 0.5rem 0; font-size:0.95rem; color:#3f3f46}
  .found b {color:#16142b; font-weight:700; margin-right:5px; font-variant-numeric: tabular-nums}
  .runinfo {font-size:0.9rem; color:#3f3f46; white-space:nowrap}
  .runinfo b {color:#3b3290; font-weight:700}
  .st-key-card_detail {position:relative}
  .found.small {margin:0; font-size:0.9rem}
  .st-key-card_detail .chead {flex-direction:column; align-items:flex-start !important; gap:6px}
  .st-key-graph_close {position:absolute; top:0.6rem; right:0.6rem; z-index:2; width:auto}
  .st-key-card_1 g.node {cursor:pointer; transition:transform .15s ease, filter .15s ease}
  .st-key-card_1 g.node:focus {outline:none}
  .st-key-card_1 g.node:focus-visible path, .st-key-card_1 g.node:focus-visible polygon {stroke:#5b4bdb; stroke-width:3px}
  .st-key-card_1 g.node:hover {transform:translateY(-3px); filter:drop-shadow(0 6px 10px rgba(91,75,219,.30))}
  .st-key-card_1 g.node:hover path, .st-key-card_1 g.node:hover polygon {stroke:#5b4bdb; stroke-width:2px; fill:#f5f3ff}
  /* selection: classes set by graph_clicks.py, so a click shows at once without drawing the graph again */
  .st-key-card_1 g.node.sel path {stroke:#5b4bdb; stroke-width:2.5px; fill:#f5f3ff}
  .st-key-card_1 g.edge {transition:opacity .18s ease}
  .st-key-card_1 g.edge.dim {opacity:.22}
  @media (prefers-reduced-motion: reduce) {.st-key-card_1 g.edge {transition:none} .st-key-card_1 g.node {transition:none} .st-key-card_1 g.node:hover {transform:none}}
  .st-key-graph_row > div:has(.st-key-card_1) {flex:1 1 340px; min-width:0}
  @media (min-width: 641px) and (max-width: 1000px) {          /* the panel wraps below the graph: keep it in view */
    .st-key-graph_row > div:has(> .st-key-card_detail), .st-key-graph_row > .st-key-card_detail {position:sticky; bottom:8px; z-index:5; width:100% !important}
    .st-key-card_detail {width:100% !important; box-shadow:0 -4px 20px rgba(22,20,43,.14)}
  }
  .st-key-landing {flex-wrap:wrap}
  .st-key-landing > div:has(.st-key-land_left) {flex:1 1 340px; min-width:300px}
  .st-key-landing > div:has(.st-key-land_right) {flex:1.35 1 460px; min-width:min(440px, 100%)}
  .ptext {font-size:0.92rem; line-height:1.6; color:#18181b; margin:0}
  .legend i.none {width:14px; height:0; border-radius:0; border-top:2px solid #a1a1aa; vertical-align:middle}
  .rtitle {display:flex; flex-wrap:wrap; align-items:center; gap:4px 12px}
  .rtitle h1 {margin:0; padding:0; font-size:2.25rem; line-height:1.2}
  .stats b {white-space:nowrap}
  @media (max-width: 640px) {
    .stats {grid-template-columns: repeat(2, 1fr)}
    .stats div:nth-child(2n) {border-right:none}
    .stats div:nth-child(-n+2) {border-bottom:1px solid #ecebf3}
    .st-key-card_1 div:has(.stGraphVizChart), .st-key-card_1 .stGraphVizChart {height:auto !important}
    .st-key-card_1 .stGraphVizChart > svg {width:100%; height:auto}
    .st-key-card_1 g.node {scroll-margin-top:80px}
    /* the detail of the clicked collection slides up from the bottom instead of landing below the graph */
    .st-key-card_detail {position:fixed; left:0; right:0; bottom:0; z-index:100; width:auto; max-height:52vh; overflow-y:auto;
                         border-radius:16px 16px 0 0; box-shadow:0 -8px 28px rgba(22,20,43,.18)}
  }
  /* transitions: short, and only in answer to a click */
  @keyframes bl-fade {from {opacity:0}}
  @keyframes bl-side {from {opacity:0; transform:translateX(16px)}}
  @keyframes bl-up {from {transform:translateY(100%)}}
  .stTabs [role="tabpanel"] {animation:bl-fade .22s ease-out}
  .st-key-card_detail {animation:bl-side .24s ease-out}
  @media (max-width: 640px) {.st-key-card_detail {animation:bl-up .26s ease-out}}
  @media (prefers-reduced-motion: reduce) {
    .stTabs [role="tabpanel"], .st-key-card_detail {animation:none}
  }
  .empty {max-width:36rem; margin:12vh auto 0 auto; background:#fff; border:1px solid #dedbea; border-radius:12px; padding:28px 32px}
  .empty h2 {margin:0 0 12px 0; font-size:1.4rem}
  .empty ol {margin:0; padding-left:1.2rem; line-height:1.7; color:#18181b}
  .empty li {margin-bottom:6px}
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


def model_name(m: str) -> str:
    return f"<span style='color:{MODEL_HEX[m]}; font-weight:700'>{MODELS_SHORT[m]}</span>"


def report_md(r: dict, norm: dict, uncertain: list[dict]) -> str:
    """Readable summary of the prediction, for a report or a README."""
    L = [f"# {r['name']}", "",
         f"Predicted by {MODELS[r['model']]} (reasoning {'on' if r['reasoning'] else 'off'}) with BSONLens. "
         f"{len(norm['collections'])} collections, {sum(len(v) for v in norm['fields'].values())} fields, "
         f"{len(norm['relationships'])} relationships.", ""]
    L += ["## Relationships", ""]
    L += [f"- `{x['collection']}.{x['field']}` → `{x['to_collection']}`" for x in norm["relationships"]] or ["None found."]
    for c in norm["collections"]:
        L += ["", f"## {c}", "", f"{len(norm['fields'].get(c, []))} fields.", ""]
        ps = [x for x in norm["patterns"] if x["collection"] == c and x["pattern"] != "Conflict"]
        if ps:
            L += ["| Field | Pattern | Why |", "|---|---|---|"]
            L += [f"| `{x['field']}` | {x['pattern']} | "
                  f"{(x.get('evidence') or '').replace('|', '/').replace(chr(10), ' ')} |" for x in ps]
        else:
            L.append("No pattern: only plain fields.")
        us = [x for x in uncertain if x["collection"] == c]
        if us:
            L += ["", "Uncertain (below the threshold, to check by hand):", ""]
            L += [f"- `{x['field']}`: " + ", ".join(f"{k} {v:.2f}" for k, v in sorted(
                (x.get("scores") or {}).items(), key=lambda kv: -kv[1])[:2]) for x in us]
    return "\n".join(L) + "\n"


def meta(*items: str) -> str:
    """Small tinted tags for secondary info (counts, model, run type) instead of grey text."""
    return "<span class='meta'>" + "".join(f"<span>{i}</span>" for i in items if i) + "</span>"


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


def _ext(v):
    """Extended JSON scalars as the mongo shell shows them."""
    if isinstance(v, dict) and len(v) == 1:
        (k, x), = v.items()
        if k == "$oid":
            return f'ObjectId("{x}")'
        if k == "$date":
            return f'ISODate("{x.get("$numberLong", x) if isinstance(x, dict) else x}")'
        if k in ("$numberLong", "$numberInt", "$numberDouble", "$numberDecimal"):
            return str(x)
    return None


def _scalar(v) -> str:
    if isinstance(v, list):
        s = "[" + ", ".join(_ext(x) or json.dumps(x, ensure_ascii=False, default=str) for x in v) + "]"
    else:
        s = _ext(v) or json.dumps(v, ensure_ascii=False, default=str)
    return html.escape(s if len(s) <= 56 else s[:53] + "…")


def annotated_doc(coll: str, doc: dict, pats: dict, unc: dict, rels: dict, max_lines: int | None = None,
                  compact: bool = False) -> str:
    """One sample document as in the mongo shell, each field with a pattern highlighted and annotated.
    A highlighted line is a <details>: click it to read the model's explanation."""
    lines: list[str] = []

    def ann(key: str, path: str) -> tuple[str, str, str]:
        p = pats.get((coll, key)) or pats.get((coll, path))
        u = unc.get((coll, key)) or unc.get((coll, path))
        t = rels.get((coll, key)) or rels.get((coll, path))
        to = f"<em>→ {t}</em>" if t else ""
        if p and p["pattern"] in COLOR:
            alt = alternative(p["scores"], p["pattern"])
            return (COLOR[p["pattern"]],
                    f"<span class='ann'><b>{p['pattern']}</b>{to}"
                    + (f"<span class='alt'>or {alt[0]} {alt[1]:.2f}</span>" if alt else "")
                    + f"{conf_bar(p['confidence'])}</span>", p["evidence"])
        if u:
            top = sorted(u["scores"].items(), key=lambda kv: -kv[1])[:2]
            opts = (" or ".join(u.get("candidates", [])) if u["pattern"] == "Conflict"
                    else " or ".join(f"{k} {v:.2f}" for k, v in top))
            return ("#a1a1aa", f"<span class='ann'><b>Uncertain</b><span class='alt'>{opts}</span></span>", u["evidence"])
        if t:
            return ("", f"<span class='ann'><span class='ref'>reference</span>{to}</span>", "")
        return ("", "", "")

    def line(depth: int, code: str, key: str = "", path: str = ""):
        c, a, why = ann(key, path) if key else ("", "", "")
        pad = f"padding-left:{depth * 1.35:.2f}rem"
        body = f"<code style='{pad}'>{code}</code>{a}"
        if c and why:
            lines.append(f"<details class='ln hit' style='--c:{c}'><summary>{body}</summary>"
                         f"<div class='why' style='{pad}'>{html.escape(why)}</div></details>")
        else:
            lines.append(f"<div class='ln{' ref' if a else ''}'>{body}</div>")

    def walk(obj: dict, prefix: str, depth: int):
        for k, v in obj.items():
            path = f"{prefix}{k}"
            kk = f"<span class='k'>{html.escape(k)}</span>"
            if isinstance(v, dict) and not _ext(v):
                line(depth, f"{kk}: {{", path, path)
                walk(v, path + ".", depth + 1)
                line(depth, "}")
            elif isinstance(v, list) and v and isinstance(v[0], dict) and not _ext(v[0]):
                line(depth, f"{kk}: [ {{", path + "[]", path)
                walk(v[0], path + "[].", depth + 1)
                line(depth, "} ]" + (f" <span class='s'>+{len(v) - 1} more</span>" if len(v) > 1 else ""))
            else:
                line(depth, f"{kk}: <span class='v'>{_scalar(v)}</span>", path + ("[]" if isinstance(v, list) else ""), path)

    walk(doc, "", 1)
    if max_lines and len(lines) > max_lines:
        lines = lines[:max_lines] + ["<div class='ln'><code style='padding-left:1.35rem'><span class='s'>…</span></code></div>"]
    return f"<div class='doc{' compact' if compact else ''}'>" + "".join(lines) + "</div>"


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
    st.caption("Dear LLM, can you explain my MongoDB database?")

    st.markdown("**1 · Database**")
    source = st.segmented_control("Source", ["Example", "Upload"], default="Example",
                                  label_visibility="collapsed") or "Example"
    if source == "Example":
        example = st.selectbox("Example database", list(EXAMPLES), format_func=EXAMPLES.get)
        doc_files = schema_files = None
    else:
        doc_files = st.file_uploader(
            "Sample documents", type=["bson", "json", "jsonl"], accept_multiple_files=True,
            help="One file per collection: users.bson from mongodump or users.json from mongoexport. "
                 "Or one JSON file {collection: [documents]}.")
        schema_files = st.file_uploader(
            "JSON schema (optional)", type=["json"], accept_multiple_files=True,
            help="{collection: {\"$jsonSchema\": ...}}, or one file per collection. Inferred if missing.")
        st.caption(f"{DOCS_PER_COLLECTION} documents per collection are sent. "
                   "Ids that match across files give a better prediction.")

    st.markdown("**2 · Model**")
    model = st.segmented_control("Model", list(MODELS), default="gemma", required=True, format_func=MODELS_SHORT.get,
                                 label_visibility="collapsed", key="model_pick") or "gemma"
    c = MODEL_HEX_DARK[model]
    st.html(f"<style>.st-key-model_pick button[aria-checked='true'] {{color:{c} !important; border-color:{c} !important}}"
            f".st-key-model_pick button[aria-checked='true'] * {{color:{c} !important}}</style>")
    if model == "haiku":                                    # Haiku always reasons: nothing to choose
        reasoning = st.toggle("Reasoning", value=True, disabled=True, key="reasoning_haiku")
        st.caption("Always on for Haiku.")
    else:
        reasoning = st.toggle("Reasoning", value=True, key="reasoning_gemma")
        st.caption("Gemma is more accurate with reasoning, but slower (about 1 minute, up to 2).")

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
    run = st.button(label, type="primary", width="stretch", icon=":material/play_arrow:", disabled=not can_run,
                    key="run_btn")
    st.caption("Saved prediction, no key needed." if not live else "Live call through OpenRouter.")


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
            with st.status(f"Analyzing **{name}** with {MODELS_SHORT[model]}…", expanded=True) as status:
                st.write(f"{len(samples)} collections, {sum(map(len, samples.values()))} documents"
                         + ("" if schema else " · schema inferred from the documents"))
                st.write("Waiting for the model" + (" (reasoning on: about 1 minute, up to 2)…" if reasoning else "…"))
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
        st.session_state.result_source = source
        st.session_state.pop("pattern_table", None)
    except Exception as e:                                  # noqa: BLE001  shown to the user
        st.error(f"The analysis failed: {str(e)[:400]}", icon=":material/error:")


# ================================================================ landing page
r = st.session_state.get("result")
if r and source == "Upload" and st.session_state.get("result_source") != "Upload":
    r = None                                                # don't pass an example off as the user's database
if not r and source == "Upload":
    with st.container(key="upload_empty", horizontal_alignment="center"):
        st.html("<div class='empty'><h2>Analyze your own database</h2><ol>"
                "<li>Add the sample documents in the sidebar: one <span class='mono'>.bson</span> file per collection "
                "from mongodump, or <span class='mono'>.json</span> from mongoexport.</li>"
                "<li>Paste your OpenRouter API key.</li>"
                "<li>Click <b>Analyze</b>. Gemma with reasoning takes about 1 minute, up to 2.</li></ol></div>")
    st.stop()
if not r:
    ex_name = example if source == "Example" else "hard10"
    demo = load_example(ex_name, model)
    dn = demo["normalized"]
    d_pats = pattern_of(dn)
    d_rels = {(x["collection"], x["field"]): x["to_collection"] for x in dn["relationships"]}
    show = max(dn["collections"], key=lambda c: sum(x["collection"] == c for x in dn["patterns"]))
    with st.container(horizontal=True, gap="large", vertical_alignment="center", key="landing"):
        with st.container(key="land_left"):
            st.html("<div class='hero'><h1>Can you explain my MongoDB database?</h1>"
                    "<p>Give an LLM the schema and a few sample documents. It finds the relationships between "
                    "collections and the data modeling pattern of every field.</p></div>")
            if st.button("Try the example", type="primary", icon=":material/play_arrow:"):
                st.session_state.result = demo
                st.session_state.result_source = "Example"
                st.rerun()
            st.caption(f"Saved prediction of {MODELS_SHORT[model]} on {ex_name}, no key needed. "
                       "Use the sidebar to upload your own.")
        with st.container(key="land_right"):
            st.html("<div class='chead' style='border:none; padding-bottom:6px'>"
                    f"<span class='cname'>{show}</span>" + meta(ex_name, model_name(model)) + "</div>"
                    + annotated_doc(show, demo["samples"][show][0], d_pats, {}, d_rels, max_lines=16, compact=True)
                    + "<div class='plegend'>" + "".join(
                        f"<span><i style='background:{COLOR[p]}'></i><b style='color:{COLOR[p]}'>{p}</b> {SHORT[p]}</span>"
                        for p in CANONICAL_PATTERNS) + "</div>")
    st.stop()


# ================================================================ results
norm = r["normalized"]
pats = pattern_of(norm)
types = field_types(r["schema"] or infer_schema(r["samples"]))
colls = norm["collections"]
n_fields = sum(len(v) for v in norm["fields"].values())
uncertain = norm["below_threshold"] + [p for p in norm["patterns"] if p["pattern"] == "Conflict"]
confident = [p for p in norm["patterns"] if p["pattern"] != "Conflict"]

with st.container(horizontal=True, vertical_alignment="center"):
    title = TITLES.get(r["name"], r["name"])
    st.html(f"<div class='rtitle'><h1>{html.escape(title)}</h1>"
            + (meta(html.escape(r["name"])) if title != r["name"] else "") + "</div>", width="stretch")
    st.html(f"<span class='runinfo'>Predicted by {model_name(r['model'])}, reasoning {'on' if r['reasoning'] else 'off'}, "
            f"{'live run' if r['live'] else 'saved prediction'}</span>", width="content")
    out = {k: v for k, v in norm.items() if k not in ("threshold", "normalize_mode")}
    with st.container(horizontal=True, gap="small", width="content"):
        st.download_button("JSON", json.dumps(out, indent=2, ensure_ascii=False),
                           file_name=f"{r['name']}_prediction.json", mime="application/json",
                           icon=":material/download:", help="Download the prediction as JSON")
        st.download_button("Report", report_md(r, norm, norm["below_threshold"] + [
                               p for p in norm["patterns"] if p["pattern"] == "Conflict"]),
                           file_name=f"{r['name']}_report.md", mime="text/markdown",
                           icon=":material/description:", help="Download a readable summary as Markdown")
st.html("<div class='found'>" + "".join(f"<span><b>{n}</b>{lbl}</span>" for n, lbl in [
    (len(colls), "collections"), (n_fields, "fields"), (len(norm["relationships"]), "relationships"),
    (len(confident), "patterns")] + ([(len(uncertain), "uncertain")] if uncertain else [])) + "</div>")

TAB_DOCS = f":material/data_object: Documents ({len(confident)} patterns)"
tab_graph, tab_docs, tab_info = st.tabs(
    [":material/hub: Graph", TAB_DOCS, ":material/info: Prediction info"], key="main_tabs", on_change="rerun")

# ---------------------------------------------------------------- graph
def _open_docs(coll: str, tab: str):
    st.session_state.doc_coll = coll
    st.session_state.main_tabs = tab


def _graph_pick(name: str | None = None):
    if name is None:
        name = (st.session_state.get("graph_clicks") or {}).get("select")
    st.session_state.graph_sel = name or None


@st.fragment                                                 # a click on the graph reruns only this tab
def graph_tab():
    if st.session_state.get("graph_sel") not in colls:
        st.session_state.graph_sel = None
    sel = st.session_state.graph_sel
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
        dot.append(f'"{c}" [label=<<b>{c}</b><br/><font point-size="12" color="#71717a">{nf.get(c, 0)} fields · '
                   f'{len(r["samples"].get(c, []))} docs</font>{dots(c)}> tooltip="{tooltip(c)}" '
                   f'fillcolor="white" color="#d4d4d8" penwidth=1.2];')
    for rel in norm["relationships"]:
        p = nearest_pattern(pats, rel["collection"], rel["field"])
        color = COLOR.get(p, "#a1a1aa")
        style = "dashed" if p in ("ExtendedReference", "Subset") else "solid"
        dot.append(f'"{rel["collection"]}" -> "{rel["to_collection"]}" [label=< {rel["field"]}<br/>'
                   f'<font color="{color}">{p or NO_PATTERN}</font> > style={style} color="{color}" '
                   f'fontcolor="#18181b" penwidth=1.5 '
                   f'tooltip="{rel["collection"]}.{rel["field"]} → {rel["to_collection"]} ({p or NO_PATTERN})"];')
    dot.append("}")

    row = st.container(horizontal=True, gap="small", key="graph_row")      # the graph stays mounted when the panel opens
    with row:
        with st.container(border=True, key="card_1"):
            st.graphviz_chart("\n".join(dot), width="stretch", height=560,
                              alt=f"{len(colls)} collections and {len(norm['relationships'])} references between them")
            graph_clicks(target="card_1", selected=sel, key="graph_clicks", on_select=_graph_pick)
            st.html("<div class='legend'>" + "".join(
                f"<span><i style='background:{COLOR[p]}'></i>{p}</span>"
                for p in CANONICAL_PATTERNS) +
                (f"<span><i class='none'></i>{NO_PATTERN[0].upper() + NO_PATTERN[1:]}</span>" if any(
                    not nearest_pattern(pats, x["collection"], x["field"]) for x in norm["relationships"]) else "") +
                "<span class='note'>Click a collection for details.</span></div>")
    if sel:
        with row, st.container(border=True, key="card_detail", gap="small", width=310):
            st.button("", icon=":material/close:", key="graph_close", type="tertiary",
                      help="Close", on_click=_graph_pick, args=("",))
            st.html(f"<div class='chead' style='padding-right:28px'><span class='cname'>{sel}</span>"
                    + meta(f"{nf.get(sel, 0)} fields", f"{len(pats_of[sel])} patterns",
                           *([f"{unc_n} uncertain"] if (unc_n := sum(x["collection"] == sel for x in uncertain)) else []))
                    + "</div>")
            parts = []
            if out_rels[sel]:
                parts.append("<div class='dhead'>References</div><div class='dlist'>" + "".join(
                    f"<div><span class='field'>{x['field']}</span> → {x['to_collection']}</div>"
                    for x in out_rels[sel]) + "</div>")
            if in_rels[sel]:
                parts.append("<div class='dhead'>Referenced by</div><div class='dlist'>" + "".join(
                    f"<div>{x['collection']}.<span class='field'>{x['field']}</span></div>"
                    for x in in_rels[sel]) + "</div>")
            st.html("".join(parts) if parts else "<div class='dhead'>No references to or from other collections.</div>")
            if st.button("Open in Documents", type="primary", icon=":material/arrow_forward:", width="stretch",
                         key="open_docs", on_click=_open_docs, args=(sel, TAB_DOCS)):
                st.rerun()                                  # the other tab is outside this fragment


with tab_graph:
    graph_tab()

# ---------------------------------------------------------------- documents
def _goto():
    target = (st.session_state.get("viewer") or {}).get("goto")
    if target:
        st.session_state.doc_coll = target


with tab_docs:
    rels = {(x["collection"], x["field"]): x["to_collection"] for x in norm["relationships"]}
    n_pat = {c: sum(x["collection"] == c for x in confident) for c in colls}
    if st.session_state.get("doc_coll") not in colls:
        st.session_state.doc_coll = colls[0]
    c_sel = st.session_state.doc_coll
    pats_by = {c: sorted((x for x in confident if x["collection"] == c), key=lambda x: CANONICAL_PATTERNS.index(x["pattern"]))
               for c in colls}
    out_n = {c: len({x["to_collection"] for x in norm["relationships"] if x["collection"] == c}) for c in colls}
    in_n = {c: len({x["collection"] for x in norm["relationships"] if x["to_collection"] == c}) for c in colls}
    keep = ("pattern", "confidence", "scores", "evidence", "candidates")
    doc_viewer({
        "collection": c_sel,
        "collections": [{"name": c, "dots": [COLOR[x["pattern"]] for x in pats_by[c]],
                         "title": f"{len(pats_by[c])} patterns · references {out_n[c]} · referenced by {in_n[c]}"}
                        for c in colls],
        "meta": [f"{len(norm['fields'].get(c_sel, []))} fields", f"{n_pat[c_sel]} patterns",
                 f"{len(r['samples'].get(c_sel, []))} sample docs"],
        "docs": r["samples"].get(c_sel, []),
        "patterns": {x["field"]: {k: x.get(k) for k in keep} for x in confident if x["collection"] == c_sel},
        "index": [{"c": c, "f": f, "p": next((x["pattern"] for x in confident if x["collection"] == c and x["field"] == f),
                                           "Uncertain" if any(x["collection"] == c and x["field"] == f for x in uncertain) else "")}
                  for c in colls for f in norm["fields"].get(c, [])],
        "uncertain": {x["field"]: {k: x.get(k) for k in keep} for x in uncertain if x["collection"] == c_sel},
        "refs": {f: t for (c, f), t in rels.items() if c == c_sel},
        "all": {c: r["samples"].get(c, []) for c in colls},
        "types": types.get(c_sel, {}),
        "colors": {p: COLOR[p] for p in CANONICAL_PATTERNS},
        "order": list(CANONICAL_PATTERNS),
        "confirmed": CONFIRMED, "green": LEVEL_HEX["Confirmed"], "amber": LEVEL_HEX["Plausible"],
    }, key="viewer", on_goto=_goto)

# ---------------------------------------------------------------- technical info
with tab_info:
    u = r["usage"]
    n_docs, secs, cost = sum(map(len, r["samples"].values())), u.get("seconds"), u.get("cost_usd")
    line = f"{model_name(r['model'])} read {n_docs} documents and {n_fields} fields"
    line += f" in {secs:.0f} seconds" if secs else ""
    line += f", for ${cost:.4f}" if cost else ""
    per_dollar = int(1 / cost) if cost else 0
    per_dollar = per_dollar // 10 * 10 if per_dollar >= 100 else per_dollar
    st.html(f"<div class='story'><h2>{line}.</h2>"
            + (f"<p>With $1 you could analyze about <b>{per_dollar:,}</b> databases like this one.</p>" if per_dollar > 1 else "")
            + "</div>")
    if uncertain:
        one = len(uncertain) == 1
        st.info(f"{len(uncertain)} field{'' if one else 's'} {'is' if one else 'are'} uncertain: "
                "the model split its score between patterns.", icon=":material/help:")
    with st.container(border=True, key="card_settings"):
        st.markdown("**Settings**")
        st.html("<dl class='kv'>" + "".join(f"<dt>{k}</dt><dd>{v}</dd>" for k, v in [
            ("Model", f"<span class='mono'>{r['slug']}</span> (OpenRouter)"),
            ("Reasoning", "medium" if r["reasoning"] else "off"),
            ("Prompt", "final (pattern definitions)"),
            ("Tokens", f"{u['input_tokens']:,} in, {u['output_tokens']:,} out"
                       if u.get("input_tokens") and u.get("output_tokens") else "not reported"),
            ("Run", "live" if r["live"] else "saved prediction")]) + "</dl>")
    for w in r["warnings"] + r["notes"]:
        st.warning(w, icon=":material/warning:")
    if norm["issues"]:
        with st.expander(f"Fixes applied to the model output ({len(norm['issues'])})"):
            st.write("\n".join(f"- {i}" for i in norm["issues"]))
    with st.expander("Raw model output"):
        st.json(r["raw"], expanded=1)
