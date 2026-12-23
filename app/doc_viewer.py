"""Interactive sample-document viewer (Streamlit custom component v2, inline).

Shows the sample documents of one collection like the mongo shell, with each field that has a
predicted pattern highlighted. Click a field to see its pattern scores and the model's explanation;
click a referenced collection to jump to it (returned to Python as the ``goto`` trigger).
"""

from __future__ import annotations

from collections.abc import Callable

import streamlit as st

_HTML = "<div class='dv'></div>"

_CSS = """
:host { --mono: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }
.dv { font-family: var(--st-font, sans-serif); color: #18181b; }
.bar { display:flex; align-items:center; gap:6px 16px; flex-wrap:wrap; margin: 0 0 10px 0; }
.step { display:inline-flex; align-items:center; border:1px solid var(--line); border-radius:8px; background:#fff; overflow:hidden }
.step button { border:none; background:none; padding:4px 10px; cursor:pointer; color:#3f3f46; font-size:15px; line-height:1 }
.step button:disabled { color:#d4d4d8; cursor:default }
.step span { font-size:13px; color:#3f3f46; padding:0 4px; font-variant-numeric: tabular-nums; min-width:5.5em; text-align:center }
.chip { display:inline-flex; align-items:center; gap:6px; color:#3f3f46; font-size:12.5px; cursor:pointer; user-select:none }
.chip i { width:8px; height:8px; border-radius:2px; background: var(--c) }
.chip:hover { color:#16142b }
.chip.off { color:#b4b4bd; text-decoration: line-through }
.chip.off i { background:#d4d4d8 }
.ghost { margin-left:auto; border:none; background:none; color:#6b7280; font-size:12.5px; cursor:pointer; padding:4px 2px }
.ghost:hover { color:#18181b }
.wrap { display:grid; grid-template-columns: 10.5rem minmax(0, 1fr) 17rem; gap:14px; align-items:start }
.search { position:relative; margin:0 0 8px }
.search input { width:100%; box-sizing:border-box; border:1px solid var(--line); border-radius:8px; padding:6px 9px; font-size:13px; font-family:inherit; background:#fff; color:#16142b }
.search input:focus { outline:2px solid #5b4bdb; outline-offset:-1px }
.search .res { position:absolute; z-index:5; left:0; top:calc(100% + 4px); width:min(28rem, 80vw); background:#fff; border:1px solid var(--line); border-radius:10px;
               box-shadow:0 8px 24px rgba(22,20,43,.12); display:flex; flex-direction:column; padding:4px }
.search .res:empty { display:none }
.search .res button { display:flex; justify-content:space-between; gap:10px; border:none; background:none; text-align:left; padding:6px 8px; border-radius:6px;
                      cursor:pointer; font: 600 12.5px var(--mono); color:#1e1b4b; box-shadow:none }
.search .res button:hover, .search .res button:focus-visible { background:#efedfd; outline:none }
.search .res .fc { color:#52525b; font-weight:500 }
.search .res button > span { min-width:0; overflow:hidden; text-overflow:ellipsis; white-space:nowrap }
.search .res i { font: 700 11.5px "Source Sans Pro", system-ui, sans-serif; font-style:normal; white-space:nowrap }
.search .none { padding:6px 8px; font-size:12.5px; color:#3f3f46 }
.rail { display:flex; flex-direction:column; gap:2px; padding-top:2px }
.rail button { display:flex; justify-content:space-between; align-items:center; gap:6px; border:none; background:none;
               text-align:left; padding:7px 10px; border-radius:8px; cursor:pointer; font: 600 13px var(--mono); color:#3f3f46;
               box-shadow: inset 3px 0 0 transparent }
.rail button:hover { background:#fff }
.rail button.on { background:#fff; color:#1e1b4b; box-shadow: inset 3px 0 0 #5b4bdb, 0 0 0 1px var(--line) }
.rail .n { font-size:11px; font-weight:700; color:#3b3290; background:#e6e3fa; border-radius:9px; padding:0 7px; line-height:18px; font-family: "Source Sans Pro", system-ui, sans-serif }
.rail .nm { overflow:hidden; text-overflow:ellipsis; white-space:nowrap }
.rail .dots { display:flex; gap:2px; flex-shrink:0 }
.rail .dots i { width:6px; height:6px; border-radius:50% }
.back { display:inline-flex; align-items:center; gap:6px; margin:0 0 8px; border:1px solid #d6d1fb; background:#efedfd; color:#3b3290;
        border-radius:8px; padding:4px 10px; font-size:12.5px; font-weight:600; cursor:pointer }
.back:hover { background:#e6e3fa }
.back code { font: 600 12px var(--mono) }
.refby { margin:8px 0 4px; padding:6px 9px; border-radius:7px; background:#efedfd; color:#3b3290; font-size:12.5px }
.refby code { font: 600 12px var(--mono) }
.gonote { margin-top:6px; font-size:12px; color:#3f3f46 }
.row.flash { animation: flash 1.6s ease-out 1 }
@keyframes flash { 0% { box-shadow: inset 0 0 0 2px #5b4bdb } 100% { box-shadow: inset 0 0 0 1px transparent } }
@media (prefers-reduced-motion: reduce) { .row.flash { animation:none } }
.hd { display:flex; align-items:center; gap:10px; margin:0 0 10px; min-height:30px }
.hd .step { margin-left:auto }
.hd .nm { font: 700 18px var(--mono); color:#1e1b4b }
.hd .meta { display:inline-flex; gap:6px }
.hd .meta span { background:#e6e3fa; color:#3b3290; border-radius:6px; padding:2px 9px; font-size:12.5px; font-weight:600 }
.doc { background:#fff; border:1px solid var(--line); border-radius:12px; padding:10px 0; overflow:hidden }
.row { display:grid; grid-template-columns: minmax(0, 1fr) auto; align-items:center; min-height:26px;
       padding-right:14px; border-left:3px solid transparent; cursor:default }
.row.hit { border-left-color: var(--c); background: color-mix(in srgb, var(--c) 5%, white); cursor:pointer }
.row.hit:hover { background: color-mix(in srgb, var(--c) 10%, white) }
.row.plain:hover { background:#f7f7fa; cursor:pointer }
.row.sel { background: color-mix(in srgb, var(--c, #6b7280) 14%, white) !important; box-shadow: inset 0 0 0 1px color-mix(in srgb, var(--c, #6b7280) 35%, white) }
.row.dim { opacity:.35 }
.row:focus-visible, .chip:focus-visible, .wrap button:focus-visible { outline:2px solid #5b4bdb; outline-offset:-2px; border-radius:4px }
.code { font: 13.2px/1.55 var(--mono); white-space:pre; overflow:hidden; text-overflow:ellipsis; color:#71717a }
.k { color:#18181b; font-weight:600 } .hit .k { color: var(--c) }
.v { color:#0f766e } .v.n { color:#9333ea } .v.b { color:#c2410c } .v.id { color:#0369a1 } .v.d { color:#a16207 }
.tw { display:inline-block; width:14px; color:#71717a; cursor:pointer; text-align:center }
.more { color:#71717a }
.tag { display:flex; align-items:center; gap:7px; font-size:12px; white-space:nowrap }
.tag b { color: var(--c); font-weight:700 }
.tag em { font-style:normal; color:#6b7280; font: 12px var(--mono) }
.tag .cf { width:44px; height:5px; border-radius:3px; background:#ececf2; overflow:hidden }
.tag .cf i { display:block; height:100% }
.tag .cv { font: 11.5px var(--mono); color:#3f3f46; font-variant-numeric: tabular-nums }
.tag .go-i { color: var(--c); font-weight:700; font-size:15px; opacity:.45; transition: opacity .12s, transform .12s }
.row.hit:hover .go-i, .row.hit:focus-visible .go-i, .row.sel .go-i { opacity:1; transform: translateX(2px) }
.panel { position: sticky; top: 8px; background:#fff; border:1px solid var(--line); border-radius:12px; padding:14px 16px }
.panel .empty { color:#3f3f46; font-size:13.5px; line-height:1.5 }
.panel .path { font: 700 14px var(--mono); color:#1e1b4b; word-break: break-all }
.panel .type { font: 12px var(--mono); color:#71717a; margin:2px 0 10px }
.panel .badge { display:inline-block; padding:1px 9px; border-radius:6px; font-size:12.5px; font-weight:700; color: var(--c);
                background: color-mix(in srgb, var(--c) 10%, white); border:1px solid color-mix(in srgb, var(--c) 28%, white) }
.panel .lvl { font-size:12px; margin-left:6px; font-weight:600 }
.panel h4 { margin:14px 0 6px; font-size:12px; color:#52525b; font-weight:600 }
.sc { display:grid; grid-template-columns: 8.2rem 1fr 2.4rem; align-items:center; gap:8px; font-size:12.5px; color:#3f3f46; margin:3px 0 }
.sc .t { height:6px; border-radius:3px; background:#ececf2; overflow:hidden } .sc .t i { display:block; height:100% }
.sc .n { text-align:right; font-variant-numeric: tabular-nums; color:#71717a }
.why { font-size:13.5px; line-height:1.5; color:#27272a }
.go { margin-top:12px; display:inline-flex; align-items:center; gap:6px; border:1px solid var(--line); background:#fff; border-radius:8px;
      padding:5px 10px; font-size:13px; cursor:pointer; color:#3f3f46 }
.go:hover { border-color:#a5a3c9; color:#18181b }
.go code { font: 600 12.5px var(--mono); color:#1e1b4b }
@media (max-width: 1000px) { .wrap { grid-template-columns: 1fr } .panel { position: static } .rail { flex-direction:row; flex-wrap:wrap } .search { flex:1 0 100% } }
.panel .x { display:none }
/* transitions: only on the part that changed (classes set by render) */
@keyframes dv-fade { from { opacity:0 } }
@keyframes dv-side { from { opacity:0; transform:translateX(10px) } }
@keyframes dv-up { from { transform:translateY(100%) } }
@keyframes dv-grow { from { transform:scaleX(0) } }
.doc.in, .hd.in { animation: dv-fade .22s ease-out }
.panel.in { animation: dv-side .2s ease-out }
.panel.in .sc .t i { transform-origin:left; animation: dv-grow .4s ease-out }
@media (max-width: 1000px) {
  /* one column: the detail is a sheet at the bottom of the screen, not below a long document */
  .panel:not(.has-sel) { display:none }
  .panel.has-sel { position:sticky; bottom:0; top:auto; z-index:100; max-height:50vh; overflow-y:auto;
                   border-radius:16px 16px 0 0; box-shadow:0 -8px 28px rgba(22,20,43,.18) }
  .panel .path { padding-right:36px }
  .panel .x { display:block; position:absolute; top:6px; right:8px; width:40px; height:40px; border:none; background:none;
              font-size:24px; line-height:1; color:#3f3f46; cursor:pointer }
}
@media (max-width: 640px) { .panel.has-sel { position:fixed; left:0; right:0 } }
@media (max-width: 1000px) { .panel.in { animation:none } .panel.in.opening { animation: dv-up .26s ease-out } }
@media (prefers-reduced-motion: reduce) { .doc.in, .hd.in, .panel.in, .panel.in.opening, .panel.in .sc .t i { animation:none } }
"""

_JS = """
const STATE = new WeakMap();
const NAV = new WeakMap();   // per viewer: {stack: [origin states], pending: state to apply on arrival}

function render(component) {
  const { data, parentElement, setTriggerValue } = component;
  const root = parentElement.querySelector(".dv");
  if (!root || !data) return;
  let s = STATE.get(parentElement);
  let nav = NAV.get(parentElement);
  if (!nav) { nav = { stack: [], pending: null }; NAV.set(parentElement, nav); }
  if (!s || s.coll !== data.collection) {
    s = { coll: data.collection, doc: 0, sel: null, closed: new Set(), off: new Set() };
    const pd = nav.pending;
    if (pd && pd.coll === data.collection) {
      Object.assign(s, { doc: pd.doc || 0, sel: pd.sel || null, closed: new Set(pd.closed || []), off: new Set(pd.off || []), flash: pd.sel, from: pd.from ? { key: pd.sel, ref: pd.from } : null });
    } else nav.stack = [];                                   // reached by the rail: a new trail
    nav.pending = null;
    STATE.set(parentElement, s);
  }
  root.style.setProperty("--line", data.line || "#dedbea");
  const docs = data.docs || [];
  const P = data.patterns || {}, U = data.uncertain || {}, R = data.refs || {}, T = data.types || {}, C = data.colors || {};
  const ORDER = data.order || Object.keys(C);
  const esc = (x) => String(x).replace(/[&<>"']/g, (m) => ({"&":"&amp;","<":"&lt;",">":"&gt;","\\"":"&quot;","'":"&#39;"}[m]));
  // key -> values, with the same keys the rows use (a.b, a[], a[].b)
  const flat = (obj, prefix, out) => {
    for (const [k, v] of Object.entries(obj || {})) {
      const path = prefix + k;
      const isObj = v && typeof v === "object" && !Array.isArray(v) && !ext(v);
      if (isObj) flat(v, path + ".", out);
      else if (Array.isArray(v)) {
        const objs = v.filter((x) => x && typeof x === "object" && !Array.isArray(x) && !ext(x));
        if (objs.length) objs.forEach((x) => flat(x, path + "[].", out));
        else (out[path + "[]"] = out[path + "[]"] || []).push(...v.map((x) => JSON.stringify(x)));
      } else (out[path] = out[path] || []).push(JSON.stringify(v));
    }
    return out;
  };
  // where the referenced value lives in the target collection's sample documents
  const findTarget = (refKey, target) => {
    const src = flat(docs[s.doc], "", {});
    const vals = src[refKey] || src[refKey + "[]"] || src[refKey.replace(/\\[\\]$/, "")] || [];
    if (!vals.length) return null;
    const tdocs = (data.all || {})[target] || [];
    for (const pref of [true, false]) {
      for (let j = 0; j < tdocs.length; j++) {
        const f = flat(tdocs[j], "", {});
        for (const [k, vs] of Object.entries(f)) {
          if ((k === "_id") !== pref) continue;
          if (vs.some((x) => vals.includes(x))) return { doc: j, key: k };
        }
      }
    }
    return { doc: 0, key: null, missing: true };
  };
  const ext = (v) => {
    if (v && typeof v === "object" && !Array.isArray(v)) {
      const ks = Object.keys(v);
      if (ks.length === 1) {
        if (ks[0] === "$oid") return ["id", `ObjectId("${v.$oid}")`];
        if (ks[0] === "$date") { const d = v.$date; return ["d", `ISODate("${typeof d === "object" ? (d.$numberLong ?? JSON.stringify(d)) : d}")`]; }
        if (/^\\$number/.test(ks[0])) return ["n", String(v[ks[0]])];
      }
    }
    return null;
  };
  const scal = (v) => {
    const e = ext(v); if (e) return `<span class="v ${e[0]}">${esc(e[1])}</span>`;
    if (typeof v === "number") return `<span class="v n">${v}</span>`;
    if (typeof v === "boolean" || v === null) return `<span class="v b">${v}</span>`;
    let t = JSON.stringify(v); if (t.length > 70) t = t.slice(0, 67) + "…\\"";
    return `<span class="v">${esc(t)}</span>`;
  };
  const inline = (arr) => {
    let out = "[" + arr.map((x) => { const e = ext(x); return e ? e[1] : JSON.stringify(x); }).join(", ") + "]";
    if (out.length > 72) out = out.slice(0, 69) + "…]";
    return `<span class="v">${esc(out)}</span>`;
  };
  const info = (path, key) => {
    const p = P[key] || P[path];
    if (p) return { kind: "p", c: C[p.pattern], p };
    const u = U[key] || U[path];
    if (u) return { kind: "u", c: "#9ca3af", p: u };
    return null;
  };
  const tag = (path, key) => {
    const i = info(path, key), t = R[key] || R[path];
    const to = t ? `<em>→ ${esc(t)}</em>` : "";
    if (!i) return t ? `<span class="tag" style="color:#71717a">reference ${to}</span>` : "";
    if (i.kind === "u") return `<span class="tag" style="--c:${i.c}"><b>Uncertain</b></span>`;
    const lv = i.p.confidence >= data.confirmed ? data.green : data.amber;
    return `<span class="tag" style="--c:${i.c}"><b>${i.p.pattern}</b>${to}<span class="go-i">›</span></span>`;
  };
  const lines = [];
  const pad = (d) => `padding-left:${12 + d * 20}px`;
  const row = (depth, html, key, path, tw) => {
    const i = key ? info(path, key) : null;
    const hidden = i && i.kind === "p" && s.off.has(i.p.pattern);
    const cls = i && !hidden ? "row hit" : (key ? "row plain" : "row");
    const st = i && !hidden ? `--c:${i.c}` : "";
    lines.push(`<div class="${cls}${hidden ? " dim" : ""}${s.sel === (key || null) && key ? " sel" : ""}${key && s.flash === key ? " flash" : ""}" style="${st}" data-key="${key ? esc(key) : ""}" data-path="${esc(path || "")}"${key ? ' tabindex="0" role="button"' : ""}>`
      + `<span class="code" style="${pad(depth)}">${tw || ""}${html}</span>${key && !hidden ? tag(path, key) : ""}</div>`);
  };
  const walk = (obj, prefix, depth) => {
    for (const [k, v] of Object.entries(obj)) {
      const path = prefix + k, kk = `<span class="k">${esc(k)}</span>`;
      const isObj = v && typeof v === "object" && !Array.isArray(v) && !ext(v);
      const isArrObj = Array.isArray(v) && v.length && v[0] && typeof v[0] === "object" && !Array.isArray(v[0]) && !ext(v[0]);
      if (isObj) {
        const open = !s.closed.has(path);
        row(depth, `${kk}: ${open ? "{" : "{ <span class='more'>…</span> }"}`, path, path, `<span class="tw" data-tw="${esc(path)}">${open ? "▾" : "▸"}</span>`);
        if (open) { walk(v, path + ".", depth + 1); row(depth, "<span class='tw'></span>}"); }
      } else if (isArrObj) {
        const key = path + "[]", open = !s.closed.has(key);
        row(depth, `${kk}: ${open ? "[" : `[ <span class='more'>${v.length} items</span> ]`}`, key, path, `<span class="tw" data-tw="${esc(key)}">${open ? "▾" : "▸"}</span>`);
        if (open) {
          v.forEach((item, j) => {
            const ik = `${key}#${j}`, iopen = j === 0 ? !s.closed.has(ik) : s.closed.has("+" + ik);
            row(depth + 1, iopen ? "{" : `{ <span class='more'>…</span> }  <span class='more'>item ${j + 1}</span>`, null, null,
                `<span class="tw" data-tw="${j === 0 ? esc(ik) : "+" + esc(ik)}">${iopen ? "▾" : "▸"}</span>`);
            if (iopen) { walk(item, key + ".", depth + 2); row(depth + 1, "<span class='tw'></span>}"); }
          });
          row(depth, "<span class='tw'></span>]");
        }
      } else if (Array.isArray(v)) {
        row(depth, `<span class="tw"></span>${kk}: ${inline(v)}`, path + "[]", path);
      } else {
        row(depth, `<span class="tw"></span>${kk}: ${scal(v)}`, path, path);
      }
    }
  };
  if (docs.length) walk(docs[s.doc] || {}, "", 0);

  // panel
  let panel;
  const selInfo = s.sel ? (P[s.sel] || U[s.sel]) : null;
  if (!s.sel) {
    panel = `<div class="empty">Click a field to see its pattern scores and the model's explanation.<br><br>Colored fields have a predicted pattern; ▸ and ▾ fold nested objects and arrays.</div>`;
  } else {
    const base = s.sel.replace(/\\[\\]$/, "");
    const rk = R[s.sel] ? s.sel : R[base] ? base : (Object.keys(R).find((k) => k.startsWith(base + ".") || k.startsWith(base + "[]")) || null);
    const t = rk ? R[rk] : undefined;
    const hit = t ? findTarget(rk, t) : null;
    const type = T[s.sel] || T[s.sel.replace(/\\[\\]$/, "")] || "";
    panel = `<div class="path">${esc(s.sel)}</div><div class="type">${esc(type)}</div>`
      + (s.from && s.from.key === s.sel ? `<div class="refby">Referenced by <code>${esc(s.from.ref)}</code></div>` : "");
    if (selInfo) {
      const unc = !P[s.sel];
      const c = unc ? "#6b7280" : C[selInfo.pattern];
      const lv = selInfo.confidence >= data.confirmed ? ["Confirmed", data.green] : ["Plausible", data.amber];
      panel += unc ? `<span class="badge" style="--c:${c}">Uncertain</span>`
                   : `<span class="badge" style="--c:${c}">${selInfo.pattern}</span>`;
      const sc = Object.entries(selInfo.scores || {}).sort((a, b) => b[1] - a[1]);
      panel += `<h4>Scores</h4>` + sc.map(([k, v]) => `<div class="sc"><span>${k}</span><span class="t"><i style="width:${Math.round(v*100)}%;background:${C[k] || "#a1a1aa"}"></i></span><span class="n">${v.toFixed(2)}</span></div>`).join("");
      panel += `<h4>Why</h4><div class="why">${esc(selInfo.evidence || "")}</div>`;
    } else {
      panel += `<div class="empty">No pattern: a plain field.</div>`;
    }
    if (t) panel += `<button class="go" data-go="${esc(t)}" data-gdoc="${hit ? hit.doc : 0}" data-gkey="${hit && hit.key ? esc(hit.key) : ""}" data-gfrom="${esc(s.coll + "." + rk)}">`
      + (hit && hit.key ? `Open <code>${esc(t)}.${esc(hit.key)}</code>` : `Open <code>${esc(t)}</code>`) + `</button>`
      + (hit && hit.key ? `<div class="gonote">Referenced value found in document ${hit.doc + 1} of ${esc(t)}.</div>`
                        : `<div class="gonote">The referenced document is not among the sample documents.</div>`);
  }

  // what changed since the last render: only that part is animated
  const last = nav.last || {};
  const newDoc = last.coll !== s.coll || last.doc !== s.doc, newSel = !!s.sel && (last.sel !== s.sel || last.coll !== s.coll);
  const opening = newSel && !last.sel;
  nav.last = { coll: s.coll, doc: s.doc, sel: s.sel };

  const present = ORDER.filter((p) => Object.values(P).some((x) => x.pattern === p));
  root.innerHTML =
    `<div class="wrap"><nav class="rail"><div class="search"><input type="search" placeholder="Find a field" aria-label="Find a field in any collection" value="${esc(s.q || "")}"><div class="res"></div></div>`
    + (data.collections || []).map((c) => `<button class="${c.name === data.collection ? "on" : ""}" data-coll="${esc(c.name)}" title="${esc(c.title || "")}"><span class="nm">${esc(c.name)}</span>${(c.dots || []).length ? `<span class="n" title="${(c.dots || []).length} patterns">${(c.dots || []).length}</span>` : ""}</button>`).join("")
    + `</nav><div class="mid">`
    + (nav.stack.length ? (() => { const o = nav.stack[nav.stack.length - 1];
        return `<button class="back" data-back="1">← Back to <code>${esc(o.coll)}${o.sel ? "." + esc(o.sel) : ""}</code></button>`; })() : "")
    + `<div class="hd${last.coll !== s.coll ? " in" : ""}"><span class="nm" title="${esc((data.meta || []).join(" · "))}">${esc(data.collection)}</span>`
    + (docs.length > 1 ? `<span class="step"><button data-step="-1" ${s.doc === 0 ? "disabled" : ""} aria-label="Previous document">‹</button><span>Doc ${s.doc + 1} of ${docs.length}</span><button data-step="1" ${s.doc === docs.length - 1 ? "disabled" : ""} aria-label="Next document">›</button></span>` : "")
    + `</div><div class="bar">`
    + present.map((p) => `<span class="chip${s.off.has(p) ? " off" : ""}" style="--c:${C[p]}" data-chip="${p}" role="button" tabindex="0" aria-pressed="${!s.off.has(p)}" title="Click to hide or show"><i></i>${p}</span>`).join("")
    + `<button class="ghost" data-fold="1">${s.closed.size ? "Expand all" : "Collapse all"}</button></div>`
    + `<div class="doc${newDoc ? " in" : ""}">${lines.join("")}</div></div><div class="panel${s.sel ? " has-sel" : ""}${newSel ? " in" : ""}${opening ? " opening" : ""}">${s.sel ? '<button class="x" data-close="1" aria-label="Close">×</button>' : ""}${panel}</div></div>`;
  if (s.flash) {
    const n = root.querySelector(`.row[data-key="${CSS.escape(s.flash)}"]`);
    if (n) { n.scrollIntoView({ block: "center", behavior: "smooth" }); n.focus({ preventScroll: true }); }
    s.flash = null;
  }

  // field search across all collections
  const inp = root.querySelector(".search input"), res = root.querySelector(".search .res");
  const showRes = () => {
    const q = (inp.value || "").trim().toLowerCase(); s.q = inp.value;
    if (!q) { res.innerHTML = ""; return; }
    const hits = (data.index || []).filter((x) => x.f.toLowerCase().includes(q)).slice(0, 12);
    res.innerHTML = hits.length ? hits.map((x) =>
      `<button data-find="${esc(x.c)}" data-fkey="${esc(x.f)}"><span><span class="fc">${esc(x.c)}.</span>${esc(x.f)}</span>`
      + (x.p ? `<i style="color:${x.p === "Uncertain" ? "#52525b" : C[x.p]}">${esc(x.p)}</i>` : "") + `</button>`).join("")
      : `<div class="none">No field matches.</div>`;
  };
  inp.oninput = showRes;
  inp.onkeydown = (e) => { if (e.key === "Escape") { inp.value = ""; showRes(); } if (e.key === "ArrowDown") { const b = res.querySelector("button"); if (b) { e.preventDefault(); b.focus(); } } };
  if (s.q) showRes();
  const docWith = (coll, key) => {
    const ds = (data.all || {})[coll] || [];
    for (let j = 0; j < ds.length; j++) {
      const f = flat(ds[j], "", {});
      if (Object.keys(f).some((k) => k === key || k.startsWith(key + ".") || k.startsWith(key + "[]") || k + "[]" === key)) return j;
    }
    return 0;
  };
  const rerender = () => {
    const a = parentElement.ownerDocument.activeElement, f = root.contains(a) || (parentElement.getRootNode().activeElement && root.contains(parentElement.getRootNode().activeElement));
    const fe = f ? (root.contains(a) ? a : parentElement.getRootNode().activeElement) : null;
    s.focus = fe ? (fe.dataset.path ? `[data-path="${CSS.escape(fe.dataset.path)}"]` : fe.dataset.chip ? `[data-chip="${fe.dataset.chip}"]`
                   : fe.dataset.step ? `[data-step="${fe.dataset.step}"]` : fe.dataset.fold ? "[data-fold]" : null) : null;
    STATE.set(parentElement, s); render(component);
    if (s.focus) { const n = root.querySelector(s.focus); if (n) n.focus(); }
  };
  root.onkeydown = (e) => {
    const el = e.target.closest(".row[data-key],[data-chip]");
    if (!el || !root.contains(el)) return;
    if (e.key === "Enter" || e.key === " ") { e.preventDefault(); el.click(); }
    else if ((e.key === "ArrowLeft" || e.key === "ArrowRight") && el.querySelector("[data-tw]")) {
      e.preventDefault(); el.querySelector("[data-tw]").click();
    }
  };
  root.onclick = (e) => {
    const el = e.target.closest("[data-find],[data-coll],[data-tw],[data-step],[data-chip],[data-fold],[data-go],[data-back],[data-close],.row[data-key]");
    if (!el || !root.contains(el)) return;
    if (el.dataset.find) {
      const c = el.dataset.find, k = el.dataset.fkey, d = docWith(c, k);
      s.q = "";
      if (c === s.coll) { s.doc = d; s.sel = k; s.flash = k; s.closed.clear(); rerender(); return; }
      nav.stack.push({ coll: s.coll, doc: s.doc, sel: s.sel, closed: [...s.closed], off: [...s.off] });
      nav.pending = { coll: c, doc: d, sel: k };
      setTriggerValue("goto", c); return;
    } else if (el.dataset.coll) {
      if (el.dataset.coll !== data.collection) setTriggerValue("goto", el.dataset.coll);
      return;
    } else if (el.dataset.tw !== undefined && el.dataset.tw !== "") {
      const k = el.dataset.tw; s.closed.has(k) ? s.closed.delete(k) : s.closed.add(k);
    } else if (el.dataset.step) {
      s.doc = Math.max(0, Math.min(docs.length - 1, s.doc + Number(el.dataset.step))); s.closed.clear();
    } else if (el.dataset.chip) {
      const p = el.dataset.chip; s.off.has(p) ? s.off.delete(p) : s.off.add(p);
    } else if (el.dataset.fold) {
      if (s.closed.size) s.closed.clear();
      else root.querySelectorAll("[data-tw]").forEach((t) => { if (t.dataset.tw && !t.dataset.tw.startsWith("+")) s.closed.add(t.dataset.tw); });
    } else if (el.dataset.go) {
      nav.stack.push({ coll: s.coll, doc: s.doc, sel: s.sel, closed: [...s.closed], off: [...s.off] });
      nav.pending = { coll: el.dataset.go, doc: Number(el.dataset.gdoc || 0), sel: el.dataset.gkey || null, from: el.dataset.gfrom };
      setTriggerValue("goto", el.dataset.go); return;
    } else if (el.dataset.back) {
      const o = nav.stack.pop(); if (!o) return;
      nav.pending = o; setTriggerValue("goto", o.coll); return;
    } else if (el.dataset.close) {
      s.sel = null;
    } else if (el.dataset.key) {
      s.sel = s.sel === el.dataset.key ? null : el.dataset.key;
    }
    rerender();
    // keep the clicked row above the bottom sheet
    const sheet = root.querySelector(".panel.has-sel"), on = root.querySelector(".row.sel");
    if (sheet && on && el.dataset.key && window.matchMedia("(max-width: 1000px)").matches
        && on.getBoundingClientRect().bottom > sheet.getBoundingClientRect().top) on.scrollIntoView({ block: "center", behavior: "smooth" });
  };
}
export default render;
"""

_VIEWER = st.components.v2.component("doc_viewer", html=_HTML, css=_CSS, js=_JS)


def doc_viewer(data: dict, *, key: str, on_goto: Callable[[], None] | None = None):
    """Mount the viewer. ``data`` keys: collection, collections (rail: name, dots, title), meta, docs, patterns,
    uncertain, refs, types, colors, order, confirmed, green, amber, line."""
    return _VIEWER(data=data, key=key, on_goto_change=on_goto or (lambda: None))
