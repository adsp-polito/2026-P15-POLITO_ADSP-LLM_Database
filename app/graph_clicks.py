"""Makes the boxes of an ``st.graphviz_chart`` clickable (Streamlit custom component v2, inline).

The component draws nothing. It finds the graph inside the container with key ``target`` and, when a
collection box is clicked, sends its name to Python as the ``select`` trigger. It also re-centers the graph labels. Hover styling lives in
the app CSS (``.st-key-<target> g.node``).
"""

from __future__ import annotations

from collections.abc import Callable

import streamlit as st

_JS = r"""
const LATEST = new WeakMap();

function render(component) {
  const { data, setTriggerValue } = component;
  const card = document.querySelector(".st-key-" + data.target);
  if (!card) return;
  // show the selection on the drawn graph: the box, and the arrows that touch it
  const show = (name) => {
    card.querySelectorAll("g.node").forEach((n) => n.classList.toggle("sel", !!name && n.querySelector("title").textContent === name));
    card.querySelectorAll("g.edge").forEach((n) => n.classList.toggle("dim", !!name && !n.querySelector("title").textContent.split("->").includes(name)));
  };
  LATEST.set(card, { setTriggerValue, selected: data.selected });
  show(data.selected);
  card.classList.toggle("has-sel", !!data.selected);
  if (card.dataset.gcBound) return;
  card.dataset.gcBound = "1";
  const pick = (node, e) => {
    const cur = LATEST.get(card);
    const name = node && (node.querySelector("title") || {}).textContent;
    if (!cur || !name) return;
    e.preventDefault();
    card.dataset.gcFocus = name;
    // on a phone the detail covers the lower half: bring the box above it
    if (window.innerWidth <= 640 && name !== cur.selected) node.scrollIntoView({ block: "start", behavior: "smooth" });
    const next = name === cur.selected ? "" : name;
    show(next);
    LATEST.set(card, { ...cur, selected: next });
    cur.setTriggerValue("select", next);
  };
  // graphviz guesses the text widths, so labels end up off-center in the boxes and over the arrows: place them again
  const rowsOf = (g) => {
    const rows = {};
    g.querySelectorAll("text").forEach((t) => {
      if (t.textContent.trim()) (rows[t.getAttribute("y")] = rows[t.getAttribute("y")] || []).push(t);
      t.textContent = t.textContent.trim();
    });
    return Object.values(rows);
  };
  const center = (rows, cx) => rows.forEach((ts) => {
    const xs = ts.map((t) => Number(t.getAttribute("x")));
    const dx = cx - (Math.min(...xs) + Math.max(...xs)) / 2;
    ts.forEach((t, i) => { t.setAttribute("x", xs[i] + dx); t.setAttribute("text-anchor", "middle"); });
  });
  const width = (t) => { try { return t.getBBox().width || t.textContent.length * 5.5; } catch { return t.textContent.length * 5.5; } };
  const place = () => {
    card.querySelectorAll("g.node:not([data-placed])").forEach((n) => {
      const shape = n.querySelector("path");
      if (!shape) return;
      n.dataset.placed = "1";
      const xs = [...shape.getAttribute("d").matchAll(/(-?[\d.]+),-?[\d.]+/g)].map((m) => Number(m[1]));
      center(rowsOf(n), (Math.min(...xs) + Math.max(...xs)) / 2);
    });
    card.querySelectorAll("g.edge:not([data-placed])").forEach((n) => {
      n.dataset.placed = "1";
      const rows = rowsOf(n);
      if (!rows.length) return;
      const left = Math.min(...rows.flat().map((t) => Number(t.getAttribute("x")))) + 7;
      center(rows, left + Math.max(...rows.flat().map(width)) / 2);
    });
  };
  // boxes are keyboard-reachable buttons; the graph re-renders, so mark nodes whenever the SVG changes
  const mark = () => card.querySelectorAll("g.node").forEach((n) => {
    if (n.getAttribute("tabindex") === "0") return;
    const name = (n.querySelector("title") || {}).textContent || "";
    n.setAttribute("tabindex", "0"); n.setAttribute("role", "button");
    n.setAttribute("aria-label", "Show details of " + name);
    if (card.dataset.gcFocus === name) n.focus({ preventScroll: true });
  });
  new MutationObserver(() => { place(); mark(); show((LATEST.get(card) || {}).selected); }).observe(card, { childList: true, subtree: true });
  place();
  mark();
  card.addEventListener("click", (e) => pick(e.target.closest("g.node"), e));
  card.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") pick(e.target.closest("g.node"), e);
  });
}
export default render;
"""

_HOOK = st.components.v2.component("graph_clicks", html="<span></span>", js=_JS)


def graph_clicks(*, target: str, selected: str | None, key: str, on_select: Callable[[], None]):
    """Mount the click hook for the graph inside the container whose key is ``target``."""
    return _HOOK(data={"target": target, "selected": selected or ""}, key=key, on_select_change=on_select)
