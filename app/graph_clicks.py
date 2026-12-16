"""Makes the boxes of an ``st.graphviz_chart`` clickable (Streamlit custom component v2, inline).

The component draws nothing. It finds the graph inside the container with key ``target`` and, when a
collection box is clicked, sends its name to Python as the ``select`` trigger. Hover styling lives in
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
  LATEST.set(card, { setTriggerValue, selected: data.selected });
  card.classList.toggle("has-sel", !!data.selected);
  if (card.dataset.gcBound) return;
  card.dataset.gcBound = "1";
  card.addEventListener("click", (e) => {
    const node = e.target.closest("g.node");
    const cur = LATEST.get(card);
    if (!node || !cur) return;
    const name = (node.querySelector("title") || {}).textContent;
    if (!name) return;
    e.preventDefault();
    cur.setTriggerValue("select", name === cur.selected ? "" : name);
  });
}
export default render;
"""

_HOOK = st.components.v2.component("graph_clicks", html="<span></span>", js=_JS)


def graph_clicks(*, target: str, selected: str | None, key: str, on_select: Callable[[], None]):
    """Mount the click hook for the graph inside the container whose key is ``target``."""
    return _HOOK(data={"target": target, "selected": selected or ""}, key=key, on_select_change=on_select)
