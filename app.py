from contextlib import nullcontext
from html import escape
import json
import os
from pathlib import Path
import re
from threading import Lock
from time import perf_counter
from urllib.parse import urlsplit

import streamlit as st
from threadpoolctl import threadpool_limits
import torch

from chunking.build import LIBRARIES
from evaluation.final_test import build_cascade, load_config
from evaluation.final_validation import CUTOFF, GOLD, SEED
from parsers.utils import DATA
from reproduce import BM25_CONFIGS, find_corpus, load_bm25, load_cached_index, load_ivf
from retrieval.dense import DenseRetrieval


TOP_K = 10


@st.cache_resource(show_spinner=False)
def load_corpus():
    golden = json.loads((GOLD / "manifest.json").read_text(encoding="utf-8"))
    data_dir = Path(os.environ.get("SEARCH_DATA_DIR", DATA))
    cached = find_corpus(data_dir, golden)
    if cached is None:
        raise FileNotFoundError("corpus")
    return cached


@st.cache_resource(show_spinner=False)
def load_index(name):
    folder, corpus = load_corpus()
    if name in BM25_CONFIGS:
        file, tokenizer, b = BM25_CONFIGS[name]
        cached = load_cached_index(folder, file, lambda path: load_bm25(path, corpus, tokenizer, b))
    else:
        cached = load_cached_index(folder, "dense.zip", lambda path: DenseRetrieval.load(
            path, corpus=corpus, device="cpu",
        ))
    if cached is None:
        raise FileNotFoundError(name)
    index, _ = cached
    return index


@st.cache_resource(show_spinner=False)
def load_final():
    cfg = load_config()["config"]
    folder, _ = load_corpus()
    dense = load_index("Dense Exact")
    ivf = None
    if cfg["backend"] == "ivf":
        cached = load_cached_index(
            folder, f'ivf/ivf_{cfg["nlist"]}_{SEED}.npz', lambda path: load_ivf(path, dense, cfg),
        )
        if cached is None:
            raise FileNotFoundError("IVF")
        ivf, _ = cached
    torch.set_num_threads(4)
    return build_cascade(load_index("BM25 optimized"), dense, ivf, cfg), Lock()


def search(query, algorithm):
    if algorithm == "Final":
        index, lock = load_final()
    else:
        index, lock = load_index(algorithm), nullcontext()

    with lock:
        limits = threadpool_limits(limits=1, user_api="blas") if algorithm == "Final" else nullcontext()
        with limits:
            start = perf_counter()
            hits = index.search(query, CUTOFF)[:TOP_K]
            return hits, (perf_counter() - start) * 1000


def render_excerpt(text, kind):
    if kind in {"code", "signature"}:
        st.code(text, language="bash" if text.lstrip().startswith("$ ") else "python")
        return

    blocks = text.split("\n\n")
    prose = []
    for block in blocks:
        if re.match(r"\s*(>>> |from \S+ import |import \S+|(?:async )?def \w+\(|class \w+[(:])", block):
            if prose:
                st.html('<div class="doc-excerpt">' + escape("\n\n".join(prose)) + "</div>")
                prose.clear()
            st.code(block, language="python")
        else:
            prose.append(block)
    if prose:
        st.html('<div class="doc-excerpt">' + escape("\n\n".join(prose)) + "</div>")


def render_result(chunk):
    title = chunk["title"]
    path = dict.fromkeys(heading for heading in chunk["heading_path"] if heading.strip() and heading != title)
    source = LIBRARIES[chunk["source"]]
    raw = chunk["raw_text"]
    kind = chunk["chunk_type"]
    lines = raw.splitlines(keepends=True)
    if kind in {"code", "signature"}:
        preview = "".join(lines[:10])
    else:
        preview = "".join(lines[:6])
        if len(preview) > 400:
            preview = preview[:400].rsplit(" ", 1)[0].rstrip()
    shortened = preview != raw
    url = chunk["url"]

    with st.container(gap=None):
        st.caption(" · ".join([source, " / ".join(path)] if path else [source]))
        if urlsplit(url).scheme in {"http", "https"}:
            heading = f'<a href="{escape(url)}" target="_blank" rel="noopener noreferrer">{escape(title)}</a>'
        else:
            heading = escape(title)
        st.html(f'<h2 class="doc-title">{heading}</h2>')
        render_excerpt(preview + ("…" if shortened and kind not in {"code", "signature"} else ""), kind)
        if shortened:
            with st.expander("Show more"):
                render_excerpt(raw, kind)


def main():
    st.set_page_config(page_title="Python Docs Search", menu_items={"Get help": None, "Report a bug": None})
    st.html("""
        <style>
        .stMainBlockContainer {padding-top: 2rem;}
        [data-testid="stHeader"] {display: none;}
        .stMain h2.doc-title {font-size: 1.15rem; line-height: 1.35; padding: 0; margin: 0 0 .25rem;}
        .doc-title a {color: light-dark(#2457a6, #a5c7ff); text-decoration: none;}
        .doc-title a:hover {text-decoration: underline;}
        .doc-excerpt {white-space: pre-wrap; overflow-wrap: anywhere; font-size: .94rem; line-height: 1.45;}
        .stMain [data-testid="stExpander"] details {border: none;}
        .stMain [data-testid="stExpander"] summary {min-height: 1.75rem; padding: .2rem 0;}
        .stMain [data-testid="stFormSubmitButton"] button {background: #2457a6; border-color: #2457a6;}
        </style>
    """)
    st.subheader("Python Docs Search", anchor=False)
    with st.form("search", border=False):
        field, button = st.columns([6, 1], vertical_alignment="center")
        query = field.text_input("Query", placeholder="Search Python documentation", label_visibility="collapsed")
        submitted = button.form_submit_button("Search", type="primary", width="stretch")
    algorithm = st.selectbox(
        "Algorithm", ("Final", "BM25 original"), label_visibility="collapsed", width=195,
    )

    if submitted:
        st.session_state["submitted_query"] = query.strip()
    query = st.session_state.get("submitted_query")
    if not query:
        return

    try:
        with st.spinner("Searching…"):
            hits, elapsed = search(query, algorithm)
    except FileNotFoundError:
        st.error("Search data is missing or incompatible. Run `python reproduce.py` from the project root.")
        return
    except OSError:
        st.error("Could not load the search model or indexes. Check access to the project data and model cache.")
        return

    count = len(hits)
    st.caption(f"{count} {'result' if count == 1 else 'results'} · {elapsed:.1f} ms")
    for hit in hits:
        render_result(hit["chunk"])


if __name__ == "__main__":
    main()
