from html import escape
from urllib.parse import urlsplit

from IPython.display import HTML, display


LIBRARIES = {
    "python": "Python", "numpy": "NumPy", "pandas": "pandas",
    "sklearn": "scikit-learn", "pytorch": "PyTorch",
}


def show_results(results, debug=False):
    cards = []
    for result in results:
        chunk = result["chunk"]
        source = escape(LIBRARIES.get(chunk["source"], chunk["source"]))
        version = escape(chunk["version"])
        title = escape(chunk["title"])
        headings = escape(" / ".join(chunk["heading_path"]))
        heading = f'<div class="doc-path">{headings}</div>' if headings else ""
        url = chunk["url"]
        link = ""
        if urlsplit(url).scheme in {"https", "http"}:
            link = f'<a href="{escape(url)}" target="_blank" rel="noopener noreferrer">Документация</a>'
        details = ""
        if debug:
            details = (
                f'<div class="doc-debug">score {result["score"]:.4f} '
                f'&nbsp; chunk_type {escape(chunk["chunk_type"])} '
                f'&nbsp; chunk_id {escape(chunk["chunk_id"])}</div>'
            )
        cards.append(f"""
        <article class="doc-card">
          <div class="doc-source">{source} {version}</div>
          <h3>{title}</h3>
          {heading}
          <pre><span>{escape(chunk["raw_text"])}</span></pre>
          {link}
          {details}
        </article>
        """)
    if not cards:
        display(HTML("<p>Ничего не найдено</p>"))
        return
    display(HTML("""
    <style>
    .doc-results {display:grid; gap:12px; max-width:860px}
    .doc-results .doc-card {border:1px solid #8794a2; border-radius:10px; padding:16px}
    .doc-results h3 {margin:4px 0; font-size:1.15em}
    .doc-results .doc-source {font-size:.85em; font-weight:600}
    .doc-results .doc-path, .doc-results .doc-debug {font-size:.85em; opacity:.8}
    .doc-results pre {white-space:pre-wrap; overflow-wrap:anywhere; tab-size:4;
                      padding:12px; margin:10px 0; background:rgba(127,127,127,.1)}
    .doc-results .doc-debug {margin-top:8px; overflow-wrap:anywhere}
    </style>
    """ + '<section class="doc-results">' + "".join(cards) + "</section>"))
