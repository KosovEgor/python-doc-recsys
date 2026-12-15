import argparse
from contextlib import nullcontext
from pathlib import PurePosixPath
import re
from urllib.parse import urljoin, urlsplit
from zipfile import ZipFile

from bs4 import BeautifulSoup, Comment, NavigableString, Tag

from .download import PYTORCH_ARCHIVE, page_path
from .utils import DATA, SOURCES, parsed_path, select_sources, stable_id, write_jsonl


HEADINGS = tuple(f"h{level}" for level in range(1, 7))
PARAMETERS = {"parameters", "parameter", "args", "arguments", "keyword arguments", "other parameters"}
RETURNS = {"returns", "return", "return type", "yields", "yield"}
REMOVE = (
    "nav, header, footer, script, style, aside, [role=navigation], .headerlink, "
    ".viewcode-link, .toctree-wrapper, .contents, .local-toc, .sphx-glr-download, "
    ".sphx-glr-footer, button, form, .sidebar, .editthispage, .breadcrumb"
)


def inline(node):
    return re.sub(r"\s+", " ", node.get_text()).strip()


def term_text(node):
    classifier = node.find(class_="classifier", recursive=False)
    if classifier is None:
        return inline(node)
    name = "".join(child.get_text() for child in node.children if child is not classifier)
    return f"{name.strip()} : {inline(classifier)}"


def content_type(title, default):
    label = title.casefold().strip().rstrip(":")
    if label in PARAMETERS:
        return "parameter"
    if label in RETURNS:
        return "returns"
    if label in {"example", "examples", "usage examples"}:
        return "example"
    if label in {"note", "notes", "warning", "warnings"}:
        return "note"
    return default


def render_list(node, depth=0):
    lines = []
    for number, item in enumerate(node.find_all("li", recursive=False), 1):
        prefix = "  " * depth + (f"{number}. " if node.name == "ol" else "- ")
        children = item.find_all(("ol", "ul"), recursive=False)
        parts = [child.get_text() for child in item.children
                 if not isinstance(child, Comment) and not (isinstance(child, Tag) and child.name in {"ol", "ul"})]
        text = re.sub(r"\s+", " ", "".join(parts)).strip()
        if text:
            lines.append(prefix + text)
        lines.extend(render_list(child, depth + 1) for child in children)
    return "\n".join(lines)


def parse_page(html, source, version, url):
    soup = BeautifulSoup(html, "html.parser")
    body = soup.select_one("[role=main], main, article, .body")
    if body is None:
        return None
    for element in body.select(REMOVE):
        if element.parent is not None:
            element.decompose()
    heading = body.find("h1")
    title = inline(heading) if heading else inline(soup.title) if soup.title else ""
    doc_id = stable_id(source, version, url)
    blocks = []

    def emit(node, kind, text, headings, anchor, section):
        if not text.strip():
            return
        order = len(blocks)
        if isinstance(node, Tag):
            own_anchor = node.get("id")
            links = []
            for link in node.find_all("a", href=True):
                href = urljoin(url, link["href"])
                if urlsplit(href).scheme in {"http", "https", "mailto"}:
                    links.append({"text": inline(link), "url": href})
        else:
            own_anchor = None
            links = []
        blocks.append({
            "block_id": f"{doc_id}:{order}", "type": kind, "text": text,
            "heading_path": list(headings), "anchor": own_anchor or anchor,
            "section_id": f"{doc_id}:{section}", "order": order, "links": links,
        })

    def walk(container, headings=(), anchor=None, section=0, kind="paragraph"):
        levels = []
        anchor = container.get("id") or anchor
        for node in container.children:
            if isinstance(node, Comment):
                continue
            path = headings + tuple(entry[1] for entry in levels)
            current_anchor, current_section, current_kind = (
                levels[-1][2:] if levels else (anchor, section, kind)
            )
            if isinstance(node, NavigableString):
                if node.strip():
                    emit(node, current_kind, re.sub(r"\s+", " ", node).strip(),
                         path, current_anchor, current_section)
                continue
            tag = node.name
            node_anchor = node.get("id") or current_anchor
            classes = node.get("class", ())
            rubric = tag == "p" and (
                "rubric" in classes or inline(node).casefold() in {"example:", "examples:"}
            )
            if tag in HEADINGS or rubric:
                level = 7 if rubric else int(tag[1])
                while levels and levels[-1][0] >= level:
                    levels.pop()
                label = inline(node)
                if label:
                    node_anchor = node.get("id") or (levels[-1][2] if levels else anchor)
                    new_section = len(blocks)
                    parent_path = headings + tuple(entry[1] for entry in levels)
                    emit(node, "heading", label, parent_path, node_anchor, new_section)
                    levels.append((level, label, node_anchor, new_section, content_type(label, kind)))
            elif tag == "dl":
                terms = node.find_all("dt", recursive=False)
                if any("sig" in term.get("class", ()) or "sig-object" in term.get("class", ())
                       for term in terms):
                    if levels and levels[-1][0] == 7:
                        levels.pop()
                        path = headings + tuple(entry[1] for entry in levels)
                        node_anchor = node.get("id") or (levels[-1][2] if levels else anchor)
                    api_section = len(blocks)
                    api_anchor = node_anchor
                    api_path = path
                    previous = None
                    for child in node.find_all(("dt", "dd"), recursive=False):
                        if child.name == "dt":
                            if previous == "dd":
                                api_section = len(blocks)
                                api_anchor = node_anchor
                            api_anchor = child.get("id") or api_anchor
                            label = child.select_one(".sig-name")
                            name = inline(label) if label else ""
                            api_path = path + ((name,) if name and (not path or name != path[-1]) else ())
                            emit(child, "signature", inline(child), api_path, api_anchor, api_section)
                        else:
                            walk(child, api_path, api_anchor, api_section)
                        previous = child.name
                    continue
                is_field_list = "field-list" in node.get("class", ())
                entry_path, entry_kind, entry_section, entry_anchor = (
                    path, current_kind, current_section, node_anchor
                )
                previous = None
                for child in node.find_all(("dt", "dd"), recursive=False):
                    if child.name == "dt":
                        label = inline(child).rstrip(":")
                        if previous != "dt":
                            entry_section = len(blocks)
                        entry_anchor = child.get("id") or node_anchor
                        if is_field_list:
                            entry_path = path + (label,)
                            entry_kind = content_type(label, current_kind)
                            emit(child, "heading", label, path, entry_anchor, entry_section)
                        else:
                            emit(child, entry_kind, term_text(child), path, entry_anchor, entry_section)
                    else:
                        walk(child, entry_path, entry_anchor, entry_section, entry_kind)
                    previous = child.name
            elif tag == "pre":
                emit(node, "code", node.get_text().strip("\n"), path, node_anchor, current_section)
            elif tag == "table":
                rows = [" | ".join(inline(cell) for cell in row.find_all(("th", "td"), recursive=False))
                        for row in node.find_all("tr") if row.find_parent("table") is node]
                caption = node.find("caption", recursive=False)
                if caption:
                    rows.insert(0, inline(caption))
                emit(node, "table", "\n".join(rows), path, node_anchor, current_section)
            elif tag in {"ul", "ol"} and current_kind == "parameter":
                for item in node.find_all("li", recursive=False):
                    walk(item, path, node_anchor, len(blocks), current_kind)
            elif tag in {"ul", "ol"} and not node.find(("pre", "table", "dl")):
                emit(node, "list" if current_kind == "paragraph" else current_kind,
                     render_list(node), path, node_anchor, current_section)
            elif tag in {"p", "figcaption"}:
                emit(node, current_kind, inline(node), path, node_anchor, current_section)
            else:
                if "admonition" in classes:
                    walk(node, path, node_anchor, len(blocks), "note")
                else:
                    walk(node, path, node_anchor, current_section, current_kind)

    walk(body)
    if not any(block["type"] != "heading" for block in blocks):
        return None
    return {"doc_id": doc_id, "source": source, "version": version, "url": url,
            "title": title, "blocks": blocks}


def parse_docs(sources=None, sample=False, *, data_dir=DATA):
    counts = {}
    for source in select_sources(sources):
        version, base, _, seeds = SOURCES[source]
        raw = data_dir / "raw" / source / version / "html"
        snapshot = raw.with_name(PYTORCH_ARCHIVE)
        count = 0

        with (ZipFile(snapshot) if source == "pytorch" and not sample and snapshot.is_file()
              else nullcontext()) as archive:
            if archive is None:
                paths = sorted(raw / name for name in seeds) if sample else sorted(raw.rglob("*.html"))
                if not paths or any(not path.is_file() for path in paths):
                    raise FileNotFoundError(f"Download HTML for {source} before parsing ({raw})")
                names = [path.relative_to(raw) for path in paths]
            else:
                names = sorted(PurePosixPath(name).relative_to(version) for name in archive.namelist()
                               if name.endswith(".html"))

            def documents():
                nonlocal count
                for name in names:
                    url = urljoin(base, name.as_posix())
                    if page_path(url, base) is not None:
                        html = (raw / name).read_bytes() if archive is None else archive.read(f"{version}/{name}")
                        document = parse_page(html, source, version, url)
                        if document is not None:
                            count += 1
                            yield document
                if count == 0:
                    raise ValueError(f"No content pages found for {source} in {raw}")

            write_jsonl(parsed_path(source, sample, data_dir=data_dir), documents())
        counts[source] = count
    return counts


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--sources", nargs="+", choices=SOURCES)
    cli.add_argument("--sample", action="store_true")
    args = cli.parse_args()
    for source, count in parse_docs(args.sources, args.sample).items():
        print(source, count)
