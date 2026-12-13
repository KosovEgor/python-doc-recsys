import argparse
from collections import deque
from pathlib import Path, PurePosixPath
import shutil
import subprocess
from tempfile import TemporaryDirectory, TemporaryFile
import time
from urllib.parse import unquote, urljoin, urlsplit
from urllib.robotparser import RobotFileParser
from zipfile import ZIP_DEFLATED, ZipFile, is_zipfile

from bs4 import BeautifulSoup
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from .utils import DATA, SOURCES, atomic_write, select_sources


AGENT = "DL4S-PythonDocsSearch/1.0"
SERVICE_PAGES = {"404.html", "genindex.html", "py-modindex.html", "search.html", "download.html"}
UNAVAILABLE = {403, 404, 410}
PYTORCH_REVISION = "f6af3c8d11cdf27022fd8931a6dca7960a30196c"
PYTORCH_ARCHIVE = f"docs-{PYTORCH_REVISION}.zip"


def page_path(url, base):
    parsed = urlsplit(url)
    root = urlsplit(base)
    if (parsed.scheme, parsed.netloc) != (root.scheme, root.netloc):
        return None
    if not parsed.path.startswith(root.path):
        return None
    name = unquote(parsed.path[len(root.path):])
    if not name or name.endswith("/"):
        name += "index.html"
    path = PurePosixPath(name)
    if (path.suffix == ".html" and not path.is_absolute() and ".." not in path.parts
            and not any(part.startswith("_") for part in path.parts)
            and path.name not in SERVICE_PAGES):
        return path.as_posix()
    return None


def extract_html(archive, target):
    with ZipFile(archive) as file:
        entries = [item for item in file.namelist() if item.endswith(".html")]
        indexes = [PurePosixPath(item) for item in entries if PurePosixPath(item).name == "index.html"]
        if not indexes:
            raise ValueError(f"No documentation index in {archive}")
        root = min(indexes, key=lambda path: len(path.parts)).parent
        for item in entries:
            path = PurePosixPath(item)
            if not path.is_relative_to(root):
                continue
            path = path.relative_to(root)
            if path.is_absolute() or ".." in path.parts:
                continue
            destination = target / path
            if not destination.exists():
                with file.open(item) as html:
                    atomic_write(destination, lambda out: shutil.copyfileobj(html, out), "wb")


def fetch_archive(session, url, archive):
    partial = archive.with_suffix(".zip.part")
    offset = partial.stat().st_size if partial.exists() else 0
    headers = {"Accept-Encoding": "identity"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    with session.get(url, headers=headers, stream=True, timeout=60) as response:
        if response.status_code in UNAVAILABLE:
            return
        if response.status_code != 416 or not offset:
            response.raise_for_status()
            append = offset and response.status_code == 206
            if append and not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                raise ValueError(f"Unexpected Content-Range for {url}")
            with partial.open("ab" if append else "wb") as file:
                shutil.copyfileobj(response.raw, file)
    if not is_zipfile(partial):
        partial.unlink(missing_ok=True)
        return
    partial.replace(archive)


def crawl(session, base, target, seeds, sample, delay):
    root = urlsplit(base)
    robots_url = f"{root.scheme}://{root.netloc}/robots.txt"
    queue = deque(seeds if sample else (*seeds, "index.html"))
    seen = set(queue)
    rules = None
    next_request = 0.0
    while queue:
        name = queue.popleft()
        path = target / name
        url = urljoin(base, name)
        if not path.exists():
            if rules is None:
                response = session.get(robots_url, timeout=30)
                rules = RobotFileParser()
                if response.status_code in {404, 410}:
                    rules.parse([])
                else:
                    response.raise_for_status()
                    rules.parse(response.text.splitlines())
                crawl_delay = rules.crawl_delay(AGENT) or 0
                rate = rules.request_rate(AGENT)
                delay = max(delay, crawl_delay, rate.seconds / rate.requests if rate else 0)
                next_request = time.monotonic() + delay
            for _ in range(6):
                if not page_path(url, base) or not rules.can_fetch(AGENT, url):
                    if sample:
                        raise RuntimeError(f"URL unavailable under crawl rules: {url}")
                    break
                time.sleep(max(0, next_request - time.monotonic()))
                response = session.get(url, timeout=30, allow_redirects=False)
                next_request = time.monotonic() + delay
                if response.is_redirect:
                    url = urljoin(url, response.headers["Location"])
                    continue
                if response.status_code in {404, 410} and not sample:
                    break
                response.raise_for_status()
                if "html" in response.headers.get("Content-Type", ""):
                    atomic_write(path, lambda out: out.write(response.content), "wb")
                break
            else:
                raise RuntimeError(f"Too many redirects: {url}")
        if not sample and path.exists():
            soup = BeautifulSoup(path.read_bytes(), "html.parser")
            body = soup.select_one("[role=main], main, article, .body") or soup
            for link in body.find_all("a", href=True):
                candidate = page_path(urljoin(url, link["href"]), base)
                if candidate and candidate not in seen:
                    seen.add(candidate)
                    queue.append(candidate)


def download_pytorch_archive(archive, version):
    with TemporaryDirectory(dir=archive.parent) as directory:
        git = ["git", "-C", directory]
        path = Path(directory) / "docs.zip"
        for args in (
            ("init", "-q"),
            ("remote", "add", "origin", "https://github.com/pytorch/docs.git"),
            ("config", "remote.origin.promisor", "true"),
            ("config", "remote.origin.partialCloneFilter", "blob:none"),
            ("fetch", "-q", "--depth=1", "--filter=blob:none", "origin", PYTORCH_REVISION),
            ("sparse-checkout", "set", "--no-cone", f"/{version}/**/*.html", f"!/{version}/_*/", f"!/{version}/**/_*/"),
            ("checkout", "-q", "--detach", "FETCH_HEAD"),
        ):
            subprocess.run([*git, *args], check=True)
        entries = subprocess.check_output([*git, "ls-files", "-t", "-z", "--", version])
        names = [entry[2:] for entry in entries.split(b"\0") if entry.startswith(b"H ") and entry.endswith(b".html")]
        with TemporaryFile() as batch, ZipFile(path, "w", compression=ZIP_DEFLATED) as output:
            batch.write(b"".join(b"HEAD:" + name + b"\n" for name in names))
            batch.seek(0)
            with subprocess.Popen([*git, "cat-file", "--batch"], stdin=batch, stdout=subprocess.PIPE) as process:
                for name in names:
                    _, _, size = process.stdout.readline().split()
                    output.writestr(name.decode(), process.stdout.read(int(size)))
                    process.stdout.read(1)
                if process.wait():
                    raise subprocess.CalledProcessError(process.returncode, process.args)
        path.replace(archive)


def download_docs(sources=None, sample=False, delay=1.0, *, data_dir=DATA):
    if delay < 0:
        raise ValueError("delay must be non-negative")
    paths = {}
    with requests.Session() as session:
        session.headers["User-Agent"] = AGENT
        session.mount("https://", HTTPAdapter(max_retries=Retry(
            total=3, backoff_factor=max(1, delay), status_forcelist=(429, 500, 502, 503, 504),
        )))
        for source in select_sources(sources):
            version, base, archive_url, seeds = SOURCES[source]
            directory = data_dir / "raw" / source / version
            if source == "pytorch" and not sample:
                directory.mkdir(parents=True, exist_ok=True)
                archive = directory / PYTORCH_ARCHIVE
                if not archive.is_file():
                    download_pytorch_archive(archive, version)
                paths[source] = archive
                continue
            target = directory / "html"
            archive = directory / "docs.zip"
            target.mkdir(parents=True, exist_ok=True)
            paths[source] = target
            if archive_url and not sample and not archive.exists():
                fetch_archive(session, archive_url, archive)
            if archive.exists() and (not sample or any(not (target / page).exists() for page in seeds)):
                extract_html(archive, target)
            if sample or not archive.exists():
                crawl(session, base, target, seeds, sample, delay)
    return paths


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--sources", nargs="+", choices=SOURCES)
    cli.add_argument("--sample", action="store_true")
    cli.add_argument("--delay", type=float, default=1.0)
    args = cli.parse_args()
    for source, path in download_docs(args.sources, args.sample, args.delay).items():
        print(source, path.relative_to(DATA))
