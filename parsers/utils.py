import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

SOURCES = {
    "python": (
        "3.13.18", "https://docs.python.org/3.13/",
        "https://www.python.org/ftp/python/doc/3.13.18/python-3.13.18-docs-html.zip",
        ("library/json.html", "library/pathlib.html", "library/collections.html"),
    ),
    "numpy": (
        "2.2", "https://numpy.org/doc/2.2/", "https://numpy.org/doc/2.2/numpy-html.zip",
        ("reference/generated/numpy.mean.html", "reference/generated/numpy.reshape.html",
         "reference/generated/numpy.ndarray.html"),
    ),
    "pandas": (
        "2.2.3", "https://pandas.pydata.org/pandas-docs/version/2.2/",
        "https://pandas.pydata.org/pandas-docs/version/2.2/pandas.zip",
        ("reference/api/pandas.DataFrame.merge.html", "reference/api/pandas.read_csv.html",
         "reference/api/pandas.DataFrame.groupby.html"),
    ),
    "sklearn": (
        "1.6.1", "https://scikit-learn.org/1.6/",
        "https://scikit-learn.org/1.6/_downloads/scikit-learn-docs.zip",
        ("modules/generated/sklearn.tree.DecisionTreeClassifier.html",
         "modules/generated/sklearn.preprocessing.StandardScaler.html",
         "modules/generated/sklearn.metrics.f1_score.html"),
    ),
    "pytorch": (
        "2.7", "https://docs.pytorch.org/docs/2.7/", None,
        ("generated/torch.nn.Linear.html", "generated/torch.mean.html",
         "generated/torch.reshape.html"),
    ),
}


def select_sources(sources):
    names = {sources} if isinstance(sources, str) else set(SOURCES if sources is None else sources)
    if not names or names - SOURCES.keys():
        raise ValueError(f"Choose sources from: {', '.join(SOURCES)}")
    return [name for name in SOURCES if name in names]


def stable_id(*parts):
    return hashlib.sha256(json.dumps(parts, ensure_ascii=False).encode()).hexdigest()


def atomic_write(path, write, mode="w"):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode, dir=path.parent, delete=False,
                            encoding=None if "b" in mode else "utf-8") as file:
        temporary = Path(file.name)
        try:
            write(file)
            file.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def write_jsonl(path, rows):
    def write(file):
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")

    atomic_write(path, write)


def parsed_path(source, sample=False, *, data_dir=DATA):
    directory = data_dir / "parsed"
    return (directory / "sample" if sample else directory) / f"{source}.jsonl"
