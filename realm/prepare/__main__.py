"""Download, verify and prepare the datasets from the release root."""

import argparse
import hashlib
import importlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import requests

from . import qa

HERE = Path(__file__).parent
SOURCES = json.loads((HERE / "sources.json").read_text())


def digest_file(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def verify(name):
    expected = json.loads((HERE / "prepared.json").read_text())
    for filename, sha in expected.items():
        if filename.startswith(name + "/"):
            path = Path("data") / filename
            if not path.is_file() or digest_file(path) != sha:
                raise ValueError(
                    f"Unexpected or missing {path}. Run python -m realm.prepare {name}"
                )
    print(f"Verified {name}")


def download(path, url, sha256):
    if path.exists():
        if digest_file(path) != sha256:
            raise ValueError(f"Unexpected contents in {path}. Move it aside and retry.")
        return
    print(f"Downloading {url}", flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    with requests.get(url, stream=True, timeout=120) as response:
        response.raise_for_status()
        with NamedTemporaryFile(dir=path.parent, delete=False) as out:
            temp = Path(out.name)
            try:
                for chunk in response.iter_content(1024**2):
                    out.write(chunk)
                    digest.update(chunk)
                if digest.hexdigest() != sha256:
                    raise ValueError(f"SHA-256 mismatch for {url}")
                out.close()
                temp.replace(path)
            finally:
                temp.unlink(missing_ok=True)


def prepare(name):
    root = Path("data") / name
    for filename, spec in SOURCES[name].items():
        download(root / filename, **spec)
    if name in qa.DATASETS:
        qa.prepare(root)
    else:
        importlib.import_module(f"realm.prepare.{name}").main()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="+", choices=[*SOURCES, "all"])
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Check prepared files without downloading or writing",
    )
    args = parser.parse_args()
    for name in SOURCES if "all" in args.datasets else args.datasets:
        if not args.verify_only:
            prepare(name)
        verify(name)
