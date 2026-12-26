"""Fetch the pinned ALFWorld text games or import a local copy."""
import argparse
import json
import shutil
import tempfile
import urllib.request
from pathlib import Path
from zipfile import ZipFile

from .environment import ARCHIVE, FAMILIES, TASKS, data_path, verify

URL = f"https://github.com/alfworld/alfworld/releases/download/0.4.2/{ARCHIVE}"


def prepare(source=None):
    target = data_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    if source is None and target.exists():
        verify(target)
    else:
        with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
            candidate = Path(tmp) / ARCHIVE
            if source is None:
                with urllib.request.urlopen(URL, timeout=120) as response, candidate.open("wb") as out:
                    shutil.copyfileobj(response, out)
            else:
                shutil.copyfile(source, candidate)
            verify(candidate)
            candidate.replace(target)
    with ZipFile(target) as archive:
        if TASKS.keys() != FAMILIES.keys():
            raise ValueError("Expected all six ALFWorld task groups.")
        for name, family in FAMILIES.items():
            paths = TASKS[name]
            if len(paths) != 100 or len({p.split("/")[2] for p in paths}) != 100:
                raise ValueError(f"Expected 100 distinct task configurations in {name}")
            for path in paths:
                if not path.startswith(f"json_2.1.1/train/{family}-") or not json.loads(archive.read(path))["solvable"]:
                    raise ValueError(f"Unexpected or unsolvable game: {path}")
            print(f"{name}: {len(paths)} games verified")
    print(f"Verified {target}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Use a local copy of the official ZIP")
    prepare(parser.parse_args().archive)
