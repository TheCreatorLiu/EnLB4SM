"""Verify prepared data or install individual bundles from a directory or HTTPS release."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
PACKS = json.loads((HERE/"manifest.json").read_text(encoding="utf8"))


def check(path, checksum):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024*1024), b""):
            h.update(block)
    if h.hexdigest() != checksum:
        raise ValueError(f"SHA-256 mismatch for {path}")


def install(pack, dest, source=None):
    dest = dest.resolve()
    dest.mkdir(exist_ok=True, parents=True)
    name = pack["name"]
    with TemporaryDirectory(dir=dest) as temp:
        stage = Path(temp)
        if source:
            if source.startswith("https://"):
                path = stage/name
                with urlopen(source.rstrip("/")+"/"+name, timeout=120) as r, path.open("xb") as out:
                    shutil.copyfileobj(r, out)
            else:
                path = Path(source)/name
            check(path, pack["sha256"])
            with ZipFile(path) as archive:
                if sorted(archive.namelist()) != sorted(pack["files"]):
                    raise ValueError(f"Invalid contents of {name}")
                for key, digest in pack["files"].items():
                    target = stage/key
                    if not target.resolve().is_relative_to(stage):
                        raise ValueError(key)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with archive.open(key) as f, target.open("xb") as out:
                        shutil.copyfileobj(f, out)
                    check(target, digest)
        for key, digest in pack["files"].items():
            target = dest/key
            if not target.resolve().is_relative_to(dest):
                raise ValueError(key)
            if source and not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                (stage/key).rename(target)
            check(target, digest)
    print(f'{name} verified ({len(pack["files"])} files)')


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", help="Directory or HTTPS base URL. Omit for verification only.")
    p.add_argument("--dest", type=Path, default=HERE)
    p.add_argument("--pack", choices=[x["name"][:2] for x in PACKS])
    args = p.parse_args()
    for obj in PACKS:
        if not args.pack or obj["name"].startswith(args.pack):
            install(obj, args.dest, args.source)
