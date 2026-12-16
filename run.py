"""Materialize one archived solver configuration in an isolated folder."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
INDEX = json.loads((ROOT / "examples/index.json").read_text(encoding="utf8"))


def child(parent, name):
    path = (parent / name).resolve()
    if not path.is_relative_to(parent.resolve()):
        raise ValueError(name)
    return path


def prepare(key, dst):
    case = INDEX[key]
    dst.mkdir(parents=True, exist_ok=False)
    for name, source in case["files"].items():
        target = child(dst, name)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(child(ROOT, source), target)
    if not child(dst, case["command"][0]).is_file():
        raise ValueError(key)
    expected = {}
    for name in ("SOURCE_SHA256.json", "CASE.json"):
        if not (dst/name).exists():
            continue
        obj = json.loads((dst/name).read_text(encoding="utf-8-sig"))
        if name == "CASE.json":
            expected.update(obj.get("source_hashes", {}))
            expected.update(obj.get("harness_hashes", {}))
        else:
            expected.update(obj)
    for name, checksum in expected.items():
        if hashlib.sha256(child(dst, name).read_bytes()).hexdigest() != checksum:
            raise ValueError(f"{key} checksum mismatch for {name}")


def commands(key, short):
    cmd = INDEX[key]["command"].copy()
    if key.startswith("09-"):
        wt = cmd[3]
        if short:
            return [["case.py", "smoke", "--wt", wt]]
        return [cmd, ["with_pure_water/to_meltout/continue_run.py", wt]]
    if short:
        if cmd[-1] != "full":
            raise ValueError("No short run for this case")
        cmd[-1] = "preflight"
        if cmd[0] != "gpu_coupled_fp64.py":
            cmd.extend(["--steps", "2048"])
    return [cmd]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", nargs="?", choices=list(INDEX))
    parser.add_argument("--out", type=Path, help="New folder to create")
    action = parser.add_mutually_exclusive_group(required=True)
    for flag in ("list", "prepare", "preflight", "run"):
        action.add_argument("--"+flag, action="store_true")
    args = parser.parse_args()
    if args.list:
        for key, spec in INDEX.items():
            print(f"{key:24} {spec['example']}")
        return
    if not args.case:
        parser.error("Select a case with its ID")
    mode = "prepare" if args.prepare else "preflight" if args.preflight else "full"
    dst = (args.out or ROOT / "runs" / args.case / mode).resolve()
    if dst.exists():
        parser.error(f"{dst} exists. Supply --out with a fresh path.")
    try:
        steps = commands(args.case, args.preflight)
    except ValueError as e:
        parser.error(str(e))
    prepare(args.case, dst)
    print(dst, flush=True)
    for cmd in steps:
        print("python", *cmd, flush=True)
        if not args.prepare:
            subprocess.run([sys.executable, *cmd], cwd=dst, check=True)


if __name__ == "__main__":
    main()
