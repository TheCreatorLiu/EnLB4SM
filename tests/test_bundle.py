"""CPU-only consistency checks. Do not import the solver or start any trajectory."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import run


class Bundle(unittest.TestCase):
    def test_cases(self):
        self.assertEqual(len(run.INDEX), 42)
        self.assertEqual(len({x["example"] for x in run.INDEX.values()}), 10)
        used = set()
        with TemporaryDirectory() as tmp:
            for key, spec in run.INDEX.items():
                with self.subTest(key=key):
                    d = Path(tmp)/key
                    run.prepare(key,d)
                    used.update(spec["files"].values())
                    for cmd in run.commands(key,False):
                        self.assertTrue((d/cmd[0]).is_file(), cmd)
                    if key=="08-water":
                        for stage in ("cylinder_icing_2d_water_175um","recovery"):
                            script = d/stage/"prepare.py"
                            env = {"__file__":str(script)}
                            exec(compile(script.read_bytes(),str(script),"exec"),env)
                            dst = d/stage/"check"
                            dst.mkdir()
                            self.assertIn("thermal_entropy.py",env["prepare"](dst)["active_hashes"])
                    elif not key.startswith("01-FVM"):
                        self.assertNotIn("full",run.commands(key,True)[0])
                    if (d/"CASE.json").exists():
                        cfg = json.loads((d/"CASE.json").read_bytes())
                        if "clocks" in cfg:
                            self.assertEqual(cfg["clocks"],[1,1,1,1])
        for name in sorted(used):
            file = ROOT/name
            if file.suffix == ".py":
                compile(file.read_bytes(),name,"exec")
            if file.suffix == ".json":
                json.loads(file.read_bytes())

    def test_manifests(self):
        packs = json.loads((ROOT/"data/manifest.json").read_bytes())
        self.assertEqual(len(packs),4)
        paths = [p for x in packs for p in x["files"]]
        self.assertEqual(len(paths),79)
        self.assertEqual(len(set(paths)),len(paths))
        for path in paths:
            run.child(ROOT/"data",path)
            self.assertNotRegex(path.lower(), r"afid|bayat|xue|table|metrics|melt_times")
        self.assertEqual([len(pack["files"]) for pack in packs],[17,29,25,8])


if __name__ == "__main__":
    unittest.main()
