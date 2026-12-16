"""Run the archived case locally, adding a geometric melt-out stop to its driver."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import types

import numpy as np

OUT = Path(__file__).resolve().parent
CASE = OUT.parents[1]
sys.path.insert(0, str(CASE))
import case


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise RuntimeError(f"Archived driver no longer matches expected line: {old!r}")
    return source.replace(old, new)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("wt", type=float, choices=(0., 3.4, 7., 10.))
    opt = parser.parse_args()
    label = f"wt{opt.wt:g}"
    initial = CASE / f"{label}_1200"
    checkpoint = initial / "checkpoint.npz"
    if not checkpoint.is_file():
        checkpoint = OUT / "inputs" / label / "checkpoint.npz"
    config = json.loads((initial / "config.json").read_text())
    del config["meridian"]
    with np.load(checkpoint, allow_pickle=False) as ck, np.load(initial / "fields_1200000.npz") as frame:
        assert int(ck["step"]) == 1200000 and json.loads(str(ck["config"])) == config
        assert config["dt_s"] == config["dx_m"] == .001 and config["eps"] == 2.
        assert np.isclose(config["c0"] * 100, opt.wt)
        assert np.allclose(ck["g"].sum(axis=-1)[:,0,:]-2., frame["phi"], atol=3e-14, rtol=0)
        assert np.allclose(36.*(ck["t"].sum(axis=-1)[:,0,:]-1.)-16., frame["T_C"], atol=3e-12, rtol=0)
        assert ("h" in ck.files) == bool(opt.wt)
        if opt.wt:
            phi = frame["phi"]
            salt = config["c0"]*ck["h"].sum(axis=-1)[:,0,:]/((1.-phi)/2.+config["delta"])
            assert np.allclose(salt, frame["salt"], rtol=1e-12, atol=1e-12)
    solver_dir = case.prepare(CASE.parent / "legacy_eps2_other_wt/deploy.tgz")
    driver = solver_dir / "run.py"
    source = driver.read_text()
    # case.main binds the original closed-wall model before it imports run.
    # Delay the driver's imports until then to retain that specialization.
    source = replace_once(source, "        for n in range(first,args.steps+1,100):",
                          "        last_positive = None\n        for n in range(first,args.steps+1,100):")
    source = replace_once(source, "            if n==args.steps or n%frame_steps==0:",
        """            if pmax >= 0. and count.sum() < 200:
                last_positive = (n,phi.get()[:,0,:])
            melted = pmax < 0.
            if melted:
                assert last_positive is not None and last_positive[0] == n-100
                np.savez_compressed(args.out/'last_ice.npz',step=last_positive[0],phi=last_positive[1])
            if melted or n==args.steps or n%frame_steps==0:""")
    source = replace_once(source, "if args.checkpoint_every and (n%args.checkpoint_every==0 or n==args.steps):",
                          "if args.checkpoint_every and (melted or n%args.checkpoint_every==0 or n==args.steps):")
    source = replace_once(source, "    (args.out/'completed.json')",
        """            if melted:
                break
    if not melted:
        raise RuntimeError('Still contains ice at the monitoring horizon')
    (args.out/'meltout.json').write_text(json.dumps(dict(last_ice_s=(n-100)*dt,first_no_ice_s=n*dt,
        phi_max_first_no_ice=pmax,definition='no grid point has phi >= 0',interval_s=100*dt),indent=2))
    (args.out/'completed.json')""")
    source = replace_once(source, "'validated_steps':args.steps", "'validated_steps':n")
    module = types.ModuleType("run")
    module.__file__ = str(driver)
    def start():
        active = {"__name__": "continuation_driver", "__file__": str(driver)}
        exec(compile(source, str(driver), "exec"), active)
        active["main"]()
    module.main = start
    sys.modules["run"] = module
    print("1200 s checkpoint verified", label, hashlib.sha256(checkpoint.read_bytes()).hexdigest(), flush=True)
    sys.argv = [str(CASE / "case.py"), "run", "--wt", str(opt.wt), "--resume", str(checkpoint),
                "--end-s", "4000", "--out", str(OUT / label)]
    case.main()


if __name__ == "__main__":
    main()
