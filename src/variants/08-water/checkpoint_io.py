"""Rolling, lossless checkpoints at completed time levels of the gray F/H cylinder."""
import json
import os
import tempfile
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

import numpy as np


# The solver swaps population buffers, so resolve these names when saving/loading.
# At the next step every streaming destination is overwritten before being read.
STATE = (
    "m.f", "m.g", "m.hc", "thermal.pop",
    "m.psi", "m.psi0", "m.fs", "m.fl", "m.u", "m.rho", "m.pressureF", "m.BF",
    "m.Temp", "m.UC", "m.FU", "m.Grad_Temp", "m.Grad_UC", "m.Grad_psi",
    "m.Grad_psi_new", "m.tauG_field", "thermal.temp",
    "previous",
    "salt_ledger", "thermal_ledger", "thermal.ledger", "thermal.extrema", "diag",
)


def _array(scope, name):
    if "." in name:
        owner, field = name.split(".")
        return getattr(scope[owner], field)
    return scope[name]


def _signature(manifest):
    if not isinstance(manifest, dict):
        manifest = json.loads(Path(manifest).read_text(encoding="utf-8"))
    keys = ("config", "nx", "ny", "nd", "dt", "salt", "float_type", "initial_profile",
            "flow_coupling", "flow_hold_steps", "salt_collision", "salt_form",
            "bounded_phase_stream", "phase_flux_envelope", "capacity_reference", "salt_link_flux")
    signature = {key: manifest[key] for key in keys}
    audit = manifest["source_audit"]
    if manifest.get("outlet_salt_flux"):
        signature["outlet_salt_flux"] = audit["salt_outlet_sha256"]
    signature.update(operators=audit["active_hashes"], harness=manifest["harness"],
                     outgoing_phase=audit["outgoing_G_sha256"],
                     flow_reflection=audit["gray_stream"]["adapter_sha256"],
                     gray_collision=audit.get("gray_salt_sha256"),
                     salt_links=audit.get("salt_links",{}).get("active_sha256"))
    return signature


def save(path, step, scope, manifest):
    """Commit one complete state without disturbing the previous file if writing fails."""
    path = Path(path)
    if int(step) < 0 or np.any(scope["error"].numpy()):
        raise ValueError("A checkpoint requires a completed, healthy time level")
    meta = dict(version=1, step=int(step), signature=_signature(manifest),
                initial_T=float(scope["initial_T"]), initial_salt=float(scope["initial_salt"]))
    temp = tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name+".", suffix=".tmp", delete=False)
    try:
        with temp:
            with ZipFile(temp, "w", compression=ZIP_STORED, allowZip64=True) as archive:
                archive.writestr("checkpoint.json", json.dumps(meta, allow_nan=False))
                for name in STATE:
                    with archive.open(name+".npy", "w", force_zip64=True) as entry:
                        np.lib.format.write_array(entry, _array(scope, name).numpy(), allow_pickle=False)
            temp.flush()
            os.fsync(temp.fileno())
        os.replace(temp.name, path)
    finally:
        if os.path.exists(temp.name):
            os.unlink(temp.name)


def load(path, scope, manifest):
    """Restore to an initialized solver. A corrupt/incompatible file aborts this launch."""
    with ZipFile(path) as archive:
        meta = json.loads(archive.read("checkpoint.json"))
        expected = _signature(manifest)
        original = Path(manifest).resolve().parents[3] / "cylinder_icing_2d_water_175um"
        original_run = original / "results" / "water_74min"
        if Path(path).resolve() == (original_run / "checkpoint.npz").resolve():
            old = _signature(original_run / "manifest.json")
            if meta["signature"] != old or meta["step"] != 3750000:
                raise ValueError("Unexpected original restart")
            expected["operators"]["thermal_entropy.py"] = old["operators"]["thermal_entropy.py"]
            expected["harness"]["prepare.py"] = old["harness"]["prepare.py"]
            expected["harness"]["run.py"] = old["harness"]["run.py"]
        if meta["version"] != 1 or meta["signature"] != expected:
            raise ValueError("Incompatible checkpoint version, numerical configuration or source hashes")
        required = {"checkpoint.json", *(field+".npy" for field in STATE)}
        if set(archive.namelist()) != required:
            raise ValueError("Incomplete checkpoint")
        for name in STATE:
            device_array = _array(scope, name)
            with archive.open(name+".npy") as entry:
                data = np.lib.format.read_array(entry, allow_pickle=False)
                if entry.read(1) or data.shape != device_array.shape or data.dtype != np.float64:
                    raise ValueError(f"Incompatible checkpoint array {name}")
                device_array.assign(data)
    return int(meta["step"]), float(meta["initial_T"]), float(meta["initial_salt"])


