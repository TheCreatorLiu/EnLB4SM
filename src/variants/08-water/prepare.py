from pathlib import Path
import shutil
import hashlib

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def prepare_direct(*args):
    raise ValueError("This bundle implements the pure-water experiment.")

def prepare(dst, *args):
    root = Path(__file__).resolve().parent
    hashes = {'baseline_solver.py': 'd5c925c0bfdfd4cd13f41d3d40d66892458636d7356d20755af066cc854907de', 'g_entropy.py': '490e30376eb2d09c23172e82a84361eeec103507744a17443d6be2fcd0ceb32e', 'local_gradients.py': '5a8f4bf204743dd3e19f7714ca7ae5285639d097a3f34aca5a916fa2a6fbba4a', 'jfm_h_mean_observed.py': '3b8ef23b421a9c9c4b1151469094821092bd24c3b4bbe4684c625849254a84bd', 'monitor.py': '983b1258ecea827b0c24d86900fd998d4c747fbf9cd862b65e00de8e2f75e4ef', 'thermal_entropy.py': '39b03c7ff8d948270b0d03612ee4d421cc6bf24e9d42a17e1558f126be2b30e5', 'd2q9_equilibrium.py': 'c52e9f2b21543696e8f0a4c2e004a95442e97d79232b0312ecf424911b28292e', 'paper_flow.py': '3061c7991441cfd3230444ec799fd918467c1906f88e3c17731572363cd2e5a0'}
    for name, expected in hashes.items():
        if sha(root / name) != expected:
            raise ValueError(name)
        shutil.copy2(root / name, dst / name)
    return {"active_hashes": hashes}
