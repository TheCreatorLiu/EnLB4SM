"""R=100 MRT flow and thermal/solutal buoyancy candidate: current JFM-form isotropic MRT G.

Derived from the supplied Ramirez isotropic standalone solver. Only active G
is replaced. Native T/H operators, material constants, anti-trapping and latent
heat formulas, initialization, reflection boundaries, gauges and field order
are retained. F now uses the archived MRT kernel with physical viscosity and dual buoyancy.
T/H receive u; current JFM G remains stationary (no phase advection).

G follows the current local JFM implementation: DG=1.2*alpha, epsG=2*dx,
ThetaG=(Temp-Tm-mm*C_total)/(Tm-T0), Qpsi=DG/(2*epsG**2)*
[(psi-psi**3)-ThetaG*(1-psi**2)]. Constant-tau MRT and zero G velocity;
full explicit G source is applied before streaming. Signed psi is represented
by native signed MRT populations (no G entropy gauge). H and T remain entropic.

Independent real-property candidate: lattice dx=dt=1 maps to physical units
in PHYSICAL_PARAMETERS.json. Full centered 2D circle, R=100, 300x300.
Initial ice/brine -10 C; top T=20 C, other thermal faces adiabatic.
All concentration faces reflect with no normal flux.
Only material values, initialization and thermal boundary are changed here;
all active G/T/H operators are retained. Exact pure-ice k=0 compatibility must
be tested, not replaced by a positive floor.
"""
from pathlib import Path
import argparse, csv, hashlib, json, os, subprocess, sys, time
from types import SimpleNamespace
import numpy as np
ARCHIVE_PROVENANCE = {'source_dir': 'paper1600', 'sha256': {'paper_lbm.py': '96d010dc21345f0906cba9b34a3bb0bfaedc67d2feba5802ed59fdfc419d1e3e', 'run_seed_scan.py': 'bc2e16c336caf58ee911fbbb19c2f9523fc56577c39c0e78341c39663a41426d', 'measure.py': 'e1024bb11a93663631ad36cf3800212284e2fb2542865436e8ce66a509209559', 'paper_contour.json': 'c04075ca216f8e9fe4d9e5cac992a55af42f785e87cea64dd6be14fd9d07e067'}, 'source_model_functions_preserved': 56, 'active_fields': ['G', 'T', 'H'], 'F_status': 'definitions retained; no collision/streaming, u=0'}

def _arguments():
    p = argparse.ArgumentParser(description='R5cm melting; right half-domain with x=0 mirror symmetry')
    p.add_argument('--case', choices=['melting', 'freezing'], required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--steps', type=int, default=66)
    p.add_argument('--probe', type=int, default=1)
    p.add_argument('--graph', action='store_true')
    p.add_argument('--flow-off', action='store_true')
    p.add_argument('--save-every', type=int, default=200000)
    p.add_argument('--seconds', type=float, default=86400.0)
    p.add_argument('--nx', type=int, default=750)
    p.add_argument('--ny', type=int, default=1500)
    p.add_argument('--radius-cells', type=float, default=500.0)
    p.add_argument('--geometry', choices=['right-half', 'full'], default='right-half')
    a = p.parse_args()
    if min(a.nx, a.ny) < 4 or a.radius_cells <= 0:
        p.error('Invalid geometry')
    if a.case != 'melting':
        p.error('This independent job is melting only')
    if a.steps < 1 or a.probe < 1:
        p.error('Invalid step setting')
    a.n = a.ny
    a.length = float(a.ny)
    a.radii = [a.radius_cells]
    a.worker = True
    a.no_graph = not a.graph
    a.cases = None
    return a
_cli = _arguments()
if not _cli.worker:
    failures = []
    cases = []
    _cli.out.mkdir(parents=True, exist_ok=True)
    for radius in _cli.radii:
        args = [sys.executable, str(Path(__file__).resolve()), '--worker', '--radii', str(radius), '--out', str(_cli.out.resolve()), '--n', str(_cli.n), '--length', str(_cli.length), '--probe', str(_cli.probe), '--seconds', str(_cli.seconds)]
        if _cli.steps is not None:
            args += ['--steps', str(_cli.steps)]
        if _cli.no_graph:
            args += ['--no-graph']
        rc = subprocess.run(args).returncode
        if rc:
            failures.append({'R': radius, 'returncode': rc})
        else:
            cases.append(_cli.out / 'runs' / ('R' + format(radius, '.12g').replace('.', 'p')))
    (_cli.out / 'campaign.json').write_text(json.dumps({'status': 'failed' if failures else 'completed', 'full_paper_horizon': False, 'historical_duration_requested': _cli.steps is None, 'phase_model': 'current_JFM_form_isotropic_MRT_G', 'anisotropy': 0.0, 'failures': failures, 'cases': [str(p) for p in cases]}, indent=2))
    raise SystemExit(2 if failures else 0)
_dx = _cli.length / _cli.n
os.environ.update(DENDRITE_NX=str(_cli.nx), DENDRITE_NY=str(_cli.ny), DENDRITE_PARAMETER_SET='ramirez2005_fig1', DENDRITE_SEED_RADIUS=str(_cli.radius_cells), DENDRITE_DX_OVER_W0='0.8', DENDRITE_DT_OVER_TAU0='0.003', MR_DT='1', MR_RATIO='1', DENDRITE_DS='0', DENDRITE_EXACT_FU_CORRECTION='1', VALIDATION_COLLISION_SCOPE='all', DENDRITE_DEVICE='cuda:0', DENDRITE_SOURCE_SCHEME='hybrid', DENDRITE_SOURCE_PREDICTOR='extrapolated', ABLATION_LE='40', ABLATION_LE_POLICY='fixed_alpha', ABLATION_COLLISION='mrt', PAPER_GEOMETRY='full')
'Three-field entropic dendrite solver: hybrid Feng source splitting.\n\nDefault schedule: regular half source -> source-free entropic collision and\nstreaming -> second regular half source. Actual current-step phase increments\ndrive latent heat and solute/anti-trapping production exactly once, after the\npassive carrier. Regular rates use midpoint extrapolation (frozen-rate startup).\nThe phase source is divided by a_s^2 outside its modified streaming carrier.\n\nSet DENDRITE_SOURCE_SCHEME=legacy for the previous fused schedule.\nQ_F defaults ON; DENDRITE_EXACT_FU_CORRECTION=0 selects Semi.\nDefault parameters follow Ramirez & Beckermann (2005), Fig. 1.\nDENDRITE_PARAMETER_SET=le50 restores the previous parameter defaults.\nSee FIG1_PARAMETER_COMPARISON.md for units and numerical-method differences.\nDefault output: compressed NPZ every 10000 steps, combined phi/U/theta PNGs\nevery 1000 steps. DENDRITE_NPZ_EVERY and DENDRITE_PNG_EVERY are independent.\nStandalone, no flow, single-rate dt=dx=1, fixed far-field reservoirs.\n'
import math
import json
import os
import struct
import time
import numpy as np
import warp as wp
wp.init()
if os.environ.get('DENDRITE_DEVICE'):
    wp.set_device(os.environ['DENDRITE_DEVICE'])
dtype = wp.float64
seed = 42
NX = int(os.environ.get('DENDRITE_NX', '1500'))
NY = int(os.environ.get('DENDRITE_NY', '1500'))
SCALAR_BOUNDARY_MODE = 'specular_symmetry_cell_faces'
SCALAR_PERIODIC = False
os_geometry_full = os.environ.get('PAPER_GEOMETRY', 'quarter') == 'full'
Q = 9
PI = math.pi
SYMMETRY_X0 = wp.constant(_cli.geometry == 'right-half')
dim_space = (NX, NY)
dim_u = (NX, NY, 2)
dim_f = (NX, NY, Q)
dim_boundary = 2 * NX + 2 * (NY - 2)
vec9f = wp.types.vector(length=Q, dtype=dtype)
vec9i = wp.types.vector(length=Q, dtype=wp.int32)
mat92f = wp.types.matrix(shape=(Q, 2), dtype=dtype)
mat99f = wp.types.matrix(shape=(Q, Q), dtype=dtype)
w = wp.constant(vec9f(4.0 / 9.0, 1.0 / 9.0, 1.0 / 9.0, 1.0 / 9.0, 1.0 / 9.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0))
ei = wp.constant(wp.types.matrix(shape=(Q, 2), dtype=wp.int32)([[0, 0], [1, 0], [0, 1], [-1, 0], [0, -1], [1, 1], [-1, 1], [-1, -1], [1, -1]]))
ed = wp.constant(mat92f([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0], [1.0, 1.0], [-1.0, 1.0], [-1.0, -1.0], [1.0, -1.0]]))
invk = wp.constant(vec9i([0, 3, 4, 1, 2, 7, 8, 5, 6]))
M = wp.constant(mat99f([[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], [-4.0, -1.0, -1.0, -1.0, -1.0, 2.0, 2.0, 2.0, 2.0], [4.0, -2.0, -2.0, -2.0, -2.0, 1.0, 1.0, 1.0, 1.0], [0.0, 1.0, 0.0, -1.0, 0.0, 1.0, -1.0, -1.0, 1.0], [0.0, -2.0, 0.0, 2.0, 0.0, 1.0, -1.0, -1.0, 1.0], [0.0, 0.0, 1.0, 0.0, -1.0, 1.0, 1.0, -1.0, -1.0], [0.0, 0.0, -2.0, 0.0, 2.0, 1.0, 1.0, -1.0, -1.0], [0.0, 1.0, -1.0, 1.0, -1.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, -1.0, 1.0, -1.0]]))
invM = wp.constant(mat99f([[4.0, -4.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [4.0, -1.0, -2.0, 6.0, -6.0, 0.0, 0.0, 9.0, 0.0], [4.0, -1.0, -2.0, 0.0, 0.0, 6.0, -6.0, -9.0, 0.0], [4.0, -1.0, -2.0, -6.0, 6.0, 0.0, 0.0, 9.0, 0.0], [4.0, -1.0, -2.0, 0.0, 0.0, -6.0, 6.0, -9.0, 0.0], [4.0, 2.0, 1.0, 6.0, 3.0, 6.0, 3.0, 0.0, 9.0], [4.0, 2.0, 1.0, -6.0, -3.0, 6.0, 3.0, 0.0, -9.0], [4.0, 2.0, 1.0, -6.0, -3.0, -6.0, -3.0, 0.0, 9.0], [4.0, 2.0, 1.0, 6.0, 3.0, -6.0, -3.0, 0.0, -9.0]]))
dx = 1.0
nF = 1.0
nG = float(os.environ.get('MR_DT', '1'))
nT = nG
MR_RATIO = int(os.environ.get('MR_RATIO', '1'))
nH = float(MR_RATIO) * nG
PSI_GAUGE = float(os.environ.get('DENDRITE_PSI_GAUGE', '2'))
TEMP_GAUGE = float(os.environ.get('DENDRITE_TEMP_GAUGE', '2'))
UC_GAUGE = float(os.environ.get('DENDRITE_UC_GAUGE', '2'))
ENTROPY_EPS = 1e-12
ENTROPY_GHOST_TOL = 1e-07
USE_EXACT_FU_CORRECTION = os.environ.get('DENDRITE_EXACT_FU_CORRECTION', '1').strip().lower() not in {'0', 'false', 'no', 'off'}
dtF = nF * dx * dx
dtG = nG * dx * dx
dtT = nT * dx * dx
dtH = nH * dx * dx
cF = dx / dtF
cG = dx / dtG
cT = dx / dtT
cH = dx / dtH
PARAMETER_SET = os.environ.get('DENDRITE_PARAMETER_SET', 'ramirez2005_fig1').lower()
if PARAMETER_SET not in {'ramirez2005_fig1', 'le50'}:
    raise ValueError('DENDRITE_PARAMETER_SET must be ramirez2005_fig1 or le50')
FIG1 = PARAMETER_SET == 'ramirez2005_fig1'
PAPER_DX = float(os.environ.get('DENDRITE_DX_OVER_W0', '0.8' if FIG1 else '0.5'))
PAPER_DT = float(os.environ.get('DENDRITE_DT_OVER_TAU0', '0.003' if FIG1 else '0.001'))
if not (math.isfinite(PAPER_DX) and math.isfinite(PAPER_DT) and (PAPER_DX > 0) and (PAPER_DT > 0)):
    raise ValueError('Dimensionless spacing and time step must be finite and positive')
Pr = 23.1
Le = float(os.environ.get('ABLATION_LE', '40'))
COLLISION_SCOPE_ALL = os.environ.get('VALIDATION_COLLISION_SCOPE', 'all') == 'all'
COLLISION_MRT = os.environ.get('ABLATION_COLLISION', 'entropic') == 'mrt'
COLLISION_BGK = os.environ.get('ABLATION_COLLISION', 'entropic') == 'bgk'
W0 = dx / PAPER_DX
tau0 = dtG / PAPER_DT
eps = 0.0
lamda = 2.0 if FIG1 else 1.5957
d0 = 0.8839 * W0 / lamda
PHYSICAL = json.loads((Path(__file__).parent / 'PHYSICAL_PARAMETERS.json').read_text())
PHYS = PHYSICAL['model']
CASE = PHYSICAL['cases'][_cli.case]
Le = PHYS['Le']
U0 = 0.0
k0 = PHYS['k0']
DL = PHYS['DL']
DS = PHYS['DS']
alpha = PHYS['alpha']
CPL = PHYS['CPL']
CPS = PHYS['CPS']
Latent = PHYS['Latent']
kL = PHYS['kL']
kS = PHYS['kS']
Tm = PHYS['Tm']
Ceq = PHYS['Ceq']
mm = PHYS['mm']
MC = PHYS['MC']
T_SCALE = PHYS['temperature_scale_K']
TI = CASE['ice_initial_C'] / T_SCALE
TL = CASE['liquid_initial_C'] / T_SCALE
TW = CASE['wall_temperature_C'] / T_SCALE
T0 = TL
UNDERCOOLING = -TL
JFM_GAUGE = 2.0
JFM_DG = PHYS['JFM_DG']
JFM_EPS = PHYS['JFM_EPS']
JFM_DTREF = PHYS['JFM_DTREF']
FIG1_TARGET_TIME = 280000.0
FIG1_TARGET_STEPS = int(math.ceil(FIG1_TARGET_TIME * d0 * d0 / (alpha * dtG)))
niuL = PHYSICAL['flow']['nu_lattice']
Gx = 0.0
Gy = 0.0
SOURCE_SCHEME = os.environ.get('DENDRITE_SOURCE_SCHEME', 'hybrid').lower()
SOURCE_PREDICTOR = os.environ.get('DENDRITE_SOURCE_PREDICTOR', 'extrapolated').lower()
if SOURCE_SCHEME not in {'hybrid', 'legacy'}:
    raise ValueError('DENDRITE_SOURCE_SCHEME must be hybrid or legacy')
if SOURCE_PREDICTOR not in {'extrapolated', 'frozen'}:
    raise ValueError('DENDRITE_SOURCE_PREDICTOR must be extrapolated or frozen')
SEED_RADIUS = float(os.environ.get('DENDRITE_SEED_RADIUS', '45'))
if NX < 4 or NY < 4 or min(PSI_GAUGE, TEMP_GAUGE, UC_GAUGE) <= 0 or (DS < 0):
    raise ValueError('Invalid grid, positive gauge, or solid diffusivity')
space = wp.zeros(dim_space, dtype=wp.int32)
f = wp.zeros(dim_f, dtype=dtype)
F = wp.zeros(dim_f, dtype=dtype)
g = wp.zeros(dim_f, dtype=dtype)
G = wp.zeros(dim_f, dtype=dtype)
t = wp.zeros(dim_f, dtype=dtype)
T = wp.zeros(dim_f, dtype=dtype)
h = wp.zeros(dim_f, dtype=dtype)
H = wp.zeros(dim_f, dtype=dtype)
rho = wp.zeros(dim_space, dtype=dtype)
PRESSURE_RHO0 = 1.0
pressureF = wp.zeros(dim_space, dtype=dtype)
niu = wp.zeros(dim_space, dtype=dtype)
Temp = wp.zeros(dim_space, dtype=dtype)
psi = wp.zeros(dim_space, dtype=dtype)
psi0 = wp.zeros(dim_space, dtype=dtype)
as_field = wp.zeros(dim_space, dtype=dtype)
tauG_field = wp.zeros(dim_space, dtype=dtype)
tauH_field = wp.zeros(dim_space, dtype=dtype)
tauT_field = wp.zeros(dim_space, dtype=dtype)
FU = wp.zeros(dim_space, dtype=dtype)
gammaG_field = wp.zeros(dim_space, dtype=dtype)
gammaT_field = wp.zeros(dim_space, dtype=dtype)
gammaH_field = wp.zeros(dim_space, dtype=dtype)
alphaG_field = wp.ones(dim_space, dtype=dtype)
alphaT_field = wp.ones(dim_space, dtype=dtype)
alphaH_field = wp.ones(dim_space, dtype=dtype)
sourceOKG_field = wp.ones(dim_space, dtype=dtype)
sourceOKT_field = wp.ones(dim_space, dtype=dtype)
sourceOKH_field = wp.ones(dim_space, dtype=dtype)
postCollisionMinG_field = wp.zeros(dim_space, dtype=dtype)
postCollisionMinT_field = wp.zeros(dim_space, dtype=dtype)
postCollisionMinH_field = wp.zeros(dim_space, dtype=dtype)
eqMinG_field = wp.zeros(dim_space, dtype=dtype)
eqMinT_field = wp.zeros(dim_space, dtype=dtype)
eqMinH_field = wp.zeros(dim_space, dtype=dtype)
eqPositiveG_field = wp.ones(dim_space, dtype=dtype)
eqPositiveT_field = wp.ones(dim_space, dtype=dtype)
eqPositiveH_field = wp.ones(dim_space, dtype=dtype)
exactFUCorrection_field = wp.zeros(dim_space, dtype=dtype)
BF = wp.zeros(dim_u, dtype=dtype)
u = wp.zeros(dim_u, dtype=dtype)
v = wp.zeros(dim_u, dtype=dtype)
norm = wp.zeros(dim_u, dtype=dtype)
Jat = wp.zeros((2, NX, NY), dtype=dtype)
dPsiSource = wp.zeros(dim_space, dtype=dtype)
pendingTempSource = wp.zeros(dim_space, dtype=dtype)
pendingUCSource = wp.zeros(dim_space, dtype=dtype)
Grad_psi = wp.zeros(dim_u, dtype=dtype)
Grad_UC = wp.zeros(dim_u, dtype=dtype)
Grad_Temp = wp.zeros(dim_u, dtype=dtype)
fs = wp.zeros(dim_space, dtype=dtype)
fl = wp.zeros(dim_space, dtype=dtype)
UC = wp.zeros(dim_space, dtype=dtype)
C = wp.zeros(dim_space, dtype=dtype)
QT = wp.zeros(dim_space, dtype=dtype)

@wp.func
def clamp_i(x: int, a: int, b: int):
    if x < a:
        return a
    if x > b:
        return b
    return x

@wp.func
def grad_scalar(arr: wp.array2d(dtype=dtype), i: int, j: int, xy: int):
    s = wp.float64(0.0)
    for k in range(1, _fp64_Q):
        ip = _fp64_clamp_i(i + _fp64_ei[k, 0], 0, _fp64_NX - 1)
        jp = _fp64_clamp_i(j + _fp64_ei[k, 1], 0, _fp64_NY - 1)
        if _fp64_SCALAR_PERIODIC:
            ip = (i + _fp64_NX + _fp64_ei[k, 0]) % _fp64_NX
            jp = (j + _fp64_NY + _fp64_ei[k, 1]) % _fp64_NY
        s += _fp64_w[k] * arr[ip, jp] * _fp64_ed[k, xy]
    return wp.float64(3.0) * s

@wp.func
def grad_normal_vector(arr: wp.array2d(dtype=dtype), i: int, j: int, xy: int):
    total = wp.float64(0.0)
    for k in range(1, _fp64_Q):
        ii = i + _fp64_ei[k, 0]
        jj = j + _fp64_ei[k, 1]
        sign = wp.float64(1.0)
        if xy == 0 and (ii < 0 or ii >= _fp64_NX):
            sign = -wp.float64(1.0)
        if xy == 1 and (jj < 0 or jj >= _fp64_NY):
            sign = -wp.float64(1.0)
        total += _fp64_w[k] * sign * arr[_fp64_clamp_i(ii, 0, _fp64_NX - 1), _fp64_clamp_i(jj, 0, _fp64_NY - 1)] * _fp64_ed[k, xy]
    return wp.float64(3.0) * total

@wp.func
def Feq(k: int, rho_v: wp.float64, ux: wp.float64, uy: wp.float64):
    eu = (_fp64_ed[k, 0] * ux + _fp64_ed[k, 1] * uy) / _fp64_cF
    uv = (ux * ux + uy * uy) / (_fp64_cF * _fp64_cF)
    return _fp64_w[k] * rho_v * (wp.float64(1.0) + wp.float64(3.0) * eu + wp.float64(4.5) * eu * eu - wp.float64(1.5) * uv)

@wp.func
def relbm_Geq(k: int, psi_v: wp.float64, vx: wp.float64, vy: wp.float64):
    ev = (_fp64_ed[k, 0] * vx + _fp64_ed[k, 1] * vy) / _fp64_cG
    return _fp64_w[k] * (psi_v + _fp64_PSI_GAUGE + wp.float64(3.0) * ev)

@wp.func
def relbm_Teq(k: int, theta: wp.float64, ux: wp.float64, uy: wp.float64):
    eu = (_fp64_ed[k, 0] * ux + _fp64_ed[k, 1] * uy) / _fp64_cT
    uv = (ux * ux + uy * uy) / (_fp64_cT * _fp64_cT)
    return _fp64_w[k] * (_fp64_TEMP_GAUGE + theta * (wp.float64(1.0) + wp.float64(3.0) * eu + wp.float64(4.5) * eu * eu - wp.float64(1.5) * uv))

@wp.func
def relbm_Heq(k: int, uc: wp.float64, ux: wp.float64, uy: wp.float64):
    eu = (_fp64_ed[k, 0] * ux + _fp64_ed[k, 1] * uy) / _fp64_cH
    uv = (ux * ux + uy * uy) / (_fp64_cH * _fp64_cH)
    return _fp64_w[k] * (_fp64_UC_GAUGE + uc * (wp.float64(1.0) + wp.float64(3.0) * eu + wp.float64(4.5) * eu * eu - wp.float64(1.5) * uv))

@wp.func
def original_collision_source(pop: vec9f, eq: vec9f, source: vec9f, tau_rel: wp.float64):
    """ADE-KBC collision with an exact, source-aware positivity limiter.

    The physical source is never multiplied by alpha.  Alpha acts only on the
    conservative collision increment, whose zeroth moment is zero.
    """
    fneq = _fp64_vec9f()
    delta_s = _fp64_vec9f()
    delta_h = _fp64_vec9f()
    omega = _fp64_vec9f()
    jx = wp.float64(0.0)
    jy = wp.float64(0.0)
    for k in range(_fp64_Q):
        fneq[k] = pop[k] - eq[k]
        jx += fneq[k] * _fp64_ed[k, 0]
        jy += fneq[k] * _fp64_ed[k, 1]
    for k in range(_fp64_Q):
        delta_s[k] = wp.float64(3.0) * _fp64_w[k] * (_fp64_ed[k, 0] * jx + _fp64_ed[k, 1] * jy)
        delta_h[k] = fneq[k] - delta_s[k]
    sh = wp.float64(0.0)
    hh = wp.float64(0.0)
    correction = wp.float64(0.0)
    ghost_l1 = wp.float64(0.0)
    eq_mass = wp.float64(0.0)
    log_reference = wp.log(wp.max(eq[0], _fp64_ENTROPY_EPS) / _fp64_w[0])
    for k in range(_fp64_Q):
        eq_safe = wp.max(eq[k], _fp64_ENTROPY_EPS)
        sh += delta_h[k] * delta_s[k] / eq_safe
        hh += delta_h[k] * delta_h[k] / eq_safe
        correction += delta_h[k] * (wp.log(eq_safe / _fp64_w[k]) - log_reference)
        ghost_l1 += wp.abs(delta_h[k])
        eq_mass += eq_safe
    beta = wp.float64(0.5) / tau_rel
    gamma = wp.float64(1.0) / beta
    if hh > _fp64_ENTROPY_EPS and ghost_l1 > _fp64_ENTROPY_GHOST_TOL * eq_mass:
        gamma = wp.float64(1.0) / beta - (wp.float64(2.0) - wp.float64(1.0) / beta) * sh / hh + correction / (beta * hh)
    for k in range(_fp64_Q):
        omega[k] = -beta * (wp.float64(2.0) * delta_s[k] + gamma * delta_h[k])
    alpha = wp.float64(1.0)
    for k in range(_fp64_Q):
        base = pop[k] + source[k]
        if omega[k] < wp.float64(0.0):
            candidate = (base - _fp64_ENTROPY_EPS) / -omega[k]
            alpha = wp.min(alpha, candidate)
    alpha = wp.max(wp.float64(0.0), wp.min(wp.float64(1.0), alpha))
    result = _fp64_vec9f()
    source_ok = wp.float64(1.0)
    for k in range(_fp64_Q):
        result[k] = pop[k] + source[k] + alpha * omega[k]
        if result[k] < _fp64_ENTROPY_EPS:
            source_ok = wp.float64(0.0)
    return (result, gamma, alpha, source_ok)

@wp.func
def relbm_collision_source(pop: vec9f, eq: vec9f, source: vec9f, tau_rel: wp.float64):
    if wp.static(_fp64_COLLISION_BGK):
        result = _fp64_vec9f()
        ok = wp.float64(1.0)
        for k in range(_fp64_Q):
            result[k] = pop[k] - (pop[k] - eq[k]) / tau_rel + source[k]
            if not wp.isfinite(result[k]) or result[k] <= _fp64_ENTROPY_EPS:
                ok = wp.float64(0.0)
        return (result, wp.float64(2.0), wp.float64(1.0), ok)
    else:
        return _fp64_original_collision_source(pop, eq, source, tau_rel)

@wp.func
def relbm_collision(pop: vec9f, eq: vec9f, tau_rel: wp.float64):
    """Homogeneous wrapper retained for tests and source-free use."""
    source = _fp64_vec9f()
    result, gamma, alpha, source_ok = _fp64_relbm_collision_source(pop, eq, source, tau_rel)
    return (result, gamma, alpha)

@wp.kernel
def initialize_fields(space: wp.array2d(dtype=wp.int32), rho: wp.array2d(dtype=dtype), u: wp.array3d(dtype=dtype), v: wp.array3d(dtype=dtype), UC: wp.array2d(dtype=dtype), Temp: wp.array2d(dtype=dtype), psi: wp.array2d(dtype=dtype), psi0: wp.array2d(dtype=dtype), fs: wp.array2d(dtype=dtype), fl: wp.array2d(dtype=dtype), FU: wp.array2d(dtype=dtype)):
    i, j = wp.tid()
    if space[i, j] == 0:
        rho[i, j] = wp.float64(1.0)
        u[i, j, 0] = wp.float64(0.0)
        u[i, j, 1] = wp.float64(0.0)
        v[i, j, 0] = wp.float64(0.0)
        v[i, j, 1] = wp.float64(0.0)
        UC[i, j] = _fp64_U0
        Temp[i, j] = _fp64_T0
        cx = wp.float64(0.0)
        cy = wp.float64(0.0)
        if wp.static(_fp64_os_geometry_full):
            cx = wp.float64(_fp64_NX) / wp.float64(2.0)
            cy = wp.float64(_fp64_NY) / wp.float64(2.0)
        if wp.static(_fp64_SYMMETRY_X0):
            cx = wp.float64(0.0)
        r = wp.sqrt((wp.float64(i) + wp.float64(0.5) - cx) ** wp.float64(2.0) + (wp.float64(j) + wp.float64(0.5) - cy) ** wp.float64(2.0))
        R0 = _fp64_SEED_RADIUS
        width = wp.sqrt(wp.float64(2.0) * _fp64_W0)
        if _fp64_FIG1:
            width = wp.sqrt(wp.float64(2.0)) * _fp64_W0
        val = wp.tanh((R0 - r) / width)
        psi[i, j] = val
        psi0[i, j] = val
        fs[i, j] = (psi[i, j] + wp.float64(1.0)) * wp.float64(0.5)
        fl[i, j] = wp.float64(1.0) - fs[i, j]
        if _fp64_FIG1:
            Temp[i, j] = _fp64_TI * fs[i, j] + _fp64_TL * fl[i, j]
        FU[i, j] = wp.float64(1.0) / _fp64_Le + _fp64_MC * (wp.float64(1.0) + (wp.float64(1.0) - _fp64_k0) * UC[i, j])

@wp.kernel
def initialize_tau_and_eq(space: wp.array2d(dtype=wp.int32), rho: wp.array2d(dtype=dtype), u: wp.array3d(dtype=dtype), v: wp.array3d(dtype=dtype), UC: wp.array2d(dtype=dtype), Temp: wp.array2d(dtype=dtype), psi: wp.array2d(dtype=dtype), fs: wp.array2d(dtype=dtype), FU: wp.array2d(dtype=dtype), as_field: wp.array2d(dtype=dtype), tauG_field: wp.array2d(dtype=dtype), tauH_field: wp.array2d(dtype=dtype), tauT_field: wp.array2d(dtype=dtype), f: wp.array3d(dtype=dtype), g: wp.array3d(dtype=dtype), t: wp.array3d(dtype=dtype), h: wp.array3d(dtype=dtype)):
    i, j = wp.tid()
    if space[i, j] == 0:
        phi = psi[i, j]
        fu = FU[i, j]
        uc = UC[i, j]
        gpx = _fp64_grad_scalar(psi, i, j, 0)
        gpy = _fp64_grad_scalar(psi, i, j, 1)
        gmode = wp.sqrt(gpx * gpx + gpy * gpy)
        asn = wp.float64(1.0)
        NGx = wp.float64(0.0)
        NGy = wp.float64(0.0)
        if gmode > wp.float64(1e-06):
            gx2 = gpx * gpx
            gy2 = gpy * gpy
            mode4 = gmode * gmode * gmode * gmode
            asn = wp.float64(1.0) - wp.float64(3.0) * _fp64_eps + wp.float64(4.0) * _fp64_eps * (gx2 * gx2 + gy2 * gy2) / mode4
            NGx = wp.float64(16.0) * _fp64_eps * asn * gpx * gy2 * (gx2 - gy2) / mode4
            NGy = wp.float64(16.0) * _fp64_eps * asn * gpy * gx2 * (gy2 - gx2) / mode4
        v[i, j, 0] = -NGx * _fp64_W0 * _fp64_W0 / (fu * _fp64_tau0)
        v[i, j, 1] = -NGy * _fp64_W0 * _fp64_W0 / (fu * _fp64_tau0)
        as_field[i, j] = asn
        tauG_field[i, j] = wp.float64(3.0) * _fp64_nG * (asn * asn * _fp64_W0 * _fp64_W0 / (fu * _fp64_tau0)) + wp.float64(0.5)
        k_phi = wp.float64(1.0) + _fp64_k0 - (wp.float64(1.0) - _fp64_k0) * phi
        DLS_phi = (wp.float64(1.0) + phi) * _fp64_DS + (wp.float64(1.0) - phi) * _fp64_DL
        Deff = DLS_phi / k_phi
        if wp.static(_fp64_k0 == wp.float64(0.0) and _fp64_DS == wp.float64(0.0)):
            Deff = _fp64_DL
        tauH_field[i, j] = wp.float64(3.0) * _fp64_nH * Deff + wp.float64(0.5)
        CPeff = _fp64_CPS * fs[i, j] + _fp64_CPL * (wp.float64(1.0) - fs[i, j])
        Xeff = (_fp64_kS * fs[i, j] + _fp64_kL * (wp.float64(1.0) - fs[i, j])) / CPeff
        tauT_field[i, j] = wp.float64(3.0) * _fp64_nT * Xeff + wp.float64(0.5)
        ux = u[i, j, 0]
        uy = u[i, j, 1]
        vx = v[i, j, 0]
        vy = v[i, j, 1]
        th = Temp[i, j]
        uu = UC[i, j]
        rr = rho[i, j]
        pp = psi[i, j]
        for k in range(_fp64_Q):
            f[i, j, k] = _fp64_Feq(k, rr, ux, uy)
            g[i, j, k] = _fp64_relbm_Geq(k, pp, vx, vy)
            t[i, j, k] = _fp64_relbm_Teq(k, th, ux, uy)
            h[i, j, k] = _fp64_relbm_Heq(k, uu, ux, uy)

@wp.kernel
def macroF_kernel(space: wp.array2d(dtype=wp.int32), f: wp.array3d(dtype=dtype), rho: wp.array2d(dtype=dtype), BF: wp.array3d(dtype=dtype), u: wp.array3d(dtype=dtype), pressure: wp.array2d(dtype=dtype)):
    i, j = wp.tid()
    if space[i, j] == 0:
        carrier = wp.float64(0.0)
        jx = wp.float64(0.0)
        jy = wp.float64(0.0)
        for a in range(_fp64_Q):
            carrier += f[i, j, a]
            jx += f[i, j, a] * _fp64_ed[a, 0]
            jy += f[i, j, a] * _fp64_ed[a, 1]
        rho[i, j] = _fp64_PRESSURE_RHO0
        u[i, j, 0] = (jx + wp.float64(0.5) * _fp64_dtF * BF[i, j, 0]) / _fp64_PRESSURE_RHO0 * _fp64_cF
        u[i, j, 1] = (jy + wp.float64(0.5) * _fp64_dtF * BF[i, j, 1]) / _fp64_PRESSURE_RHO0 * _fp64_cF
        ux = u[i, j, 0] / _fp64_cF
        uy = u[i, j, 1] / _fp64_cF
        moving = wp.float64(0.0)
        for a in range(1, _fp64_Q):
            moving += f[i, j, a] - _fp64_w[a] * _fp64_PRESSURE_RHO0
        pressure[i, j] = wp.float64(0.6) * (moving - wp.float64(2.0) / wp.float64(3.0) * _fp64_PRESSURE_RHO0 * (ux * ux + uy * uy))

@wp.kernel
def macroG_kernel(space: wp.array2d(dtype=wp.int32), g: wp.array3d(dtype=dtype), psi: wp.array2d(dtype=dtype), psi0: wp.array2d(dtype=dtype), v: wp.array3d(dtype=dtype), tauG_field: wp.array2d(dtype=dtype), Grad_psi: wp.array3d(dtype=dtype), fs: wp.array2d(dtype=dtype), fl: wp.array2d(dtype=dtype)):
    i, j = wp.tid()
    if space[i, j] == 0:
        psi0[i, j] = psi[i, j]
        p = wp.float64(0.0)
        for k in range(_fp64_Q):
            p += g[i, j, k]
        p -= _fp64_PSI_GAUGE
        psi[i, j] = p
        gx = wp.float64(0.0)
        gy = wp.float64(0.0)
        for k in range(1, _fp64_Q):
            geq = _fp64_relbm_Geq(k, p, v[i, j, 0], v[i, j, 1])
            gx += (g[i, j, k] - geq) * _fp64_ed[k, 0]
            gy += (g[i, j, k] - geq) * _fp64_ed[k, 1]
        denom = -(tauG_field[i, j] * _fp64_dx / wp.float64(3.0))
        Grad_psi[i, j, 0] = gx / denom
        Grad_psi[i, j, 1] = gy / denom
        fs[i, j] = (p + wp.float64(1.0)) * wp.float64(0.5)
        fl[i, j] = wp.float64(1.0) - fs[i, j]

@wp.kernel
def macroH_kernel(space: wp.array2d(dtype=wp.int32), h: wp.array3d(dtype=dtype), UC: wp.array2d(dtype=dtype), u: wp.array3d(dtype=dtype), tauH_field: wp.array2d(dtype=dtype), Grad_UC: wp.array3d(dtype=dtype), FU: wp.array2d(dtype=dtype), pending_source: wp.array2d(dtype=dtype)):
    i, j = wp.tid()
    if space[i, j] == 0:
        uc = wp.float64(0.0)
        for k in range(_fp64_Q):
            uc += h[i, j, k]
        uc -= _fp64_UC_GAUGE
        UC[i, j] = uc + pending_source[i, j]
        gx = wp.float64(0.0)
        gy = wp.float64(0.0)
        for k in range(1, _fp64_Q):
            heq = _fp64_relbm_Heq(k, uc, u[i, j, 0], u[i, j, 1])
            gx += (h[i, j, k] - heq) * _fp64_ed[k, 0]
            gy += (h[i, j, k] - heq) * _fp64_ed[k, 1]
        denom = -(tauH_field[i, j] * _fp64_dx / wp.float64(3.0))
        Grad_UC[i, j, 0] = gx / denom
        Grad_UC[i, j, 1] = gy / denom
        FU[i, j] = wp.float64(1.0) / _fp64_Le + _fp64_MC * (wp.float64(1.0) + (wp.float64(1.0) - _fp64_k0) * UC[i, j])

def _w_i32(fp, v: int) -> None:
    fp.write(struct.pack('<i', int(v)))

def _w_f32(fp, v: float) -> None:
    fp.write(struct.pack('<f', float(v)))

def _w_str_as_ints(fp, s: str) -> None:
    for ch in s:
        _w_i32(fp, ord(ch))
    _w_i32(fp, 0)

def write_tecplot_plt_2d(filename: str, *, title: str, zone_name: str, variables: dict[str, np.ndarray]) -> None:
    if not variables:
        raise ValueError('variables 不能为空')
    first = next(iter(variables.values()))
    if first.ndim != 2:
        raise ValueError('二维输出要求所有变量均为 shape=(NX, NY) 的二维数组')
    I, J = first.shape
    K = 1
    for name, arr in variables.items():
        if arr.shape != (I, J):
            raise ValueError(f'变量 {name} 的尺寸 {arr.shape} 与 {(I, J)} 不一致')
    var_names = ['X', 'Y', 'Z'] + list(variables.keys())
    with open(filename, 'wb') as fp:
        fp.write(b'#!TDV101')
        _w_i32(fp, 1)
        _w_str_as_ints(fp, title)
        _w_i32(fp, len(var_names))
        for nm in var_names:
            _w_str_as_ints(fp, nm)
        _w_f32(fp, 299.0)
        _w_str_as_ints(fp, zone_name)
        _w_i32(fp, -1)
        _w_i32(fp, 0)
        _w_i32(fp, 1)
        _w_i32(fp, 0)
        _w_i32(fp, 0)
        _w_i32(fp, I)
        _w_i32(fp, J)
        _w_i32(fp, K)
        _w_i32(fp, 0)
        _w_f32(fp, 357.0)
        _w_f32(fp, 299.0)
        for _ in var_names:
            _w_i32(fp, 1)
        _w_i32(fp, 0)
        _w_i32(fp, -1)
        for j in range(J):
            for i in range(I):
                _w_f32(fp, i)
                _w_f32(fp, j)
                _w_f32(fp, 0.0)
                for arr in variables.values():
                    _w_f32(fp, arr[i, j])

def output_fields(step: int, out_dir: str):
    psi_h = psi.numpy()
    u_h = u.numpy()
    UC_h = UC.numpy()
    Theta_h = CPL * (Temp.numpy() - Tm - mm * Ceq) / Latent
    alphaG_h = alphaG_field.numpy()
    alphaT_h = alphaT_field.numpy()
    alphaH_h = alphaH_field.numpy()
    gammaG_h = gammaG_field.numpy()
    gammaT_h = gammaT_field.numpy()
    gammaH_h = gammaH_field.numpy()
    sourceOKG_h = sourceOKG_field.numpy()
    sourceOKT_h = sourceOKT_field.numpy()
    sourceOKH_h = sourceOKH_field.numpy()
    postCollisionMinG_h = postCollisionMinG_field.numpy()
    postCollisionMinT_h = postCollisionMinT_field.numpy()
    postCollisionMinH_h = postCollisionMinH_field.numpy()
    eqMinG_h = eqMinG_field.numpy()
    eqMinT_h = eqMinT_field.numpy()
    eqMinH_h = eqMinH_field.numpy()
    eqPositiveG_h = eqPositiveG_field.numpy()
    eqPositiveT_h = eqPositiveT_field.numpy()
    eqPositiveH_h = eqPositiveH_field.numpy()
    FU_h = FU.numpy()
    QF_h = exactFUCorrection_field.numpy()
    pendingT_h = pendingTempSource.numpy()
    pendingH_h = pendingUCSource.numpy()
    min_poststream_g = float(g.numpy().min())
    min_poststream_t = float(t.numpy().min())
    min_poststream_h = float(h.numpy().min())
    postcollision_min_g = min_poststream_g if step == 0 else float(postCollisionMinG_h.min())
    postcollision_min_t = min_poststream_t if step == 0 else float(postCollisionMinT_h.min())
    postcollision_min_h = min_poststream_h if step == 0 else float(postCollisionMinH_h.min())
    equilibrium_min_g = min_poststream_g if step == 0 else float(eqMinG_h.min())
    equilibrium_min_t = min_poststream_t if step == 0 else float(eqMinT_h.min())
    equilibrium_min_h = min_poststream_h if step == 0 else float(eqMinH_h.min())
    ux_h = u_h[:, :, 0]
    uy_h = u_h[:, :, 1]
    Umag_h = np.sqrt(ux_h * ux_h + uy_h * uy_h)
    ave_u = float(np.mean(Umag_h))
    ave_c = float(np.mean(UC_h))
    ave_psi = float(np.mean(psi_h))
    ave_t = float(np.mean(Theta_h))
    save_npz_fields(step, out_dir)
    diagnostics = {'step': float(step), 'exact_fu_correction': float(USE_EXACT_FU_CORRECTION), 'fu_min': float(FU_h.min()), 'fu_max': float(FU_h.max()), 'qf_min': float(QF_h.min()), 'qf_max': float(QF_h.max()), 'qf_abs_max': float(np.max(np.abs(QF_h))), 'alpha_min_g': float(alphaG_h.min()), 'alpha_min_t': float(alphaT_h.min()), 'alpha_min_h': float(alphaH_h.min()), 'limited_fraction_g': float(np.mean(alphaG_h < 0.999999)), 'limited_fraction_t': float(np.mean(alphaT_h < 0.999999)), 'limited_fraction_h': float(np.mean(alphaH_h < 0.999999)), 'gamma_min_g': float(gammaG_h.min()), 'gamma_max_g': float(gammaG_h.max()), 'gamma_min_t': float(gammaT_h.min()), 'gamma_max_t': float(gammaT_h.max()), 'gamma_min_h': float(gammaH_h.min()), 'gamma_max_h': float(gammaH_h.max()), 'postcollision_min_g': postcollision_min_g, 'postcollision_min_t': postcollision_min_t, 'postcollision_min_h': postcollision_min_h, 'poststream_min_g': min_poststream_g, 'poststream_min_t': min_poststream_t, 'poststream_min_h': min_poststream_h, 'equilibrium_min_g': equilibrium_min_g, 'equilibrium_min_t': equilibrium_min_t, 'equilibrium_min_h': equilibrium_min_h, 'equilibrium_nonpositive_fraction_g': float(np.mean(eqPositiveG_h < 0.5)), 'equilibrium_nonpositive_fraction_t': float(np.mean(eqPositiveT_h < 0.5)), 'equilibrium_nonpositive_fraction_h': float(np.mean(eqPositiveH_h < 0.5)), 'source_infeasible_fraction_g': float(np.mean(sourceOKG_h < 0.5)), 'source_infeasible_fraction_t': float(np.mean(sourceOKT_h < 0.5)), 'source_infeasible_fraction_h': float(np.mean(sourceOKH_h < 0.5)), 'pending_abs_max_t': float(np.max(np.abs(pendingT_h))), 'pending_abs_max_h': float(np.max(np.abs(pendingH_h)))}
    diagnostics_path = os.path.join(out_dir, 'relbm_diagnostics.csv')
    write_header = not os.path.exists(diagnostics_path)
    with open(diagnostics_path, 'a', encoding='utf-8', newline='') as fp:
        if write_header:
            fp.write(','.join(diagnostics.keys()) + '\n')
        fp.write(','.join((f'{value:.8e}' for value in diagnostics.values())) + '\n')
    print(f'Time: {step} Ave_u: {ave_u:.6e} Ave_UC: {ave_c:.6e} Ave_psi: {ave_psi:.6e} Ave_Theta: {ave_t:.6e}')
    print(f'RELBM: alpha_min(G/T/H)=({alphaG_h.min():.6e}, {alphaT_h.min():.6e}, {alphaH_h.min():.6e}) limited_fraction=({np.mean(alphaG_h < 0.999999):.6e}, {np.mean(alphaT_h < 0.999999):.6e}, {np.mean(alphaH_h < 0.999999):.6e}) gamma_range_G=({gammaG_h.min():.6e}, {gammaG_h.max():.6e}) gamma_range_T=({gammaT_h.min():.6e}, {gammaT_h.max():.6e}) gamma_range_H=({gammaH_h.min():.6e}, {gammaH_h.max():.6e}) postcollision_min(G/T/H)=({postcollision_min_g:.6e}, {postcollision_min_t:.6e}, {postcollision_min_h:.6e}) poststream_min(G/T/H)=({min_poststream_g:.6e}, {min_poststream_t:.6e}, {min_poststream_h:.6e}) equilibrium_min(G/T/H)=({equilibrium_min_g:.6e}, {equilibrium_min_t:.6e}, {equilibrium_min_h:.6e}) equilibrium_nonpositive_fraction=({np.mean(eqPositiveG_h < 0.5):.6e}, {np.mean(eqPositiveT_h < 0.5):.6e}, {np.mean(eqPositiveH_h < 0.5):.6e}) source_infeasible_fraction=({np.mean(sourceOKG_h < 0.5):.6e}, {np.mean(sourceOKT_h < 0.5):.6e}, {np.mean(sourceOKH_h < 0.5):.6e}) FU_range=({FU_h.min():.6e}, {FU_h.max():.6e}) QF_range=({QF_h.min():.6e}, {QF_h.max():.6e}) pending_abs_max(T/H)=({np.max(np.abs(pendingT_h)):.6e}, {np.max(np.abs(pendingH_h)):.6e})')

def _interp_zero_crossing(p0: float, p1: float, x0: float, x1: float) -> float:
    denom = p0 - p1
    if abs(denom) < 1e-12:
        return 0.5 * (x0 + x1)
    return x0 + p0 / denom * (x1 - x0)

def _find_directional_tip(line: np.ndarray, center: int, direction: int) -> float:
    n = line.shape[0]
    i = center
    last_positive = center
    while 0 <= i + direction < n:
        p0 = float(line[i])
        p1 = float(line[i + direction])
        if p0 >= 0.0:
            last_positive = i
        if p0 >= 0.0 and p1 < 0.0 or (p0 <= 0.0 and p1 > 0.0):
            return _interp_zero_crossing(p0, p1, float(i), float(i + direction))
        i += direction
    return float(last_positive)

def measure_dendrite_tips(psi_h: np.ndarray) -> dict[str, float]:
    cx = psi_h.shape[0] // 2
    cy = psi_h.shape[1] // 2
    x_plus = _find_directional_tip(psi_h[:, cy], cx, 1)
    x_minus = _find_directional_tip(psi_h[:, cy], cx, -1)
    y_plus = _find_directional_tip(psi_h[cx, :], cy, 1)
    y_minus = _find_directional_tip(psi_h[cx, :], cy, -1)
    r_x_plus = x_plus - cx
    r_x_minus = cx - x_minus
    r_y_plus = y_plus - cy
    r_y_minus = cy - y_minus
    r_mean = 0.25 * (r_x_plus + r_x_minus + r_y_plus + r_y_minus)
    return {'x_plus': x_plus, 'x_minus': x_minus, 'y_plus': y_plus, 'y_minus': y_minus, 'r_x_plus': r_x_plus, 'r_x_minus': r_x_minus, 'r_y_plus': r_y_plus, 'r_y_minus': r_y_minus, 'r_mean': r_mean}

def append_tip_speed_csv(step: int, out_dir: str, previous: dict[str, float] | None) -> dict[str, float]:
    os.makedirs(out_dir, exist_ok=True)
    current = measure_dendrite_tips(psi.numpy())
    current['step'] = float(step)
    current['time'] = float(step) * dtG
    if previous is None:
        dt_sample = 0.0
        speeds = {'v_x_plus': 0.0, 'v_x_minus': 0.0, 'v_y_plus': 0.0, 'v_y_minus': 0.0, 'v_mean': 0.0}
    else:
        dt_sample = current['time'] - previous['time']
        if abs(dt_sample) < 1e-30:
            dt_sample = 1.0
        speeds = {'v_x_plus': (current['x_plus'] - previous['x_plus']) * dx / dt_sample, 'v_x_minus': (previous['x_minus'] - current['x_minus']) * dx / dt_sample, 'v_y_plus': (current['y_plus'] - previous['y_plus']) * dx / dt_sample, 'v_y_minus': (previous['y_minus'] - current['y_minus']) * dx / dt_sample, 'v_mean': (current['r_mean'] - previous['r_mean']) * dx / dt_sample}
    current.update(speeds)
    csv_path = os.path.join(out_dir, 'tip_growth_speed.csv')
    write_header = not os.path.exists(csv_path)
    columns = ['step', 'time', 'x_plus', 'x_minus', 'y_plus', 'y_minus', 'r_x_plus', 'r_x_minus', 'r_y_plus', 'r_y_minus', 'r_mean', 'v_x_plus', 'v_x_minus', 'v_y_plus', 'v_y_minus', 'v_mean']
    with open(csv_path, 'a', encoding='utf-8', newline='') as fp:
        if write_header:
            fp.write(','.join(columns) + '\n')
        fp.write(','.join((f'{current[name]:.8e}' for name in columns)) + '\n')
    print(f'Tip: step={step} r_mean={current['r_mean']:.6e} v_mean={current['v_mean']:.6e}')
    return current

def output_settings():
    """Return the numerical output interval in steps."""
    npz_every = int(os.environ.get('DENDRITE_NPZ_EVERY', os.environ.get('DENDRITE_OUTPUT_EVERY', '10000')))
    if npz_every < 1:
        raise ValueError("NPZ interval must be positive")
    return npz_every

def phase_for_output():
    return g.numpy().sum(axis=2) - PSI_GAUGE

def save_npz_fields(step: int, out_dir: str):
    """Low-frequency physical fields, never dense text or population checkpoints."""
    os.makedirs(out_dir, exist_ok=True)
    phase = phase_for_output()
    temperature = Temp.numpy()
    np.savez_compressed(os.path.join(out_dir, f'fields_{step}.npz'), step=np.asarray(step), time=np.asarray(step * dtG), dx=np.asarray(dx), phi_population=phase, psi=phase, UC=UC.numpy(), Temp=temperature, Theta=CPL * (temperature - Tm - mm * Ceq) / Latent, u=u.numpy(), FU=FU.numpy(), dphi=dPsiSource.numpy(), exactFUCorrection_field=exactFUCorrection_field.numpy())


@wp.kernel
def fused_macro_collision_source1_G(space: wp.array2d(dtype=wp.int32), psi: wp.array2d(dtype=dtype), psi0: wp.array2d(dtype=dtype), UC: wp.array2d(dtype=dtype), FU: wp.array2d(dtype=dtype), Temp: wp.array2d(dtype=dtype), Grad_psi: wp.array3d(dtype=dtype), Grad_UC: wp.array3d(dtype=dtype), fs: wp.array2d(dtype=dtype), fl: wp.array2d(dtype=dtype), as_field: wp.array2d(dtype=dtype), v: wp.array3d(dtype=dtype), tauG_field: wp.array2d(dtype=dtype), gammaG_field: wp.array2d(dtype=dtype), alphaG_field: wp.array2d(dtype=dtype), sourceOKG_field: wp.array2d(dtype=dtype), postCollisionMinG_field: wp.array2d(dtype=dtype), eqMinG_field: wp.array2d(dtype=dtype), eqPositiveG_field: wp.array2d(dtype=dtype), exactFUCorrection_field: wp.array2d(dtype=dtype), dPsiSource: wp.array2d(dtype=dtype), Jat: wp.array3d(dtype=dtype), g: wp.array3d(dtype=dtype), G: wp.array3d(dtype=dtype)):
    """Reconstruct G macros, collide G, and form local anti-trapping flux."""
    i, j = wp.tid()
    if space[i, j] == 0:
        old_phi = psi[i, j]
        psi0[i, j] = old_phi
        phi = wp.float64(0.0)
        for k in range(_fp64_Q):
            phi += g[i, j, k]
        phi -= _fp64_PSI_GAUGE
        psi[i, j] = phi
        old_vx = v[i, j, 0]
        old_vy = v[i, j, 1]
        gx = wp.float64(0.0)
        gy = wp.float64(0.0)
        for k in range(1, _fp64_Q):
            geq_old = _fp64_relbm_Geq(k, phi, old_vx, old_vy)
            gx += (g[i, j, k] - geq_old) * _fp64_ed[k, 0]
            gy += (g[i, j, k] - geq_old) * _fp64_ed[k, 1]
        denom = -(tauG_field[i, j] * _fp64_dx / wp.float64(3.0))
        gpx = gx / denom
        gpy = gy / denom
        Grad_psi[i, j, 0] = gpx
        Grad_psi[i, j, 1] = gpy
        fs_v = wp.float64(0.5) * (phi + wp.float64(1.0))
        fs[i, j] = fs_v
        fl[i, j] = wp.float64(1.0) - fs_v
        uc = UC[i, j]
        fu = wp.float64(1.0) / _fp64_Le + _fp64_MC * (wp.float64(1.0) + (wp.float64(1.0) - _fp64_k0) * uc)
        FU[i, j] = fu
        gx2 = gpx * gpx
        gy2 = gpy * gpy
        gmode = wp.sqrt(gx2 + gy2)
        mode4 = gmode * gmode * gmode * gmode
        asn = wp.float64(1.0)
        NGx = wp.float64(0.0)
        NGy = wp.float64(0.0)
        if gmode > wp.float64(1e-06):
            asn = wp.float64(1.0) - wp.float64(3.0) * _fp64_eps + wp.float64(4.0) * _fp64_eps * (gx2 * gx2 + gy2 * gy2) / mode4
            NGx = wp.float64(16.0) * _fp64_eps * asn * gpx * gy2 * (gx2 - gy2) / mode4
            NGy = wp.float64(16.0) * _fp64_eps * asn * gpy * gx2 * (gy2 - gx2) / mode4
        as_field[i, j] = asn
        vx = -NGx * _fp64_W0 * _fp64_W0 / (fu * _fp64_tau0)
        vy = -NGy * _fp64_W0 * _fp64_W0 / (fu * _fp64_tau0)
        v[i, j, 0] = vx
        v[i, j, 1] = vy
        theta = _fp64_CPL * (Temp[i, j] - _fp64_Tm - _fp64_mm * _fp64_Ceq) / _fp64_Latent
        QG_semi = (phi - _fp64_lamda * (theta + _fp64_MC * uc) * (wp.float64(1.0) - phi * phi)) * (wp.float64(1.0) - phi * phi) / (fu * _fp64_tau0)
        QF = wp.float64(0.0)
        if _fp64_USE_EXACT_FU_CORRECTION:
            gux = Grad_UC[i, j, 0]
            guy = Grad_UC[i, j, 1]
            anisotropic_flux_dot_grad_u = (asn * asn * gpx + NGx) * gux + (asn * asn * gpy + NGy) * guy
            QF = _fp64_W0 * _fp64_W0 * _fp64_MC * (wp.float64(1.0) - _fp64_k0) / (_fp64_tau0 * fu * fu) * anisotropic_flux_dot_grad_u
        exactFUCorrection_field[i, j] = QF
        QG = QG_semi + QF
        tauG = wp.float64(3.0) * (asn * asn * _fp64_W0 * _fp64_W0 / (fu * _fp64_tau0)) + wp.float64(0.5)
        tauG_field[i, j] = tauG
        pop = _fp64_vec9f()
        eq = _fp64_vec9f()
        source = _fp64_vec9f()
        eq_min = wp.float64(1e+30)
        for k in range(_fp64_Q):
            pop[k] = g[i, j, k]
            G[i, j, k] = pop[k]
            eq[k] = _fp64_relbm_Geq(k, phi, vx, vy)
            eq_min = wp.min(eq_min, eq[k])
            source[k] = _fp64_w[k] * QG * _fp64_dtG
        post, gamma, alpha_v, source_ok = _fp64_relbm_collision_source(pop, eq, source, tauG)
        gammaG_field[i, j] = gamma
        alphaG_field[i, j] = alpha_v
        sourceOKG_field[i, j] = source_ok
        eqMinG_field[i, j] = eq_min
        eq_positive = wp.float64(1.0)
        if eq_min <= wp.float64(0.0):
            eq_positive = wp.float64(0.0)
        eqPositiveG_field[i, j] = eq_positive
        post_min = wp.float64(1e+30)
        for k in range(_fp64_Q):
            g[i, j, k] = post[k]
            post_min = wp.min(post_min, post[k])
        postCollisionMinG_field[i, j] = post_min
        dpsi = phi - old_phi
        dPsiSource[i, j] = dpsi
        jat_scale = dpsi * _fp64_W0 / (wp.float64(2.0) * wp.sqrt(wp.float64(2.0))) * (wp.float64(1.0) + (wp.float64(1.0) - _fp64_k0) * uc)
        if gmode > wp.float64(1e-06):
            Jat[0, i, j] = -jat_scale * gpx / gmode
            Jat[1, i, j] = -jat_scale * gpy / gmode
        else:
            Jat[0, i, j] = wp.float64(0.0)
            Jat[1, i, j] = wp.float64(0.0)

@wp.kernel
def fused_source2_macro_collision_T(space: wp.array2d(dtype=wp.int32), Jat0: wp.array2d(dtype=dtype), Jat1: wp.array2d(dtype=dtype), psi: wp.array2d(dtype=dtype), UC: wp.array2d(dtype=dtype), Temp: wp.array2d(dtype=dtype), dPsiSource: wp.array2d(dtype=dtype), pendingTempSource: wp.array2d(dtype=dtype), pendingUCSource: wp.array2d(dtype=dtype), fs: wp.array2d(dtype=dtype), u: wp.array3d(dtype=dtype), Grad_psi: wp.array3d(dtype=dtype), Grad_Temp: wp.array3d(dtype=dtype), tauT_field: wp.array2d(dtype=dtype), gammaT_field: wp.array2d(dtype=dtype), alphaT_field: wp.array2d(dtype=dtype), sourceOKT_field: wp.array2d(dtype=dtype), postCollisionMinT_field: wp.array2d(dtype=dtype), eqMinT_field: wp.array2d(dtype=dtype), eqPositiveT_field: wp.array2d(dtype=dtype), t: wp.array3d(dtype=dtype)):
    """Take div(Jat), inject phase sources once, then collide T."""
    i, j = wp.tid()
    if space[i, j] == 0:
        is_boundary = False
        div_jat = wp.float64(0.0)
        dpsi = wp.float64(0.0)
        if not is_boundary:
            d0 = _fp64_grad_scalar(Jat0, i, j, 0)
            d1 = _fp64_grad_scalar(Jat1, i, j, 1)
            div_jat = d0 + d1
            dpsi = dPsiSource[i, j]
        phi = psi[i, j]
        uc = UC[i, j]
        k_phi = wp.float64(1.0) + _fp64_k0 - (wp.float64(1.0) - _fp64_k0) * phi
        k_U = wp.float64(1.0) + (wp.float64(1.0) - _fp64_k0) * uc
        delta_uc = (k_U * dpsi - wp.float64(2.0) * div_jat) / k_phi
        FS = fs[i, j]
        cp_eff = _fp64_CPS * FS + _fp64_CPL * (wp.float64(1.0) - FS)
        delta_temp = _fp64_Latent * dpsi / (wp.float64(2.0) * cp_eff)
        pending_t = pendingTempSource[i, j] + delta_temp
        pendingTempSource[i, j] = pending_t
        pendingUCSource[i, j] += delta_uc
        UC[i, j] = uc + delta_uc
        dPsiSource[i, j] = wp.float64(0.0)
        TTbase = wp.float64(0.0)
        for k in range(_fp64_Q):
            TTbase += t[i, j, k]
        TTbase -= _fp64_TEMP_GAUGE
        Temp[i, j] = TTbase + pending_t
        ux = u[i, j, 0]
        uy = u[i, j, 1]
        gx = wp.float64(0.0)
        gy = wp.float64(0.0)
        for k in range(1, _fp64_Q):
            teq = _fp64_relbm_Teq(k, TTbase, ux, uy)
            gx += (t[i, j, k] - teq) * _fp64_ed[k, 0]
            gy += (t[i, j, k] - teq) * _fp64_ed[k, 1]
        tauT_old = tauT_field[i, j]
        denom = -(tauT_old * _fp64_dx / wp.float64(3.0))
        gtx = gx / denom
        gty = gy / denom
        Grad_Temp[i, j, 0] = gtx
        Grad_Temp[i, j, 1] = gty
        Xeff = (_fp64_kS * FS + _fp64_kL * (wp.float64(1.0) - FS)) / cp_eff
        tauT = wp.float64(3.0) * Xeff + wp.float64(0.5)
        tauT_field[i, j] = tauT
        gpx = Grad_psi[i, j, 0]
        gpy = Grad_psi[i, j, 1]
        QT_cp = wp.float64(0.5) * Xeff * (_fp64_CPS - _fp64_CPL) / cp_eff * (gpx * gtx + gpy * gty)
        pop = _fp64_vec9f()
        eq = _fp64_vec9f()
        source = _fp64_vec9f()
        eq_min = wp.float64(1e+30)
        for k in range(_fp64_Q):
            pop[k] = t[i, j, k]
            eq[k] = _fp64_relbm_Teq(k, TTbase, ux, uy)
            eq_min = wp.min(eq_min, eq[k])
            source[k] = _fp64_w[k] * (pending_t + QT_cp * _fp64_dtT)
        post, gamma, alpha_v, source_ok = _fp64_relbm_collision_source(pop, eq, source, tauT)
        gammaT_field[i, j] = gamma
        alphaT_field[i, j] = alpha_v
        sourceOKT_field[i, j] = source_ok
        eqMinT_field[i, j] = eq_min
        eq_positive = wp.float64(1.0)
        if eq_min <= wp.float64(0.0):
            eq_positive = wp.float64(0.0)
        eqPositiveT_field[i, j] = eq_positive
        pendingTempSource[i, j] = wp.float64(0.0)
        post_min = wp.float64(1e+30)
        for k in range(_fp64_Q):
            t[i, j, k] = post[k]
            post_min = wp.min(post_min, post[k])
        postCollisionMinT_field[i, j] = post_min

@wp.kernel
def fused_macro_collision_H(space: wp.array2d(dtype=wp.int32), h: wp.array3d(dtype=dtype), UC: wp.array2d(dtype=dtype), psi: wp.array2d(dtype=dtype), u: wp.array3d(dtype=dtype), Grad_psi: wp.array3d(dtype=dtype), Grad_UC: wp.array3d(dtype=dtype), FU: wp.array2d(dtype=dtype), tauH_field: wp.array2d(dtype=dtype), gammaH_field: wp.array2d(dtype=dtype), alphaH_field: wp.array2d(dtype=dtype), sourceOKH_field: wp.array2d(dtype=dtype), postCollisionMinH_field: wp.array2d(dtype=dtype), eqMinH_field: wp.array2d(dtype=dtype), eqPositiveH_field: wp.array2d(dtype=dtype), pending_source: wp.array2d(dtype=dtype), C: wp.array2d(dtype=dtype)):
    """Reconstruct H macros and consume its pending phase source in collision."""
    i, j = wp.tid()
    if space[i, j] == 0:
        pending = pending_source[i, j]
        uc_stream = wp.float64(0.0)
        for k in range(_fp64_Q):
            uc_stream += h[i, j, k]
        uc_stream -= _fp64_UC_GAUGE
        uc = uc_stream + pending
        UC[i, j] = uc
        ux = u[i, j, 0]
        uy = u[i, j, 1]
        gx = wp.float64(0.0)
        gy = wp.float64(0.0)
        for k in range(1, _fp64_Q):
            heq = _fp64_relbm_Heq(k, uc_stream, ux, uy)
            gx += (h[i, j, k] - heq) * _fp64_ed[k, 0]
            gy += (h[i, j, k] - heq) * _fp64_ed[k, 1]
        tauH_old = tauH_field[i, j]
        denom = -(tauH_old * _fp64_dx / wp.float64(3.0))
        gux = gx / denom
        guy = gy / denom
        Grad_UC[i, j, 0] = gux
        Grad_UC[i, j, 1] = guy
        FU[i, j] = wp.float64(1.0) / _fp64_Le + _fp64_MC * (wp.float64(1.0) + (wp.float64(1.0) - _fp64_k0) * uc)
        phi = psi[i, j]
        k_phi = wp.float64(1.0) + _fp64_k0 - (wp.float64(1.0) - _fp64_k0) * phi
        DLS_phi = (wp.float64(1.0) + phi) * _fp64_DS + (wp.float64(1.0) - phi) * _fp64_DL
        Deff = DLS_phi / k_phi
        tauH = wp.float64(3.0) * Deff + wp.float64(0.5)
        tauH_field[i, j] = tauH
        uc_base = uc - pending
        gpx = Grad_psi[i, j, 0]
        gpy = Grad_psi[i, j, 1]
        k_U = wp.float64(1.0) + (wp.float64(1.0) - _fp64_k0) * uc
        C[i, j] = wp.float64(0.5) * _fp64_Ceq * k_phi * k_U
        Dpsi_DU = gpx * gux + gpy * guy
        temp1 = (wp.float64(1.0) - _fp64_k0) * DLS_phi / (k_phi * k_phi) * Dpsi_DU
        QH = -temp1
        pop = _fp64_vec9f()
        eq = _fp64_vec9f()
        source = _fp64_vec9f()
        eq_min = wp.float64(1e+30)
        for k in range(_fp64_Q):
            pop[k] = h[i, j, k]
            eq[k] = _fp64_relbm_Heq(k, uc_base, ux, uy)
            eq_min = wp.min(eq_min, eq[k])
            source[k] = _fp64_w[k] * (pending + QH * _fp64_dtH)
        post, gamma, alpha_v, source_ok = _fp64_relbm_collision_source(pop, eq, source, tauH)
        gammaH_field[i, j] = gamma
        alphaH_field[i, j] = alpha_v
        sourceOKH_field[i, j] = source_ok
        eqMinH_field[i, j] = eq_min
        eq_positive = wp.float64(1.0)
        if eq_min <= wp.float64(0.0):
            eq_positive = wp.float64(0.0)
        eqPositiveH_field[i, j] = eq_positive
        pending_source[i, j] = wp.float64(0.0)
        post_min = wp.float64(1e+30)
        for k in range(_fp64_Q):
            h[i, j, k] = post[k]
            post_min = wp.min(post_min, post[k])
        postCollisionMinH_field[i, j] = post_min

@wp.kernel
def fused_poststream_macro_TH(space: wp.array2d(dtype=wp.int32), t: wp.array3d(dtype=dtype), h: wp.array3d(dtype=dtype), Temp: wp.array2d(dtype=dtype), UC: wp.array2d(dtype=dtype), u: wp.array3d(dtype=dtype), tauT_field: wp.array2d(dtype=dtype), tauH_field: wp.array2d(dtype=dtype), Grad_Temp: wp.array3d(dtype=dtype), Grad_UC: wp.array3d(dtype=dtype), FU: wp.array2d(dtype=dtype)):
    """Refresh T/H macros and impose their fixed far-field reservoirs."""
    i, j = wp.tid()
    if space[i, j] == 0:
        is_boundary = False
        if is_boundary:
            Temp[i, j] = _fp64_T0
            UC[i, j] = _fp64_U0
            Grad_Temp[i, j, 0] = wp.float64(0.0)
            Grad_Temp[i, j, 1] = wp.float64(0.0)
            Grad_UC[i, j, 0] = wp.float64(0.0)
            Grad_UC[i, j, 1] = wp.float64(0.0)
            FU[i, j] = wp.float64(1.0) / _fp64_Le + _fp64_MC * (wp.float64(1.0) + (wp.float64(1.0) - _fp64_k0) * _fp64_U0)
            for k in range(_fp64_Q):
                t[i, j, k] = _fp64_relbm_Teq(k, _fp64_T0, wp.float64(0.0), wp.float64(0.0))
                h[i, j, k] = _fp64_relbm_Heq(k, _fp64_U0, wp.float64(0.0), wp.float64(0.0))
        else:
            TTbase = wp.float64(0.0)
            uc_base = wp.float64(0.0)
            for k in range(_fp64_Q):
                TTbase += t[i, j, k]
                uc_base += h[i, j, k]
            TTbase -= _fp64_TEMP_GAUGE
            uc_base -= _fp64_UC_GAUGE
            Temp[i, j] = TTbase
            UC[i, j] = uc_base
            ux = u[i, j, 0]
            uy = u[i, j, 1]
            gtx = wp.float64(0.0)
            gty = wp.float64(0.0)
            gux = wp.float64(0.0)
            guy = wp.float64(0.0)
            for k in range(1, _fp64_Q):
                teq = _fp64_relbm_Teq(k, TTbase, ux, uy)
                heq = _fp64_relbm_Heq(k, uc_base, ux, uy)
                gtx += (t[i, j, k] - teq) * _fp64_ed[k, 0]
                gty += (t[i, j, k] - teq) * _fp64_ed[k, 1]
                gux += (h[i, j, k] - heq) * _fp64_ed[k, 0]
                guy += (h[i, j, k] - heq) * _fp64_ed[k, 1]
            denom_t = -(tauT_field[i, j] * _fp64_dx / wp.float64(3.0))
            denom_h = -(tauH_field[i, j] * _fp64_dx / wp.float64(3.0))
            Grad_Temp[i, j, 0] = gtx / denom_t
            Grad_Temp[i, j, 1] = gty / denom_t
            Grad_UC[i, j, 0] = gux / denom_h
            Grad_UC[i, j, 1] = guy / denom_h
            FU[i, j] = wp.float64(1.0) / _fp64_Le + _fp64_MC * (wp.float64(1.0) + (wp.float64(1.0) - _fp64_k0) * uc_base)

@wp.func
def reflected_direction(q: int, rx: bool, ry: bool):
    ex = _fp64_ei[q, 0]
    ey = _fp64_ei[q, 1]
    if rx:
        ex = -ex
    if ry:
        ey = -ey
    result = int(0)
    for k in range(_fp64_Q):
        if _fp64_ei[k, 0] == ex and _fp64_ei[k, 1] == ey:
            result = k
    return result

@wp.kernel
def streamingG_bounded_kernel(space: wp.array2d(dtype=wp.int32), as_field: wp.array2d(dtype=dtype), g: wp.array3d(dtype=dtype), G: wp.array3d(dtype=dtype)):
    i, j = wp.tid()
    for q in range(_fp64_Q):
        ii = i + _fp64_ei[q, 0]
        jj = j + _fp64_ei[q, 1]
        rx = ii < 0 or ii >= _fp64_NX
        ry = jj < 0 or jj >= _fp64_NY
        k = _fp64_reflected_direction(q, rx, ry)
        ii = _fp64_clamp_i(ii, 0, _fp64_NX - 1)
        jj = _fp64_clamp_i(jj, 0, _fp64_NY - 1)
        a = as_field[i, j]
        G[ii, jj, k] = (g[i, j, q] - (wp.float64(1.0) - a * a) * G[ii, jj, k]) / (a * a)

@wp.kernel
def streaming_passive_bounded_kernel(space: wp.array2d(dtype=wp.int32), src: wp.array3d(dtype=dtype), dst: wp.array3d(dtype=dtype)):
    i, j = wp.tid()
    for q in range(_fp64_Q):
        ii = i + _fp64_ei[q, 0]
        jj = j + _fp64_ei[q, 1]
        k = _fp64_reflected_direction(q, ii < 0 or ii >= _fp64_NX, jj < 0 or jj >= _fp64_NY)
        dst[_fp64_clamp_i(ii, 0, _fp64_NX - 1), _fp64_clamp_i(jj, 0, _fp64_NY - 1), k] = src[i, j, q]

def legacy_main() -> None:
    global g, G, t, T, h, H
    output_every = output_settings()
    out_dir = os.environ.get('DENDRITE_OUTPUT_DIR', 'output_fused_farfield')
    os.makedirs(out_dir, exist_ok=True)
    wp.launch(initialize_fields, dim=dim_space, inputs=[space, rho, u, v, UC, Temp, psi, psi0, fs, fl, FU])
    wp.launch(initialize_tau_and_eq, dim=dim_space, inputs=[space, rho, u, v, UC, Temp, psi, fs, FU, as_field, tauG_field, tauH_field, tauT_field, f, g, t, h])
    wp.launch(macroF_kernel, dim=dim_space, inputs=[space, f, rho, BF, u, pressureF])
    wp.launch(macroG_kernel, dim=dim_space, inputs=[space, g, psi, psi0, v, tauG_field, Grad_psi, fs, fl])
    wp.launch(macroH_kernel, dim=dim_space, inputs=[space, h, UC, u, tauH_field, Grad_UC, FU, pendingUCSource])
    wp.launch(farfield_G_boundary_kernel, dim=dim_boundary, inputs=[psi, psi0, fs, fl, v, Grad_psi, as_field, dPsiSource, Jat, g])
    wp.launch(fused_poststream_macro_TH, dim=dim_space, inputs=[space, t, h, Temp, UC, u, tauT_field, tauH_field, Grad_Temp, Grad_UC, FU])
    wp.synchronize()
    output_fields(0, out_dir)
    print(f'Optimized schedule: nF=nG=nT=nH=1; far field psi=-1, Temp=T0, UC=U0; exact Eq.(3)+(6) correction={USE_EXACT_FU_CORRECTION}; 8 scalar launches/step')
    tip_every = int(os.environ.get('DENDRITE_TIP_EVERY', '2000'))
    last_tip_stats = append_tip_speed_csv(0, out_dir, None)
    max_steps = int(os.environ.get('DENDRITE_MAX_STEPS', str(FIG1_TARGET_STEPS) if FIG1 else '1200000'))
    start = time.time()
    for step in range(1, max_steps + 1):
        wp.launch(fused_macro_collision_source1_G, dim=dim_space, inputs=[space, psi, psi0, UC, FU, Temp, Grad_psi, Grad_UC, fs, fl, as_field, v, tauG_field, gammaG_field, alphaG_field, sourceOKG_field, postCollisionMinG_field, eqMinG_field, eqPositiveG_field, exactFUCorrection_field, dPsiSource, Jat, g, G])
        wp.launch(streamingG_bounded_kernel, dim=dim_space, inputs=[space, as_field, g, G])
        g, G = (G, g)
        wp.launch(farfield_G_boundary_kernel, dim=dim_boundary, inputs=[psi, psi0, fs, fl, v, Grad_psi, as_field, dPsiSource, Jat, g])
        wp.launch(fused_source2_macro_collision_T, dim=dim_space, inputs=[space, Jat[0], Jat[1], psi, UC, Temp, dPsiSource, pendingTempSource, pendingUCSource, fs, u, Grad_psi, Grad_Temp, tauT_field, gammaT_field, alphaT_field, sourceOKT_field, postCollisionMinT_field, eqMinT_field, eqPositiveT_field, t])
        wp.launch(streaming_passive_bounded_kernel, dim=dim_space, inputs=[space, t, T])
        t, T = (T, t)
        wp.launch(fused_macro_collision_H, dim=dim_space, inputs=[space, h, UC, psi, u, Grad_psi, Grad_UC, FU, tauH_field, gammaH_field, alphaH_field, sourceOKH_field, postCollisionMinH_field, eqMinH_field, eqPositiveH_field, pendingUCSource, C])
        wp.launch(streaming_passive_bounded_kernel, dim=dim_space, inputs=[space, h, H])
        h, H = (H, h)
        wp.launch(fused_poststream_macro_TH, dim=dim_space, inputs=[space, t, h, Temp, UC, u, tauT_field, tauH_field, Grad_Temp, Grad_UC, FU])
        if step % tip_every == 0:
            wp.synchronize()
            last_tip_stats = append_tip_speed_csv(step, out_dir, last_tip_stats)
        if step % output_every == 0 or step == max_steps:
            wp.synchronize()
            print(f'step={step}, elapsed={time.time() - start:.2f}s')
            output_fields(step, out_dir)

@wp.func
def source_projection(k: int, ux: wp.float64, uy: wp.float64):
    """Unit-density equilibrium polynomial; velocities are lattice velocities."""
    eu = _fp64_ed[k, 0] * ux + _fp64_ed[k, 1] * uy
    return _fp64_w[k] * (wp.float64(1.0) + wp.float64(3.0) * eu + wp.float64(4.5) * eu * eu - wp.float64(1.5) * (ux * ux + uy * uy))

@wp.func
def original_transport_collision(pop: vec9f, eq: vec9f, tau: wp.float64):
    """Source-free carrier. Never evaluate entropy on an inadmissible branch.

    Return collision, gamma, alpha, ghost L1 norm, validity. Roundoff in the
    conserved moment is removed in the rest population, not in a source.
    """
    valid = 1
    for k in range(_fp64_Q):
        if not wp.isfinite(pop[k]) or not wp.isfinite(eq[k]):
            valid = 0
        if pop[k] <= _fp64_ENTROPY_EPS or eq[k] <= _fp64_ENTROPY_EPS:
            valid = 0
    if not wp.isfinite(tau) or tau < wp.float64(0.5):
        valid = 0
    result = pop
    gamma = wp.float64(0.0)
    alpha_v = wp.float64(1.0)
    ghost_l1 = wp.float64(0.0)
    if valid == 1:
        ds = _fp64_vec9f()
        dh = _fp64_vec9f()
        jx = wp.float64(0.0)
        jy = wp.float64(0.0)
        for k in range(1, _fp64_Q):
            jx += (pop[k] - eq[k]) * _fp64_ed[k, 0]
            jy += (pop[k] - eq[k]) * _fp64_ed[k, 1]
        residual = wp.float64(0.0)
        for k in range(1, _fp64_Q):
            ds[k] = wp.float64(3.0) * _fp64_w[k] * (_fp64_ed[k, 0] * jx + _fp64_ed[k, 1] * jy)
            dh[k] = pop[k] - eq[k] - ds[k]
            residual += dh[k]
        dh[0] = -residual
        sh = wp.float64(0.0)
        hh = wp.float64(0.0)
        corr = wp.float64(0.0)
        mass = wp.float64(0.0)
        logref = wp.log(eq[0] / _fp64_w[0])
        for k in range(_fp64_Q):
            sh += dh[k] * ds[k] / eq[k]
            hh += dh[k] * dh[k] / eq[k]
            corr += dh[k] * (wp.log(eq[k] / _fp64_w[k]) - logref)
            ghost_l1 += wp.abs(dh[k])
            mass += eq[k]
        beta = wp.float64(0.5) / tau
        gamma = wp.float64(1.0) / beta
        if hh > _fp64_ENTROPY_EPS and ghost_l1 > _fp64_ENTROPY_GHOST_TOL * mass:
            gamma = wp.float64(1.0) / beta - (wp.float64(2.0) - wp.float64(1.0) / beta) * sh / hh + corr / (beta * hh)
        omega = _fp64_vec9f()
        total = wp.float64(0.0)
        for k in range(1, _fp64_Q):
            omega[k] = -beta * (wp.float64(2.0) * ds[k] + gamma * dh[k])
            total += omega[k]
        omega[0] = -total
        for k in range(_fp64_Q):
            if omega[k] < wp.float64(0.0):
                alpha_v = wp.min(alpha_v, (pop[k] - _fp64_ENTROPY_EPS) / -omega[k])
        alpha_v = wp.max(wp.float64(0.0), wp.min(wp.float64(1.0), alpha_v))
        if alpha_v < wp.float64(1.0):
            alpha_v *= wp.float64(0.999999)
        for k in range(_fp64_Q):
            result[k] = pop[k] + alpha_v * omega[k]
            if not wp.isfinite(result[k]) or result[k] <= _fp64_ENTROPY_EPS:
                valid = 0
    return (result, gamma, alpha_v, ghost_l1, valid)

@wp.func
def original_matrix_mrt_temperature_collision(pop: vec9f, eq: vec9f, tau: wp.float64):
    rates = _fp64_vec9f(wp.float64(1.0), wp.float64(1.0), wp.float64(1.0), wp.float64(1.0) / tau, wp.float64(1.0), wp.float64(1.0) / tau, wp.float64(1.0), wp.float64(1.0), wp.float64(1.0))
    change = _fp64_vec9f()
    norm = wp.float64(0.0)
    valid = int(1)
    for m in range(_fp64_Q):
        moment = wp.float64(0.0)
        equilibrium = wp.float64(0.0)
        for a in range(_fp64_Q):
            moment += _fp64_M[m, a] * pop[a]
            equilibrium += _fp64_M[m, a] * eq[a]
        change[m] = rates[m] * (equilibrium - moment)
    result = _fp64_vec9f()
    for a in range(_fp64_Q):
        increment = wp.float64(0.0)
        for m in range(_fp64_Q):
            increment += _fp64_invM[a, m] / wp.float64(36.0) * change[m]
        result[a] = pop[a] + increment
        norm += wp.abs(pop[a] - eq[a])
        if not wp.isfinite(result[a]):
            valid = 0
    if not wp.isfinite(tau) or tau < wp.float64(0.5):
        valid = 0
    return (result, wp.float64(2.0) * tau, wp.float64(1.0), norm, valid)

@wp.func
def entropic_transport_collision(pop: vec9f, eq: vec9f, tau: wp.float64, field: int):
    use_selected = field == 2 or wp.static(_fp64_COLLISION_SCOPE_ALL)
    if wp.static(_fp64_COLLISION_MRT) and field == 1:
        return _fp64_original_matrix_mrt_temperature_collision(pop, eq, tau)
    elif wp.static(_fp64_COLLISION_MRT) and use_selected:
        jx = wp.float64(0.0)
        jy = wp.float64(0.0)
        norm = wp.float64(0.0)
        valid = int(1)
        for q in range(_fp64_Q):
            d = pop[q] - eq[q]
            jx += _fp64_ed[q, 0] * d
            jy += _fp64_ed[q, 1] * d
            norm += wp.abs(d)
        result = _fp64_vec9f()
        total_change = wp.float64(0.0)
        for q in range(1, _fp64_Q):
            flux = wp.float64(3.0) * _fp64_w[q] * (_fp64_ed[q, 0] * jx + _fp64_ed[q, 1] * jy)
            change = -(pop[q] - eq[q]) - (wp.float64(1.0) / tau - wp.float64(1.0)) * flux
            result[q] = pop[q] + change
            total_change += change
            if not wp.isfinite(result[q]):
                valid = 0
        result[0] = pop[0] - total_change
        if not wp.isfinite(result[0]) or not wp.isfinite(tau) or tau < wp.float64(0.5):
            valid = 0
        return (result, wp.float64(2.0) * tau, wp.float64(1.0), norm, valid)
    elif wp.static(_fp64_COLLISION_BGK) and use_selected:
        result = _fp64_vec9f()
        valid = 1
        norm = wp.float64(0.0)
        for k in range(_fp64_Q):
            result[k] = pop[k] - (pop[k] - eq[k]) / tau
            norm += wp.abs(pop[k] - eq[k])
            if not wp.isfinite(result[k]) or not wp.isfinite(tau) or tau < wp.float64(0.5):
                valid = 0
        return (result, wp.float64(2.0), wp.float64(1.0), norm, valid)
    else:
        return _fp64_original_transport_collision(pop, eq, tau)

@wp.kernel
def hybrid_prepare(g_in: wp.array3d(dtype=dtype), phi: wp.array2d(dtype=dtype), uc: wp.array2d(dtype=dtype), temp: wp.array2d(dtype=dtype), gp: wp.array3d(dtype=dtype), gu: wp.array3d(dtype=dtype), gt: wp.array3d(dtype=dtype), vv: wp.array3d(dtype=dtype), aa: wp.array2d(dtype=dtype), tg: wp.array2d(dtype=dtype), tt: wp.array2d(dtype=dtype), th: wp.array2d(dtype=dtype), fu_out: wp.array2d(dtype=dtype), qf_out: wp.array2d(dtype=dtype), previous: wp.array3d(dtype=dtype), midpoint: wp.array3d(dtype=dtype), step: int, extrapolate: int, error: wp.array(dtype=wp.int32)):
    """Freeze rates at n, extrapolate each scalar rate to n+1/2 once.

    G stores Q_phi/a_s^2: its modified streaming retains the anisotropic
    capacity. Q_T and Q_U here exclude all actual phase-change increments.
    """
    i, j = wp.tid()
    if i >= 0 and j >= 0:
        pp = phi[i, j]
        uu = uc[i, j]
        fu = wp.float64(1.0) / _fp64_Le + _fp64_MC * (wp.float64(1.0) + (wp.float64(1.0) - _fp64_k0) * uu)
        kp = wp.float64(1.0) + _fp64_k0 - (wp.float64(1.0) - _fp64_k0) * pp
        cp = wp.float64(0.5) * ((wp.float64(1.0) + pp) * _fp64_CPS + (wp.float64(1.0) - pp) * _fp64_CPL)
        if fu <= wp.float64(0.0) or kp <= wp.float64(0.0) or cp <= wp.float64(0.0) or (not wp.isfinite(fu + kp + cp)):
            wp.atomic_max(error, 0, 1)
        else:
            gx = wp.float64(0.0)
            gy = wp.float64(0.0)
            for k in range(1, _fp64_Q):
                neq = g_in[i, j, k] - _fp64_relbm_Geq(k, pp, vv[i, j, 0], vv[i, j, 1])
                gx += neq * _fp64_ed[k, 0]
                gy += neq * _fp64_ed[k, 1]
            gx *= -wp.float64(3.0) / (tg[i, j] * _fp64_dx)
            gy *= -wp.float64(3.0) / (tg[i, j] * _fp64_dx)
            gp[i, j, 0] = gx
            gp[i, j, 1] = gy
            x2 = gx * gx
            y2 = gy * gy
            norm2 = x2 + y2
            av = wp.float64(1.0)
            nx = wp.float64(0.0)
            ny = wp.float64(0.0)
            if norm2 > wp.float64(1e-12):
                av = wp.float64(1.0) - wp.float64(3.0) * _fp64_eps + wp.float64(4.0) * _fp64_eps * (x2 * x2 + y2 * y2) / (norm2 * norm2)
                nx = wp.float64(16.0) * _fp64_eps * av * gx * y2 * (x2 - y2) / (norm2 * norm2)
                ny = wp.float64(16.0) * _fp64_eps * av * gy * x2 * (y2 - x2) / (norm2 * norm2)
            aa[i, j] = av
            vv[i, j, 0] = -_fp64_W0 * _fp64_W0 * nx / (fu * _fp64_tau0)
            vv[i, j, 1] = -_fp64_W0 * _fp64_W0 * ny / (fu * _fp64_tau0)
            tg[i, j] = wp.float64(0.5) + wp.float64(3.0) * _fp64_dtG * av * av * _fp64_W0 * _fp64_W0 / (fu * _fp64_tau0)
            fu_out[i, j] = fu
            qf = wp.float64(0.0)
            if _fp64_USE_EXACT_FU_CORRECTION:
                qf = _fp64_W0 * _fp64_W0 * _fp64_MC * (wp.float64(1.0) - _fp64_k0) / (_fp64_tau0 * fu * fu) * ((av * av * gx + nx) * gu[i, j, 0] + (av * av * gy + ny) * gu[i, j, 1])
            qf_out[i, j] = qf
            theta = _fp64_CPL * (temp[i, j] - _fp64_Tm - _fp64_mm * _fp64_Ceq) / _fp64_Latent
            drive = (pp - _fp64_lamda * (theta + _fp64_MC * uu) * (wp.float64(1.0) - pp * pp)) * (wp.float64(1.0) - pp * pp)
            diffusivity = ((wp.float64(1.0) + pp) * _fp64_DS + (wp.float64(1.0) - pp) * _fp64_DL) / kp
            thermal = wp.float64(0.5) * ((wp.float64(1.0) + pp) * _fp64_kS + (wp.float64(1.0) - pp) * _fp64_kL) / cp
            tt[i, j] = wp.float64(0.5) + wp.float64(3.0) * _fp64_dtT * thermal
            for field in range(3):
                rate = (drive / (fu * _fp64_tau0) + qf) / (av * av)
                if field == 1:
                    rate = wp.float64(0.5) * thermal * (_fp64_CPS - _fp64_CPL) / cp * (gx * gt[i, j, 0] + gy * gt[i, j, 1])
                elif field == 2:
                    rate = -(wp.float64(1.0) - _fp64_k0) * diffusivity / kp * (gx * gu[i, j, 0] + gy * gu[i, j, 1])
                mid = rate
                if step > 1 and extrapolate == 1:
                    mid = wp.float64(1.5) * rate - wp.float64(0.5) * previous[field, i, j]
                previous[field, i, j] = rate
                midpoint[field, i, j] = mid * _fp64_dtG

@wp.kernel
def hybrid_first_collision(field: int, pop_arr: wp.array3d(dtype=dtype), backup: wp.array3d(dtype=dtype), mid: wp.array3d(dtype=dtype), vel: wp.array3d(dtype=dtype), tau: wp.array2d(dtype=dtype), gamma_out: wp.array2d(dtype=dtype), alpha_out: wp.array2d(dtype=dtype), source_ok: wp.array2d(dtype=dtype), eqmin: wp.array2d(dtype=dtype), eqpositive: wp.array2d(dtype=dtype), postmin: wp.array2d(dtype=dtype), diag: wp.array4d(dtype=dtype), error: wp.array(dtype=wp.int32)):
    i, j = wp.tid()
    boundary = False
    gauge = _fp64_PSI_GAUGE
    if field == 1:
        gauge = _fp64_TEMP_GAUGE
    elif field == 2:
        gauge = _fp64_UC_GAUGE
    ux = wp.float64(0.0)
    uy = wp.float64(0.0)
    if field > 0:
        ux = vel[i, j, 0]
        uy = vel[i, j, 1]
    pop = _fp64_vec9f()
    mass = wp.float64(0.0)
    first_min = wp.float64(1e+30)
    for k in range(_fp64_Q):
        inc = wp.float64(0.5) * mid[field, i, j] * _fp64_source_projection(k, ux, uy)
        if boundary:
            inc = wp.float64(0.0)
        pop[k] = pop_arr[i, j, k] + inc
        mass += pop[k]
        first_min = wp.min(first_min, pop[k])
        backup[i, j, k] = pop[k]
    eq = _fp64_vec9f()
    min_eq = wp.float64(1e+30)
    for k in range(_fp64_Q):
        eq[k] = _fp64_relbm_Geq(k, mass - gauge, vel[i, j, 0], vel[i, j, 1])
        if field == 1:
            eq[k] = _fp64_relbm_Teq(k, mass - gauge, ux, uy)
        elif field == 2:
            eq[k] = _fp64_relbm_Heq(k, mass - gauge, ux, uy)
        min_eq = wp.min(min_eq, eq[k])
    post, gam, alph, ghost, valid = _fp64_entropic_transport_collision(pop, eq, tau[i, j], field)
    source_ok[i, j] = wp.float64(1.0)
    if first_min <= _fp64_ENTROPY_EPS or not wp.isfinite(mass):
        source_ok[i, j] = wp.float64(0.0)
        wp.atomic_max(error, field, 2)
    if valid == 0 and first_min > _fp64_ENTROPY_EPS and wp.isfinite(mass):
        wp.atomic_max(error, field, 3)
    gamma_out[i, j] = gam
    alpha_out[i, j] = alph
    eqmin[i, j] = min_eq
    eqpositive[i, j] = wp.float64(min_eq > _fp64_ENTROPY_EPS)
    mp = wp.float64(1e+30)
    for k in range(_fp64_Q):
        pop_arr[i, j, k] = post[k]
        mp = wp.min(mp, post[k])
    postmin[i, j] = mp
    diag[field, 0, i, j] = first_min
    diag[field, 1, i, j] = ghost
    diag[field, 5, i, j] = wp.min(diag[field, 5, i, j], wp.min(first_min, mp))
    diag[field, 6, i, j] = wp.min(diag[field, 6, i, j], alph)
    diag[field, 7, i, j] += wp.float64(alph < wp.float64(0.999999))
    diag[field, 8, i, j] = wp.max(diag[field, 8, i, j], ghost)

@wp.kernel
def hybrid_finish_phase(pop: wp.array3d(dtype=dtype), mid: wp.array3d(dtype=dtype), phi: wp.array2d(dtype=dtype), oldphi: wp.array2d(dtype=dtype), uc: wp.array2d(dtype=dtype), gp: wp.array3d(dtype=dtype), solid: wp.array2d(dtype=dtype), liquid: wp.array2d(dtype=dtype), dp: wp.array2d(dtype=dtype), jat: wp.array3d(dtype=dtype), source_ok: wp.array2d(dtype=dtype), diag: wp.array4d(dtype=dtype), error: wp.array(dtype=wp.int32)):
    i, j = wp.tid()
    pp = phi[i, j]
    oldphi[i, j] = pp
    mass = wp.float64(0.0)
    before = wp.float64(1e+30)
    after = wp.float64(1e+30)
    for k in range(_fp64_Q):
        before = wp.min(before, pop[i, j, k])
        val = pop[i, j, k] + wp.float64(0.5) * _fp64_w[k] * mid[0, i, j]
        pop[i, j, k] = val
        mass += val
        after = wp.min(after, val)
    newphi = mass - _fp64_PSI_GAUGE
    phi[i, j] = newphi
    solid[i, j] = wp.float64(0.5) * (wp.float64(1.0) + newphi)
    liquid[i, j] = wp.float64(0.5) * (wp.float64(1.0) - newphi)
    delta = newphi - pp
    dp[i, j] = delta
    gx = gp[i, j, 0]
    gy = gp[i, j, 1]
    length = wp.sqrt(gx * gx + gy * gy)
    jat[0, i, j] = wp.float64(0.0)
    jat[1, i, j] = wp.float64(0.0)
    if length > wp.float64(1e-06):
        scale = -_fp64_W0 / (wp.float64(2.0) * wp.sqrt(wp.float64(2.0))) * (wp.float64(1.0) + (wp.float64(1.0) - _fp64_k0) * uc[i, j]) * delta / length
        jat[0, i, j] = scale * gx
        jat[1, i, j] = scale * gy
    diag[0, 2, i, j] = before
    diag[0, 3, i, j] = after
    diag[0, 5, i, j] = wp.min(diag[0, 5, i, j], wp.min(before, after))
    if before <= _fp64_ENTROPY_EPS:
        wp.atomic_max(error, 0, 4)
    if after <= _fp64_ENTROPY_EPS or not wp.isfinite(mass):
        source_ok[i, j] = wp.float64(0.0)
        wp.atomic_max(error, 0, 5)

@wp.kernel
def hybrid_phase_increments(phi: wp.array2d(dtype=dtype), uc: wp.array2d(dtype=dtype), dp: wp.array2d(dtype=dtype), jx: wp.array2d(dtype=dtype), jy: wp.array2d(dtype=dtype), pt: wp.array2d(dtype=dtype), ph: wp.array2d(dtype=dtype), error: wp.array(dtype=wp.int32)):
    i, j = wp.tid()
    pt[i, j] = wp.float64(0.0)
    ph[i, j] = wp.float64(0.0)
    if i >= 0 and j >= 0:
        pp = phi[i, j]
        kp = wp.float64(1.0) + _fp64_k0 - (wp.float64(1.0) - _fp64_k0) * pp
        cp = wp.float64(0.5) * ((wp.float64(1.0) + pp) * _fp64_CPS + (wp.float64(1.0) - pp) * _fp64_CPL)
        if kp <= wp.float64(0.0) or cp <= wp.float64(0.0) or (not wp.isfinite(kp + cp)):
            wp.atomic_max(error, 2, 1)
        else:
            div = _fp64_grad_normal_vector(jx, i, j, 0) + _fp64_grad_normal_vector(jy, i, j, 1)
            pt[i, j] = _fp64_Latent * dp[i, j] / (wp.float64(2.0) * cp)
            ph[i, j] = ((wp.float64(1.0) + (wp.float64(1.0) - _fp64_k0) * uc[i, j]) * dp[i, j] - wp.float64(2.0) * div) / kp

@wp.kernel
def hybrid_finish_passive(field: int, pop: wp.array3d(dtype=dtype), mid: wp.array3d(dtype=dtype), pending: wp.array2d(dtype=dtype), vel: wp.array3d(dtype=dtype), source_ok: wp.array2d(dtype=dtype), diag: wp.array4d(dtype=dtype), error: wp.array(dtype=wp.int32)):
    i, j = wp.tid()
    before = wp.float64(1e+30)
    after_pc = wp.float64(1e+30)
    after = wp.float64(1e+30)
    mass = wp.float64(0.0)
    for k in range(_fp64_Q):
        projection = _fp64_source_projection(k, vel[i, j, 0], vel[i, j, 1])
        before = wp.min(before, pop[i, j, k])
        pc = pop[i, j, k] + pending[i, j] * projection
        val = pc + wp.float64(0.5) * mid[field, i, j] * projection
        pop[i, j, k] = val
        after_pc = wp.min(after_pc, pc)
        after = wp.min(after, val)
        mass += val
    pending[i, j] = wp.float64(0.0)
    diag[field, 2, i, j] = before
    diag[field, 3, i, j] = after
    diag[field, 4, i, j] = after_pc
    diag[field, 5, i, j] = wp.min(diag[field, 5, i, j], wp.min(before, wp.min(after_pc, after)))
    if before <= _fp64_ENTROPY_EPS:
        wp.atomic_max(error, field, 4)
    if after_pc <= _fp64_ENTROPY_EPS or after <= _fp64_ENTROPY_EPS or (not wp.isfinite(mass)):
        source_ok[i, j] = wp.float64(0.0)
        wp.atomic_max(error, field, 5)

class HybridStepper:
    """Host schedule; extra arrays are allocated only for the hybrid path."""

    def __init__(self):
        self.previous = wp.zeros((3, NX, NY), dtype=dtype)
        self.midpoint = wp.zeros((3, NX, NY), dtype=dtype)
        self.diag = wp.zeros((3, 9, NX, NY), dtype=dtype)
        self.error = wp.zeros(3, dtype=wp.int32)
        self.step = 0

    def initialize(self):
        self.step = 0
        self.previous.zero_()
        self.midpoint.zero_()
        self.error.zero_()
        history = np.zeros((3, 9, NX, NY), dtype=np.float64)
        history[:, 5] = np.inf
        history[:, 6] = 1.0
        self.diag.assign(history)
        for arr in (alphaG_field, alphaT_field, alphaH_field, sourceOKG_field, sourceOKT_field, sourceOKH_field):
            arr.fill_(1.0)
        for arr in (gammaG_field, gammaT_field, gammaH_field):
            arr.zero_()
        pendingTempSource.zero_()
        pendingUCSource.zero_()
        wp.launch(initialize_fields, dim_space, [space, rho, u, v, UC, Temp, psi, psi0, fs, fl, FU])
        wp.launch(initialize_tau_and_eq, dim_space, [space, rho, u, v, UC, Temp, psi, fs, FU, as_field, tauG_field, tauH_field, tauT_field, f, g, t, h])
        wp.launch(macroG_kernel, dim_space, [space, g, psi, psi0, v, tauG_field, Grad_psi, fs, fl])
        self.boundary_phase()
        self.refresh_passive()
        wp.synchronize()
        if np.any(space.numpy()):
            raise ValueError('Hybrid mode currently supports the obstacle-free far-field benchmark')
        if np.any(u.numpy()):
            raise ValueError('Hybrid dendrite coupling is validated only for u=0')

    def boundary_phase(self):
        pass

    def refresh_passive(self):
        wp.launch(fused_poststream_macro_TH, dim_space, [space, t, h, Temp, UC, u, tauT_field, tauH_field, Grad_Temp, Grad_UC, FU])

    def collide(self, field, pop, backup, velocity, tau, gamma, alph, ok, eqm, eqp, postm):
        wp.launch(hybrid_first_collision, dim_space, [field, pop, backup, self.midpoint, velocity, tau, gamma, alph, ok, eqm, eqp, postm, self.diag, self.error])

    def advance(self):
        global g, G, t, T, h, H
        self.step += 1
        wp.launch(hybrid_prepare, dim_space, [g, psi, UC, Temp, Grad_psi, Grad_UC, Grad_Temp, v, as_field, tauG_field, tauT_field, tauH_field, FU, exactFUCorrection_field, self.previous, self.midpoint, self.step, int(SOURCE_PREDICTOR == 'extrapolated'), self.error])
        self.collide(0, g, G, v, tauG_field, gammaG_field, alphaG_field, sourceOKG_field, eqMinG_field, eqPositiveG_field, postCollisionMinG_field)
        wp.launch(streamingG_bounded_kernel, dim_space, [space, as_field, g, G])
        g, G = (G, g)
        self.boundary_phase()
        wp.launch(hybrid_finish_phase, dim_space, [g, self.midpoint, psi, psi0, UC, Grad_psi, fs, fl, dPsiSource, Jat, sourceOKG_field, self.diag, self.error])
        self.boundary_phase()
        wp.launch(hybrid_phase_increments, dim_space, [psi, UC, dPsiSource, Jat[0], Jat[1], pendingTempSource, pendingUCSource, self.error])
        self.collide(1, t, T, u, tauT_field, gammaT_field, alphaT_field, sourceOKT_field, eqMinT_field, eqPositiveT_field, postCollisionMinT_field)
        wp.launch(streaming_passive_bounded_kernel, dim_space, [space, t, T])
        t, T = (T, t)
        wp.launch(hybrid_finish_passive, dim_space, [1, t, self.midpoint, pendingTempSource, u, sourceOKT_field, self.diag, self.error])
        self.collide(2, h, H, u, tauH_field, gammaH_field, alphaH_field, sourceOKH_field, eqMinH_field, eqPositiveH_field, postCollisionMinH_field)
        wp.launch(streaming_passive_bounded_kernel, dim_space, [space, h, H])
        h, H = (H, h)
        wp.launch(hybrid_finish_passive, dim_space, [2, h, self.midpoint, pendingUCSource, u, sourceOKH_field, self.diag, self.error])
        self.refresh_passive()

    def check(self):
        codes = self.error.numpy()
        if np.any(codes):
            raise FloatingPointError(f'Hybrid step {self.step}: G/T/H error codes={codes.tolist()}; 1=coefficient, 2=first source, 3=carrier input/collision, 4=streaming, 5=phase-change/second source. Sources were not clipped or attenuated. Review dt/gauge/source discretization.')

    def diagnostics(self):
        self.check()
        arrays = [g.numpy(), t.numpy(), h.numpy()]
        ph = psi.numpy().astype(np.float64)
        uu = UC.numpy().astype(np.float64)
        tv = Temp.numpy().astype(np.float64)
        cc = 0.5 * (1.0 + k0 - (1.0 - k0) * ph) * (1.0 + (1.0 - k0) * uu)
        report = {'step': self.step, 'source_scheme': 'hybrid', 'source_predictor': SOURCE_PREDICTOR, 'DS': DS, 'DL': DL, 'Le': Le, 'exact_fu_correction': USE_EXACT_FU_CORRECTION, 'phase_sum': float(ph[1:-1, 1:-1].sum()), 'enthalpy_inventory': float((tv - 0.5 * Latent / CPL * ph)[1:-1, 1:-1].sum()), 'concentration_inventory': float(cc[1:-1, 1:-1].sum()), 'concentration_min': float(cc.min()), 'inventory_note': 'Fixed reservoirs; inventories are not closed-boundary conservation residuals', 'phi_moment_max_error': float(np.max(np.abs(arrays[0].astype(float).sum(2) - PSI_GAUGE - ph))), 'pending_max': float(max(np.max(np.abs(pendingTempSource.numpy())), np.max(np.abs(pendingUCSource.numpy())))), 'fields': {}}
        dg = self.diag.numpy()
        for n, (label, pop, al, ga) in enumerate(zip('GTH', arrays, [alphaG_field, alphaT_field, alphaH_field], [gammaG_field, gammaT_field, gammaH_field])):
            av, gv = (al.numpy(), ga.numpy())
            item = {'population_min': float(pop.min()), 'alpha_min': float(av.min()), 'limited_fraction': float(np.mean(av < 0.999999)), 'gamma_min': float(gv.min()), 'gamma_max': float(gv.max())}
            if self.step:
                item.update(first_half_min=float(dg[n, 0].min()), ghost_l1_max=float(dg[n, 1].max()), transport_stream_min=float(dg[n, 2].min()), second_half_min=float(dg[n, 3].min()), all_steps_population_min=float(dg[n, 5].min()), all_steps_alpha_min=float(dg[n, 6].min()), all_steps_limited_node_fraction=float(dg[n, 7].astype(float).sum() / (self.step * NX * NY)), all_steps_ghost_l1_max=float(dg[n, 8].max()))
                if n:
                    item['phase_increment_min'] = float(dg[n, 4].min())
            report['fields'][label] = item
        return report

def hybrid_main():
    from pathlib import Path
    import hashlib
    max_steps = int(os.environ.get('DENDRITE_MAX_STEPS', str(FIG1_TARGET_STEPS) if FIG1 else '1200000'))
    every = output_settings()
    check_every = int(os.environ.get('DENDRITE_CHECK_EVERY', '1'))
    tip_every = int(os.environ.get('DENDRITE_TIP_EVERY', '2000'))
    if max_steps < 0 or min(every, check_every, tip_every) < 1:
        raise ValueError('Invalid step/output/check interval')
    out = Path(os.environ.get('DENDRITE_OUTPUT_DIR', 'output_ramirez2005_fig1' if FIG1 else 'output_hybrid_feng'))
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'hybrid_diagnostics.jsonl').exists():
        raise FileExistsError(f'Existing hybrid run in {out}; use a fresh output directory')
    metadata = dict(source_scheme=SOURCE_SCHEME, source_predictor=SOURCE_PREDICTOR, parameter_set=PARAMETER_SET, paper_dx=PAPER_DX, paper_dt=PAPER_DT, D_tilde=DL * tau0 / W0 ** 2, d0=d0, Ceq=Ceq, mm=mm, undercooling=UNDERCOOLING, fig1_target_time=FIG1_TARGET_TIME, fig1_target_steps=FIG1_TARGET_STEPS, final_time_alpha_over_d0_squared=max_steps * dtG * alpha / d0 ** 2, boundary=SCALAR_BOUNDARY_MODE, geometry='full centered dendrite, uniform mesh', paper_reference='Ramirez & Beckermann, Acta Materialia 53 (2005) 1721-1736, Fig. 1, pp.1724-1726', solver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), grid=[NX, NY], steps=max_steps, check_every=check_every, seed_radius=SEED_RADIUS, npz_every=every, field_format='npz', dt=dtG, dx=dx, DL=DL, DS=DS, alpha=alpha, Le=Le, W0=W0, tau0=tau0, k0=k0, MC=MC, anisotropy=eps, lambda_=lamda, T0=T0, U0=U0, gauges=[PSI_GAUGE, TEMP_GAUGE, UC_GAUGE], exact_fu_correction=USE_EXACT_FU_CORRECTION, warp=wp.__version__, device=str(wp.get_device()), note='Single-rate no-flow; sequential multiphysics; no global second-order/H-theorem claim')
    (out / 'run_manifest.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    runner = HybridStepper()
    runner.initialize()

    def save():
        report = runner.diagnostics()
        with (out / 'hybrid_diagnostics.jsonl').open('a', encoding='utf-8') as fp:
            fp.write(json.dumps(report) + '\n')
        output_fields(runner.step, str(out))
        print(json.dumps(report), flush=True)
    save()
    last_tip = append_tip_speed_csv(0, str(out), None)
    start = time.time()
    for step in range(1, max_steps + 1):
        runner.advance()
        if step % check_every == 0:
            runner.check()
        if step % tip_every == 0 or step == max_steps:
            last_tip = append_tip_speed_csv(step, str(out), last_tip)
        if step % every == 0 or step == max_steps:
            save()
    print(f'Hybrid completed {max_steps} steps in {time.time() - start:.3f}s', flush=True)

def main():
    if SOURCE_SCHEME == 'hybrid':
        hybrid_main()
    else:
        legacy_main()

class LegacyStepper:

    def __init__(self):
        self.step = 0

    def initialize(self):
        self.step = 0
        wp.launch(initialize_fields, dim=dim_space, inputs=[space, rho, u, v, UC, Temp, psi, psi0, fs, fl, FU])
        wp.launch(initialize_tau_and_eq, dim=dim_space, inputs=[space, rho, u, v, UC, Temp, psi, fs, FU, as_field, tauG_field, tauH_field, tauT_field, f, g, t, h])
        wp.launch(macroF_kernel, dim=dim_space, inputs=[space, f, rho, BF, u, pressureF])
        wp.launch(macroG_kernel, dim=dim_space, inputs=[space, g, psi, psi0, v, tauG_field, Grad_psi, fs, fl])
        wp.launch(macroH_kernel, dim=dim_space, inputs=[space, h, UC, u, tauH_field, Grad_UC, FU, pendingUCSource])
        wp.launch(farfield_G_boundary_kernel, dim=dim_boundary, inputs=[psi, psi0, fs, fl, v, Grad_psi, as_field, dPsiSource, Jat, g])
        wp.launch(fused_poststream_macro_TH, dim=dim_space, inputs=[space, t, h, Temp, UC, u, tauT_field, tauH_field, Grad_Temp, Grad_UC, FU])
        wp.synchronize()

    def advance(self):
        global g, G, t, T, h, H
        self.step += 1
        wp.launch(fused_macro_collision_source1_G, dim=dim_space, inputs=[space, psi, psi0, UC, FU, Temp, Grad_psi, Grad_UC, fs, fl, as_field, v, tauG_field, gammaG_field, alphaG_field, sourceOKG_field, postCollisionMinG_field, eqMinG_field, eqPositiveG_field, exactFUCorrection_field, dPsiSource, Jat, g, G])
        wp.launch(streamingG_bounded_kernel, dim=dim_space, inputs=[space, as_field, g, G])
        g, G = (G, g)
        wp.launch(farfield_G_boundary_kernel, dim=dim_boundary, inputs=[psi, psi0, fs, fl, v, Grad_psi, as_field, dPsiSource, Jat, g])
        wp.launch(fused_source2_macro_collision_T, dim=dim_space, inputs=[space, Jat[0], Jat[1], psi, UC, Temp, dPsiSource, pendingTempSource, pendingUCSource, fs, u, Grad_psi, Grad_Temp, tauT_field, gammaT_field, alphaT_field, sourceOKT_field, postCollisionMinT_field, eqMinT_field, eqPositiveT_field, t])
        wp.launch(streaming_passive_bounded_kernel, dim=dim_space, inputs=[space, t, T])
        t, T = (T, t)
        wp.launch(fused_macro_collision_H, dim=dim_space, inputs=[space, h, UC, psi, u, Grad_psi, Grad_UC, FU, tauH_field, gammaH_field, alphaH_field, sourceOKH_field, postCollisionMinH_field, eqMinH_field, eqPositiveH_field, pendingUCSource, C])
        wp.launch(streaming_passive_bounded_kernel, dim=dim_space, inputs=[space, h, H])
        h, H = (H, h)
        wp.launch(fused_poststream_macro_TH, dim=dim_space, inputs=[space, t, h, Temp, UC, u, tauT_field, tauH_field, Grad_Temp, Grad_UC, FU])

@wp.kernel
def ablation_metrics(pg: wp.array3d(dtype=dtype), pt: wp.array3d(dtype=dtype), ph: wp.array3d(dtype=dtype), tg: wp.array2d(dtype=dtype), tt: wp.array2d(dtype=dtype), th: wp.array2d(dtype=dtype), ag: wp.array2d(dtype=dtype), at: wp.array2d(dtype=dtype), ah: wp.array2d(dtype=dtype), out: wp.array(dtype=dtype), flags: wp.array(dtype=wp.int32)):
    i, j = wp.tid()
    if i > 0 and j > 0 and (i < _fp64_NX - 1) and (j < _fp64_NY - 1):
        p = -_fp64_PSI_GAUGE
        temp = -_fp64_TEMP_GAUGE
        uc = -_fp64_UC_GAUGE
        for k in range(_fp64_Q):
            p += pg[i, j, k]
            temp += pt[i, j, k]
            uc += ph[i, j, k]
            wp.atomic_min(out, 0, pg[i, j, k])
            wp.atomic_min(out, 1, pt[i, j, k])
            wp.atomic_min(out, 2, ph[i, j, k])
            if not wp.isfinite(pg[i, j, k]) or not wp.isfinite(pt[i, j, k]) or (not wp.isfinite(ph[i, j, k])):
                wp.atomic_add(flags, 0, 1)
        kval = wp.float64(1.0) + _fp64_k0 - (wp.float64(1.0) - _fp64_k0) * p
        fval = wp.float64(1.0) / _fp64_Le + _fp64_MC * (wp.float64(1.0) + (wp.float64(1.0) - _fp64_k0) * uc)
        cval = wp.float64(0.5) * kval * (wp.float64(1.0) + (wp.float64(1.0) - _fp64_k0) * uc)
        theta = _fp64_CPL * (temp - _fp64_Tm - _fp64_mm * _fp64_Ceq) / _fp64_Latent
        wp.atomic_min(out, 3, p)
        wp.atomic_min(out, 4, uc)
        wp.atomic_min(out, 5, theta)
        wp.atomic_min(out, 6, cval)
        wp.atomic_min(out, 7, kval)
        wp.atomic_min(out, 8, fval)
        wp.atomic_min(out, 9, tg[i, j])
        wp.atomic_min(out, 10, tt[i, j])
        wp.atomic_min(out, 11, th[i, j])
        wp.atomic_min(out, 12, ag[i, j])
        wp.atomic_min(out, 13, at[i, j])
        wp.atomic_min(out, 14, ah[i, j])
        wp.atomic_max(out, 15, p)
        wp.atomic_max(out, 16, uc)
        wp.atomic_max(out, 17, theta)
        wp.atomic_max(out, 18, cval)
        if ag[i, j] < wp.float64(0.999999) or at[i, j] < wp.float64(0.999999) or ah[i, j] < wp.float64(0.999999):
            wp.atomic_add(flags, 1, 1)
        if not wp.isfinite(p + uc + theta + cval + kval + fval):
            wp.atomic_add(flags, 2, 1)

@wp.kernel
def ablation_collision_oracle(p: wp.array2d(dtype=dtype), e: wp.array2d(dtype=dtype), s: wp.array2d(dtype=dtype), out: wp.array2d(dtype=dtype)):
    n = wp.tid()
    pv = _fp64_vec9f()
    ev = _fp64_vec9f()
    sv = _fp64_vec9f()
    for k in range(_fp64_Q):
        pv[k] = p[n, k]
        ev[k] = e[n, k]
        sv[k] = s[n, k]
    result, gamma, alph, ok = _fp64_relbm_collision_source(pv, ev, sv, wp.float64(0.53))
    for k in range(_fp64_Q):
        out[n, k] = result[k]

@wp.func
def mr_phase_increment(uc: wp.float64, phi_new: wp.float64, delta_phi: wp.float64, div_integral: wp.float64):
    kp = wp.float64(1.0) + _fp64_k0 - (wp.float64(1.0) - _fp64_k0) * phi_new
    return ((wp.float64(1.0) + (wp.float64(1.0) - _fp64_k0) * uc) * delta_phi - wp.float64(2.0) * div_integral) / kp

@wp.kernel
def mr_solute_source(pop: wp.array3d(dtype=dtype), phi: wp.array2d(dtype=dtype), dp: wp.array2d(dtype=dtype), uc: wp.array2d(dtype=dtype), jx: wp.array2d(dtype=dtype), jy: wp.array2d(dtype=dtype), mid: wp.array3d(dtype=dtype), accum: wp.array3d(dtype=dtype), diagnostics: wp.array3d(dtype=dtype), error: wp.array(dtype=wp.int32), inject: int):
    i, j = wp.tid()
    if i >= 0 and j >= 0:
        div = _fp64_grad_normal_vector(jx, i, j, 0) + _fp64_grad_normal_vector(jy, i, j, 1)
        accum[0, i, j] += dp[i, j]
        accum[1, i, j] += div
        accum[2, i, j] += mid[2, i, j]
        if inject == 1:
            kp = wp.float64(1.0) + _fp64_k0 - (wp.float64(1.0) - _fp64_k0) * phi[i, j]
            if kp <= 0 or not wp.isfinite(kp):
                wp.atomic_max(error, 2, 1)
            else:
                du_phase = _fp64_mr_phase_increment(uc[i, j], phi[i, j], accum[0, i, j], accum[1, i, j])
                du = du_phase + accum[2, i, j]
                before = wp.float64(0.0)
                for q in range(_fp64_Q):
                    before += pop[i, j, q]
                rest = wp.float64(0.0)
                for q in range(1, _fp64_Q):
                    pop[i, j, q] += _fp64_w[q] * du
                    rest += pop[i, j, q]
                pop[i, j, 0] = before + du - rest
                minimum = pop[i, j, 0]
                for q in range(1, _fp64_Q):
                    minimum = wp.min(minimum, pop[i, j, q])
                diagnostics[0, i, j] = wp.max(diagnostics[0, i, j], wp.abs(du))
                diagnostics[1, i, j] = wp.max(diagnostics[1, i, j], wp.abs(du_phase))
                diagnostics[2, i, j] = wp.max(diagnostics[2, i, j], wp.abs(accum[2, i, j]))
                diagnostics[3, i, j] = wp.max(diagnostics[3, i, j], wp.abs(accum[0, i, j]))
                diagnostics[4, i, j] = wp.max(diagnostics[4, i, j], wp.abs(accum[1, i, j]))
                if minimum <= _fp64_ENTROPY_EPS or not wp.isfinite(du):
                    wp.atomic_max(error, 2, 5)
                for a in range(3):
                    accum[a, i, j] = wp.float64(0.0)

@wp.kernel
def mr_h_collision(pop: wp.array3d(dtype=dtype), phi: wp.array2d(dtype=dtype), velocity: wp.array3d(dtype=dtype), tau: wp.array2d(dtype=dtype), gam: wp.array2d(dtype=dtype), alph: wp.array2d(dtype=dtype), diag: wp.array4d(dtype=dtype), error: wp.array(dtype=wp.int32)):
    i, j = wp.tid()
    pp = phi[i, j]
    kp = wp.float64(1.0) + _fp64_k0 - (wp.float64(1.0) - _fp64_k0) * pp
    tauv = wp.float64(0.5) + wp.float64(3.0) * _fp64_dtH * ((wp.float64(1.0) + pp) * _fp64_DS + (wp.float64(1.0) - pp) * _fp64_DL) / kp
    tau[i, j] = tauv
    pv = _fp64_vec9f()
    eq = _fp64_vec9f()
    mass = wp.float64(0.0)
    for q in range(_fp64_Q):
        pv[q] = pop[i, j, q]
        mass += pv[q]
    for q in range(_fp64_Q):
        eq[q] = _fp64_relbm_Heq(q, mass - _fp64_UC_GAUGE, velocity[i, j, 0], velocity[i, j, 1])
    post, gamma, alpha_v, ghost, valid = _fp64_entropic_transport_collision(pv, eq, tauv, 2)
    gam[i, j] = gamma
    alph[i, j] = alpha_v
    minimum = post[0]
    for q in range(_fp64_Q):
        pop[i, j, q] = post[q]
        minimum = wp.min(minimum, post[q])
    diag[2, 5, i, j] = wp.min(diag[2, 5, i, j], minimum)
    diag[2, 6, i, j] = wp.min(diag[2, 6, i, j], alpha_v)
    diag[2, 7, i, j] += wp.float64(alpha_v < wp.float64(0.999999))
    diag[2, 8, i, j] = wp.max(diag[2, 8, i, j], ghost)
    if valid == 0:
        wp.atomic_max(error, 2, 3)

class MultirateStepper(HybridStepper):
    """Same discrete equations and temporal ordering for BGK and entropy.

    r=1 accumulated and immediate are the same executable launch sequence.
    r>1 changes only the time at which accumulated solute sources are applied.
    The solute carrier advances once per coarse interval, after source injection.
    This sequential splitting is not claimed to be globally second order.
    """

    def __init__(self, source_mode='immediate'):
        super().__init__()
        if source_mode not in ('immediate', 'accumulated'):
            raise ValueError(source_mode)
        self.source_mode = source_mode
        self.accum = wp.zeros((3, NX, NY), dtype=dtype)
        self.source_diag = wp.zeros((5, NX, NY), dtype=dtype)

    def initialize(self):
        super().initialize()
        self.accum.zero_()
        self.source_diag.zero_()
        wp.launch(jfm_reset_g, dim_space, [psi, g, v, tauG_field, as_field, Grad_psi])
        wp.synchronize()

    def refresh_passive(self):
        super().refresh_passive()
        if HC_READY:
            wp.launch(hc_macro, dim_space, [hc, psi, UC, FU, self.error])
            wp.launch(hc_gradient, dim_space, [UC, Grad_UC])

    def advance(self):
        global g, G, t, T, h, H
        self.step += 1
        wp.launch(jfm_hybrid_prepare, dim_space, [g, psi, UC, Temp, Grad_psi, Grad_UC, Grad_Temp, v, as_field, tauG_field, tauT_field, tauH_field, FU, exactFUCorrection_field, self.previous, self.midpoint, self.step, int(SOURCE_PREDICTOR == 'extrapolated'), self.error])
        wp.launch(jfm_collide_g, dim_space, [psi, UC, Temp, g, G, tauG_field, gammaG_field, alphaG_field, sourceOKG_field, eqMinG_field, eqPositiveG_field, postCollisionMinG_field, self.diag, self.error])
        wp.launch(streamingG_bounded_kernel, dim_space, [space, as_field, g, G])
        g, G = (G, g)
        self.boundary_phase()
        wp.launch(jfm_finish_phase, dim_space, [g, self.midpoint, psi, psi0, UC, Grad_psi, fs, fl, dPsiSource, Jat, sourceOKG_field, self.diag, self.error])
        self.boundary_phase()
        wp.launch(hybrid_phase_increments, dim_space, [psi, UC, dPsiSource, Jat[0], Jat[1], pendingTempSource, pendingUCSource, self.error])
        self.collide(1, t, T, u, tauT_field, gammaT_field, alphaT_field, sourceOKT_field, eqMinT_field, eqPositiveT_field, postCollisionMinT_field)
        wp.launch(streaming_passive_bounded_kernel, dim_space, [space, t, T])
        t, T = (T, t)
        wp.launch(hybrid_finish_passive, dim_space, [1, t, self.midpoint, pendingTempSource, u, sourceOKT_field, self.diag, self.error])
        global hc, HC
        wp.launch(hc_collide, dim_space, [hc, psi, u, tauH_field, gammaH_field, alphaH_field, hc_diagnostics, self.error])
        wp.launch(hc_antitrap, dim_space, [hc, Jat, hc_diagnostics, self.error])
        wp.launch(hc_stream, dim_space, [hc, HC])
        hc, HC = (HC, hc)
        self.refresh_passive()

@wp.kernel
def mr_uniform_source_test(phi_old: wp.float64, phi_new: wp.float64, uv: wp.array(dtype=dtype), tv: wp.array(dtype=dtype)):
    i = wp.tid()
    uv[i] += _fp64_mr_phase_increment(uv[i], phi_new, phi_new - phi_old, wp.float64(0.0))
    tv[i] += wp.float64(0.5) * (phi_new - phi_old)

@wp.kernel
def mr_periodic_diffusion(src: wp.array3d(dtype=dtype), dst: wp.array3d(dtype=dtype), tau: wp.float64):
    i, j = wp.tid()
    pv = _fp64_vec9f()
    eq = _fp64_vec9f()
    mass = wp.float64(0.0)
    for q in range(_fp64_Q):
        pv[q] = src[i, j, q]
        mass += pv[q]
    for q in range(_fp64_Q):
        eq[q] = _fp64_w[q] * mass
    post, gamma, alpha_v, ghost, valid = _fp64_entropic_transport_collision(pv, eq, tau, 2)
    for q in range(_fp64_Q):
        ii = (i + _fp64_NX + _fp64_ei[q, 0]) % _fp64_NX
        jj = (j + _fp64_NY + _fp64_ei[q, 1]) % _fp64_NY
        dst[ii, jj, q] = post[q]

@wp.kernel
def jfm_hybrid_prepare(g_in: wp.array3d(dtype=dtype), phi: wp.array2d(dtype=dtype), uc: wp.array2d(dtype=dtype), temp: wp.array2d(dtype=dtype), gp: wp.array3d(dtype=dtype), gu: wp.array3d(dtype=dtype), gt: wp.array3d(dtype=dtype), vv: wp.array3d(dtype=dtype), aa: wp.array2d(dtype=dtype), tg: wp.array2d(dtype=dtype), tt: wp.array2d(dtype=dtype), th: wp.array2d(dtype=dtype), fu_out: wp.array2d(dtype=dtype), qf_out: wp.array2d(dtype=dtype), previous: wp.array3d(dtype=dtype), midpoint: wp.array3d(dtype=dtype), step: int, extrapolate: int, error: wp.array(dtype=wp.int32)):
    """Freeze rates at n, extrapolate each scalar rate to n+1/2 once.

    G stores Q_phi/a_s^2: its modified streaming retains the anisotropic
    capacity. Q_T and Q_U here exclude all actual phase-change increments.
    """
    i, j = wp.tid()
    if i >= 0 and j >= 0:
        pp = phi[i, j]
        uu = uc[i, j]
        fu = wp.float64(1.0) / _fp64_Le + _fp64_MC * (wp.float64(1.0) + (wp.float64(1.0) - _fp64_k0) * uu)
        kp = wp.float64(1.0) + _fp64_k0 - (wp.float64(1.0) - _fp64_k0) * pp
        cp = wp.float64(0.5) * ((wp.float64(1.0) + pp) * _fp64_CPS + (wp.float64(1.0) - pp) * _fp64_CPL)
        if fu <= wp.float64(0.0) or kp <= wp.float64(0.0) or cp <= wp.float64(0.0) or (not wp.isfinite(fu + kp + cp)):
            wp.atomic_max(error, 0, 1)
        else:
            gx = wp.float64(0.0)
            gy = wp.float64(0.0)
            for k in range(1, _fp64_Q):
                neq = g_in[i, j, k] - _fp64_w[k] * (pp + _fp64_JFM_GAUGE)
                gx += neq * _fp64_ed[k, 0]
                gy += neq * _fp64_ed[k, 1]
            gx *= -wp.float64(3.0) / (tg[i, j] * _fp64_dx)
            gy *= -wp.float64(3.0) / (tg[i, j] * _fp64_dx)
            gp[i, j, 0] = gx
            gp[i, j, 1] = gy
            av = wp.float64(1.0)
            aa[i, j] = wp.float64(1.0)
            vv[i, j, 0] = wp.float64(0.0)
            vv[i, j, 1] = wp.float64(0.0)
            tg[i, j] = wp.float64(0.5) + wp.float64(3.0) * _fp64_dtG * _fp64_JFM_DG
            fu_out[i, j] = fu
            qf_out[i, j] = wp.float64(0.0)
            diffusivity = ((wp.float64(1.0) + pp) * _fp64_DS + (wp.float64(1.0) - pp) * _fp64_DL) / kp
            thermal = wp.float64(0.5) * ((wp.float64(1.0) + pp) * _fp64_kS + (wp.float64(1.0) - pp) * _fp64_kL) / cp
            tt[i, j] = wp.float64(0.5) + wp.float64(3.0) * _fp64_dtT * thermal
            for field in range(3):
                rate = wp.float64(0.0)
                if field == 1:
                    rate = wp.float64(0.5) * thermal * (_fp64_CPS - _fp64_CPL) / cp * (gx * gt[i, j, 0] + gy * gt[i, j, 1])
                elif field == 2:
                    rate = -(wp.float64(1.0) - _fp64_k0) * diffusivity / kp * (gx * gu[i, j, 0] + gy * gu[i, j, 1])
                mid = rate
                if step > 1 and extrapolate == 1:
                    mid = wp.float64(1.5) * rate - wp.float64(0.5) * previous[field, i, j]
                previous[field, i, j] = rate
                midpoint[field, i, j] = mid * _fp64_dtG

@wp.kernel
def jfm_reset_g(phi: wp.array2d(dtype=dtype), pop: wp.array3d(dtype=dtype), vel: wp.array3d(dtype=dtype), tau: wp.array2d(dtype=dtype), aa: wp.array2d(dtype=dtype), gp: wp.array3d(dtype=dtype)):
    i, j = wp.tid()
    vel[i, j, 0] = wp.float64(0.0)
    vel[i, j, 1] = wp.float64(0.0)
    aa[i, j] = wp.float64(1.0)
    gp[i, j, 0] = wp.float64(0.0)
    gp[i, j, 1] = wp.float64(0.0)
    tau[i, j] = wp.float64(0.5) + wp.float64(3.0) * _fp64_dtG * _fp64_JFM_DG
    for q in range(_fp64_Q):
        pop[i, j, q] = _fp64_w[q] * (phi[i, j] + _fp64_JFM_GAUGE)

@wp.kernel
def jfm_collide_g(phi: wp.array2d(dtype=dtype), uc: wp.array2d(dtype=dtype), temp: wp.array2d(dtype=dtype), pop: wp.array3d(dtype=dtype), backup: wp.array3d(dtype=dtype), tau: wp.array2d(dtype=dtype), gamma: wp.array2d(dtype=dtype), alpha_out: wp.array2d(dtype=dtype), source_ok: wp.array2d(dtype=dtype), eq_min: wp.array2d(dtype=dtype), eq_positive: wp.array2d(dtype=dtype), post_min: wp.array2d(dtype=dtype), diag: wp.array4d(dtype=dtype), error: wp.array(dtype=wp.int32)):
    i, j = wp.tid()
    p = phi[i, j]
    C_total = _fp64_Ceq * wp.float64(0.5) * (wp.float64(1.0) + _fp64_k0 - (wp.float64(1.0) - _fp64_k0) * p) * (wp.float64(1.0) + (wp.float64(1.0) - _fp64_k0) * uc[i, j])
    theta = (temp[i, j] - _fp64_Tm - _fp64_mm * C_total) / _fp64_JFM_DTREF
    Qpsi = _fp64_JFM_DG / (wp.float64(2.0) * _fp64_JFM_EPS * _fp64_JFM_EPS) * (p - p * p * p - theta * (wp.float64(1.0) - p * p))
    tg = wp.float64(0.5) + wp.float64(3.0) * _fp64_dtG * _fp64_JFM_DG
    tau[i, j] = tg
    mass = p + _fp64_JFM_GAUGE
    eq = _fp64_vec9f()
    eq[0] = mass
    eq[1] = -wp.float64(2.0) * mass
    eq[2] = mass
    rates = _fp64_vec9f(wp.float64(1.0), wp.float64(1.0), wp.float64(1.0), wp.float64(1.0) / tg, wp.float64(1.0), wp.float64(1.0) / tg, wp.float64(1.0), wp.float64(1.0), wp.float64(1.0))
    change = _fp64_vec9f()
    minimum = wp.float64(1e+30)
    before = wp.float64(1e+30)
    for m in range(_fp64_Q):
        moment = wp.float64(0.0)
        for q in range(_fp64_Q):
            moment += _fp64_M[m, q] * pop[i, j, q]
        change[m] = (eq[m] - moment) * rates[m]
    for q in range(_fp64_Q):
        increment = wp.float64(0.0)
        for m in range(_fp64_Q):
            increment += _fp64_invM[q, m] / wp.float64(36.0) * change[m]
        before = wp.min(before, pop[i, j, q])
        value = pop[i, j, q] + increment + _fp64_w[q] * Qpsi * _fp64_dtG
        pop[i, j, q] = value
        backup[i, j, q] = value
        minimum = wp.min(minimum, value)
        if not wp.isfinite(value):
            wp.atomic_max(error, 0, 3)
    if not wp.isfinite(Qpsi) or not wp.isfinite(tg):
        wp.atomic_max(error, 0, 1)
    gamma[i, j] = wp.float64(2.0) * tg
    alpha_out[i, j] = wp.float64(1.0)
    source_ok[i, j] = wp.float64(1.0)
    eq_min[i, j] = mass / wp.float64(36.0)
    eq_positive[i, j] = wp.float64(mass > wp.float64(0.0))
    post_min[i, j] = minimum
    diag[0, 0, i, j] = before
    diag[0, 1, i, j] = wp.float64(0.0)
    diag[0, 5, i, j] = wp.min(diag[0, 5, i, j], minimum)

@wp.kernel
def jfm_finish_phase(mask: wp.array2d(dtype=wp.int32), pop: wp.array3d(dtype=dtype), mid: wp.array3d(dtype=dtype), phi: wp.array2d(dtype=dtype), oldphi: wp.array2d(dtype=dtype), uc: wp.array2d(dtype=dtype), gp: wp.array3d(dtype=dtype), solid: wp.array2d(dtype=dtype), liquid: wp.array2d(dtype=dtype), dp: wp.array2d(dtype=dtype), jat: wp.array3d(dtype=dtype), source_ok: wp.array2d(dtype=dtype), diag: wp.array4d(dtype=dtype), error: wp.array(dtype=wp.int32)):
    i, j = wp.tid()
    if mask[i,j] == 1:
        return
    pp = phi[i, j]
    oldphi[i, j] = pp
    mass = wp.float64(0.0)
    before = wp.float64(1e+30)
    after = wp.float64(1e+30)
    for k in range(_fp64_Q):
        before = wp.min(before, pop[i, j, k])
        val = pop[i, j, k] + wp.float64(0.5) * _fp64_w[k] * mid[0, i, j]
        pop[i, j, k] = val
        mass += val
        after = wp.min(after, val)
    newphi = mass - _fp64_JFM_GAUGE
    phi[i, j] = newphi
    solid[i, j] = wp.float64(0.5) * (wp.float64(1.0) + newphi)
    liquid[i, j] = wp.float64(0.5) * (wp.float64(1.0) - newphi)
    delta = newphi - pp
    dp[i, j] = delta
    gx = gp[i, j, 0]
    gy = gp[i, j, 1]
    length = wp.sqrt(gx * gx + gy * gy)
    jat[0, i, j] = wp.float64(0.0)
    jat[1, i, j] = wp.float64(0.0)
    if length > wp.float64(1e-06):
        scale = -_fp64_W0 / (wp.float64(2.0) * wp.sqrt(wp.float64(2.0))) * (wp.float64(1.0) + (wp.float64(1.0) - _fp64_k0) * uc[i, j]) * delta / length
        jat[0, i, j] = scale * gx
        jat[1, i, j] = scale * gy
    diag[0, 2, i, j] = before
    diag[0, 3, i, j] = after
    diag[0, 5, i, j] = wp.min(diag[0, 5, i, j], wp.min(before, after))
    if not wp.isfinite(mass):
        source_ok[i, j] = wp.float64(0.0)
        wp.atomic_max(error, 0, 5)

@wp.kernel
def diagnostic_tick(clock: wp.array(dtype=wp.int32)):
    clock[0] += 1

@wp.kernel
def diagnostic_health(phi: wp.array2d(dtype=dtype), uc: wp.array2d(dtype=dtype), temp: wp.array2d(dtype=dtype), bad: wp.array(dtype=wp.int32)):
    i, j = wp.tid()
    p = phi[i, j]
    uv = uc[i, j]
    concentration = wp.float64(0.5) * (wp.float64(1.0) + _fp64_k0 - (wp.float64(1.0) - _fp64_k0) * p) * (wp.float64(1.0) + (wp.float64(1.0) - _fp64_k0) * uv)
    if not wp.isfinite(p + uv + temp[i, j] + concentration) or wp.abs(p) > wp.float64(1.1) or concentration < -wp.float64(1e-06):
        wp.atomic_min(bad, 0, i * _fp64_NY + j)

@wp.kernel
def diagnostic_record(clock: wp.array(dtype=wp.int32), bad: wp.array(dtype=wp.int32), errors: wp.array(dtype=wp.int32), first: wp.array(dtype=wp.int32)):
    if first[0] == 0 and (bad[0] < _fp64_NX * _fp64_NY or errors[0] != 0 or errors[1] != 0 or (errors[2] != 0)):
        first[0] = clock[0]
        first[1] = bad[0] if bad[0] < _fp64_NX * _fp64_NY else -1
        first[2] = errors[0]
        first[3] = errors[1]
        first[4] = errors[2]

class MonitoredStepper(MultirateStepper):

    def initialize(self):
        super().initialize()
        self.device_clock = wp.zeros(1, dtype=wp.int32)
        self.step_bad = wp.zeros(1, dtype=wp.int32)
        self.first_fault = wp.zeros(5, dtype=wp.int32)

    def advance(self):
        super().advance()
        wp.launch(diagnostic_tick, 1, [self.device_clock])
        self.step_bad.fill_(NX * NY)
        wp.launch(diagnostic_health, dim_space, [psi, UC, Temp, self.step_bad])
        wp.launch(diagnostic_record, 1, [self.device_clock, self.step_bad, self.error, self.first_fault])

@wp.kernel
def physical_thermal_wall(temp: wp.array2d(dtype=dtype), pop: wp.array3d(dtype=dtype), grad: wp.array3d(dtype=dtype)):
    i, j = wp.tid()
    if j == _fp64_NY - 1:
        temp[i, j] = _fp64_TW
        grad[i, j, 0] = wp.float64(0.0)
        grad[i, j, 1] = wp.float64(0.0)
        for q in range(_fp64_Q):
            pop[i, j, q] = _fp64_relbm_Teq(q, _fp64_TW, wp.float64(0.0), wp.float64(0.0))

class PhysicalStepper(MonitoredStepper):

    def refresh_passive(self):
        super().refresh_passive()
        wp.launch(physical_thermal_wall, dim_space, [Temp, t, Grad_Temp])

@wp.func
def pressure_flow_equilibrium(a: int, p: wp.float64, ux: wp.float64, uy: wp.float64):
    eu = _fp64_ed[a, 0] * ux + _fp64_ed[a, 1] * uy
    value = _fp64_w[a] * (_fp64_PRESSURE_RHO0 + wp.float64(3.0) * p + _fp64_PRESSURE_RHO0 * (wp.float64(3.0) * eu + wp.float64(4.5) * eu * eu - wp.float64(1.5) * (ux * ux + uy * uy)))
    if a == 0:
        value -= wp.float64(3.0) * p
    return value

@wp.func
def pressure_mrt_collision(pop: vec9f, p: wp.float64, ux: wp.float64, uy: wp.float64, Fx: wp.float64, Fy: wp.float64):
    carrier = _fp64_PRESSURE_RHO0
    uu = ux * ux + uy * uy
    meq = _fp64_vec9f(carrier, -wp.float64(2.0) * carrier + wp.float64(6.0) * p + wp.float64(3.0) * _fp64_PRESSURE_RHO0 * uu, carrier - wp.float64(9.0) * p - wp.float64(3.0) * _fp64_PRESSURE_RHO0 * uu, _fp64_PRESSURE_RHO0 * ux, -_fp64_PRESSURE_RHO0 * ux, _fp64_PRESSURE_RHO0 * uy, -_fp64_PRESSURE_RHO0 * uy, _fp64_PRESSURE_RHO0 * (ux * ux - uy * uy), _fp64_PRESSURE_RHO0 * ux * uy)
    work = Fx * ux + Fy * uy
    forcing = _fp64_vec9f(wp.float64(0.0), wp.float64(6.0) * work, -wp.float64(6.0) * work, Fx, -Fx, Fy, -Fy, wp.float64(2.0) * (Fx * ux - Fy * uy), Fy * ux + Fx * uy)
    tau = wp.float64(3.0) * _fp64_nF * _fp64_niuL + wp.float64(0.5)
    rates = _fp64_vec9f(wp.float64(1.0), wp.float64(1.0), wp.float64(1.0), wp.float64(0.0), wp.float64(1.2), wp.float64(0.0), wp.float64(1.2), wp.float64(1.0) / tau, wp.float64(1.0) / tau)
    increment = _fp64_vec9f()
    for m in range(_fp64_Q):
        moment = wp.float64(0.0)
        for a in range(_fp64_Q):
            moment += _fp64_M[m, a] * pop[a]
        increment[m] = rates[m] * (meq[m] - moment) + (wp.float64(1.0) - wp.float64(0.5) * rates[m]) * forcing[m] * _fp64_dtF
    result = _fp64_vec9f()
    for a in range(_fp64_Q):
        value = pop[a]
        for m in range(_fp64_Q):
            value += _fp64_invM[a, m] / wp.float64(36.0) * increment[m]
        result[a] = value
    return result

@wp.kernel
def mrtF_kernel(space: wp.array2d(dtype=wp.int32), rho: wp.array2d(dtype=dtype), u: wp.array3d(dtype=dtype), BF: wp.array3d(dtype=dtype), f: wp.array3d(dtype=dtype), pressure: wp.array2d(dtype=dtype)):
    i, j = wp.tid()
    if space[i, j] == 0:
        pop = _fp64_vec9f()
        for a in range(_fp64_Q):
            pop[a] = f[i, j, a]
        result = _fp64_pressure_mrt_collision(pop, pressure[i, j], u[i, j, 0] / _fp64_cF, u[i, j, 1] / _fp64_cF, BF[i, j, 0], BF[i, j, 1])
        for a in range(_fp64_Q):
            f[i, j, a] = result[a]
FLOW = PHYSICAL['flow']
AY = FLOW['g_lattice']
BETA_T = FLOW['betaT_per_K']
BETA_C = FLOW['betaC_per_mass_fraction']
thermal_buoyancy = wp.zeros(dim_space, dtype=dtype)
solutal_buoyancy = wp.zeros(dim_space, dtype=dtype)

@wp.kernel
def update_double_buoyancy(phi: wp.array2d(dtype=dtype), temp: wp.array2d(dtype=dtype), uc: wp.array2d(dtype=dtype), force: wp.array3d(dtype=dtype), bt: wp.array2d(dtype=dtype), bc: wp.array2d(dtype=dtype)):
    i, j = wp.tid()
    p = phi[i, j]
    fl = wp.float64(0.5) * (wp.float64(1.0) - p)
    factor = wp.float64(1.0)
    total = _fp64_Ceq * wp.float64(0.5) * (wp.float64(1.0) + _fp64_k0 - (wp.float64(1.0) - _fp64_k0) * p) * (wp.float64(1.0) + (wp.float64(1.0) - _fp64_k0) * uc[i, j])
    bt[i, j] = _fp64_AY * (-_fp64_BETA_T * _fp64_T_SCALE * (temp[i, j] - _fp64_Tm)) * factor
    bc[i, j] = _fp64_AY * _fp64_BETA_C * (total - _fp64_Ceq) * factor
    force[i, j, 0] = wp.float64(0.0)
    force[i, j, 1] = bt[i, j] + bc[i, j]

@wp.kernel
def streamingF_closed_kernel(fs: wp.array2d(dtype=dtype), src: wp.array3d(dtype=dtype), dst: wp.array3d(dtype=dtype)):
    i, j = wp.tid()
    for q in range(_fp64_Q):
        ip = i + _fp64_ei[q, 0]
        jp = j + _fp64_ei[q, 1]
        if jp < 0 or jp >= _fp64_NY or ip >= _fp64_NX or (ip < 0 and (not _fp64_SYMMETRY_X0)):
            dst[i, j, _fp64_invk[q]] = src[i, j, q]
        elif ip < 0:
            qr = _fp64_reflected_direction(q, True, False)
            qb = _fp64_reflected_direction(_fp64_invk[q], True, False)
            fss = wp.float64(0.5) * (fs[i, j] + fs[i, jp])
            dst[i, jp, qr] = fss * src[i, jp, qb] + (wp.float64(1.0) - fss) * src[i, j, q]
        else:
            fss = wp.float64(0.5) * (fs[i, j] + fs[ip, jp])
            dst[ip, jp, q] = fss * src[ip, jp, _fp64_invk[q]] + (wp.float64(1.0) - fss) * src[i, j, q]

@wp.kernel
def flow_health(pop: wp.array3d(dtype=dtype), density: wp.array2d(dtype=dtype), velocity: wp.array3d(dtype=dtype), bad: wp.array(dtype=wp.int32)):
    i, j = wp.tid()
    invalid = not wp.isfinite(density[i, j] + velocity[i, j, 0] + velocity[i, j, 1]) or density[i, j] <= wp.float64(0.0)
    for q in range(_fp64_Q):
        if not wp.isfinite(pop[i, j, q]):
            invalid = True
    if invalid:
        wp.atomic_min(bad, 0, i * _fp64_NY + j)

@wp.kernel
def record_flow_fault(clock: wp.array(dtype=wp.int32), bad: wp.array(dtype=wp.int32), first: wp.array(dtype=wp.int32)):
    if first[0] == 0 and bad[0] < _fp64_NX * _fp64_NY:
        first[0] = clock[0]
        first[1] = bad[0]
h_adv_previous = wp.zeros(dim_space, dtype=dtype)

@wp.kernel
def h_advection_source_correction(phi: wp.array2d(dtype=dtype), uc: wp.array2d(dtype=dtype), velocity: wp.array3d(dtype=dtype), gp: wp.array3d(dtype=dtype), previous: wp.array2d(dtype=dtype), midpoint: wp.array3d(dtype=dtype), step: int, extrapolate: int):
    i, j = wp.tid()
    kp = wp.float64(1.0) + _fp64_k0 - (wp.float64(1.0) - _fp64_k0) * phi[i, j]
    div = wp.float64(0.0)
    for q in range(1, _fp64_Q):
        ix = i + _fp64_ei[q, 0]
        jy = j + _fp64_ei[q, 1]
        sx = wp.float64(1.0)
        sy = wp.float64(1.0)
        if ix < 0 or ix >= _fp64_NX:
            sx = -wp.float64(1.0)
        if jy < 0 or jy >= _fp64_NY:
            sy = -wp.float64(1.0)
        ix = _fp64_clamp_i(ix, 0, _fp64_NX - 1)
        jy = _fp64_clamp_i(jy, 0, _fp64_NY - 1)
        div += wp.float64(3.0) * _fp64_w[q] * (sx * velocity[ix, jy, 0] * _fp64_ed[q, 0] + sy * velocity[ix, jy, 1] * _fp64_ed[q, 1])
    rate = (wp.float64(1.0) + (wp.float64(1.0) - _fp64_k0) * uc[i, j]) / kp * (velocity[i, j, 0] * gp[i, j, 0] + velocity[i, j, 1] * gp[i, j, 1]) - div / (wp.float64(1.0) - _fp64_k0)
    update = rate
    if step > 1 and extrapolate == 1:
        update = wp.float64(1.5) * rate - wp.float64(0.5) * previous[i, j]
    previous[i, j] = rate
    midpoint[2, i, j] += _fp64_dtG * update

class FlowStepper(PhysicalStepper):

    def initialize(self):
        super().initialize()
        self.flow_bad = wp.zeros(1, dtype=wp.int32)
        self.first_flow_fault = wp.zeros(2, dtype=wp.int32)
        h_adv_previous.zero_()
        pressureF.zero_()
        global HC_READY
        wp.launch(hc_initialize, dim_space, [psi, UC, hc, self.error])
        HC_READY = True
        wp.launch(hc_macro, dim_space, [hc, psi, UC, FU, self.error])
        wp.launch(hc_gradient, dim_space, [UC, Grad_UC])

    def advance(self):
        global f, F
        if not _cli.flow_off:
            wp.launch(update_double_buoyancy, dim_space, [psi, Temp, UC, BF, thermal_buoyancy, solutal_buoyancy])
            wp.launch(macroF_kernel, dim_space, [space, f, rho, BF, u, pressureF])
            wp.launch(mrtF_kernel, dim_space, [space, rho, u, BF, f, pressureF])
            wp.launch(streamingF_closed_kernel, dim_space, [fs, f, F])
            f, F = (F, f)
        super().advance()
        self.flow_bad.fill_(NX * NY)
        wp.launch(flow_health, dim_space, [f, rho, u, self.flow_bad])
        wp.launch(record_flow_fault, 1, [self.device_clock, self.flow_bad, self.first_flow_fault])
HC_READY = False
H64 = wp.float64
HV9 = wp.types.vector(length=9, dtype=H64)
HW = wp.constant(HV9([4 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 36, 1 / 36, 1 / 36, 1 / 36]))
hc = wp.zeros((NX, NY, Q), dtype=H64)
HC = wp.zeros_like(hc)
hc_diagnostics = wp.zeros((NX, NY, 8), dtype=H64)

@wp.func
def hc_capacity(p: H64):
    return _fp64_H64(_fp64_k0) + (_fp64_H64(wp.float64(1.0)) - _fp64_H64(_fp64_k0)) * (_fp64_H64(wp.float64(1.0)) - p) * _fp64_H64(wp.float64(0.5))

@wp.func
def hc_effective_diffusion(p: H64):
    q = _fp64_hc_capacity(p)
    weight = wp.min(_fp64_H64(wp.float64(1.0)), wp.max(_fp64_H64(wp.float64(0.0)), (_fp64_H64(wp.float64(1.0)) - p) * _fp64_H64(wp.float64(0.5)) / q))
    return _fp64_H64(_fp64_DS) / _fp64_H64(_fp64_k0) + (_fp64_H64(_fp64_DL) - _fp64_H64(_fp64_DS) / _fp64_H64(_fp64_k0)) * weight

@wp.func
def hc_reference(phi: wp.array2d(dtype=dtype), i: int, j: int, reverse: int):
    q = _fp64_hc_capacity(_fp64_H64(phi[i, j]))
    out = _fp64_HV9()
    rest = _fp64_H64(wp.float64(0.0))
    direction = int(1)
    if reverse == 1:
        direction = -1
    for a in range(1, _fp64_Q):
        ix = (i + direction * _fp64_ei[a, 0] + _fp64_NX) % _fp64_NX
        jy = _fp64_clamp_i(j + direction * _fp64_ei[a, 1], 0, _fp64_NY - 1)
        qq = _fp64_hc_capacity(_fp64_H64(phi[ix, jy]))
        out[a] = _fp64_HW[a] * wp.min(q, qq)
        rest += out[a]
    out[0] = q - rest
    return out

@wp.func
def hc_entropy(pop: HV9, eq: HV9, tau: H64):
    ds = _fp64_HV9()
    dh = _fp64_HV9()
    omega = _fp64_HV9()
    jx = _fp64_H64(wp.float64(0.0))
    jy = _fp64_H64(wp.float64(0.0))
    mass = _fp64_H64(wp.float64(0.0))
    for a in range(_fp64_Q):
        mass += pop[a]
        jx += (pop[a] - eq[a]) * _fp64_H64(_fp64_ed[a, 0])
        jy += (pop[a] - eq[a]) * _fp64_H64(_fp64_ed[a, 1])
    residual = _fp64_H64(wp.float64(0.0))
    for a in range(1, _fp64_Q):
        ds[a] = _fp64_H64(wp.float64(3.0)) * _fp64_HW[a] * (_fp64_H64(_fp64_ed[a, 0]) * jx + _fp64_H64(_fp64_ed[a, 1]) * jy)
        dh[a] = pop[a] - eq[a] - ds[a]
        residual += dh[a]
    dh[0] = -residual
    sh = _fp64_H64(wp.float64(0.0))
    hh = _fp64_H64(wp.float64(0.0))
    corr = _fp64_H64(wp.float64(0.0))
    ghost = _fp64_H64(wp.float64(0.0))
    logref = wp.log(eq[0] / _fp64_HW[0])
    for a in range(_fp64_Q):
        sh += dh[a] * ds[a] / eq[a]
        hh += dh[a] * dh[a] / eq[a]
        corr += dh[a] * (wp.log(eq[a] / _fp64_HW[a]) - logref)
        ghost += wp.abs(dh[a])
    beta = _fp64_H64(wp.float64(0.5)) / tau
    gamma = _fp64_H64(wp.float64(1.0)) / beta
    if hh > mass * _fp64_H64(wp.float64(1e-28)) and ghost > mass * _fp64_H64(wp.float64(1e-07)):
        gamma = _fp64_H64(wp.float64(1.0)) / beta - (_fp64_H64(wp.float64(2.0)) - _fp64_H64(wp.float64(1.0)) / beta) * sh / hh + corr / (beta * hh)
    change = _fp64_H64(wp.float64(0.0))
    for a in range(1, _fp64_Q):
        omega[a] = -beta * (_fp64_H64(wp.float64(2.0)) * ds[a] + gamma * dh[a])
        change += omega[a]
    omega[0] = -change
    alpha = _fp64_H64(wp.float64(1.0))
    floor = mass * _fp64_H64(wp.float64(1e-15))
    for a in range(_fp64_Q):
        if omega[a] < _fp64_H64(wp.float64(0.0)):
            alpha = wp.min(alpha, (pop[a] - floor) / -omega[a])
    alpha = wp.max(_fp64_H64(wp.float64(0.0)), wp.min(_fp64_H64(wp.float64(1.0)), alpha))
    if alpha < _fp64_H64(wp.float64(1.0)):
        alpha *= _fp64_H64(wp.float64(1.0)) - _fp64_H64(wp.float64(9.5367431640625e-07))
    result = _fp64_HV9()
    rest = _fp64_H64(wp.float64(0.0))
    for a in range(1, _fp64_Q):
        result[a] = pop[a] + alpha * omega[a]
        rest += result[a]
    result[0] = mass - rest
    return (result, gamma, alpha, ghost)

@wp.kernel
def hc_initialize(phi: wp.array2d(dtype=dtype), uc: wp.array2d(dtype=dtype), pop: wp.array3d(dtype=H64), error: wp.array(dtype=wp.int32)):
    i, j = wp.tid()
    q = _fp64_hc_capacity(_fp64_H64(phi[i, j]))
    mass = q * (_fp64_H64(wp.float64(1.0)) + (_fp64_H64(wp.float64(1.0)) - _fp64_H64(_fp64_k0)) * _fp64_H64(uc[i, j]))
    if q <= _fp64_H64(wp.float64(0.0)) or mass < _fp64_H64(wp.float64(0.0)):
        wp.atomic_max(error, 2, 11)
    reference = _fp64_hc_reference(phi, i, j, 1)
    for a in range(_fp64_Q):
        pop[i, j, a] = reference[a] * (mass / q)

@wp.kernel
def hc_macro(pop: wp.array3d(dtype=H64), phi: wp.array2d(dtype=dtype), uc: wp.array2d(dtype=dtype), fu: wp.array2d(dtype=dtype), error: wp.array(dtype=wp.int32)):
    i, j = wp.tid()
    mass = _fp64_H64(wp.float64(0.0))
    for a in range(_fp64_Q):
        val = pop[i, j, a]
        mass += val
        if val < _fp64_H64(wp.float64(0.0)) or not wp.isfinite(val):
            wp.atomic_max(error, 2, 12)
    q = _fp64_hc_capacity(_fp64_H64(phi[i, j]))
    if q <= _fp64_H64(wp.float64(0.0)):
        wp.atomic_max(error, 2, 13)
    value = (mass / q - _fp64_H64(wp.float64(1.0))) / (_fp64_H64(wp.float64(1.0)) - _fp64_H64(_fp64_k0))
    uc[i, j] = wp.float64(value)
    fu[i, j] = wp.float64(_fp64_H64(wp.float64(1.0)) / _fp64_H64(_fp64_Le) + _fp64_H64(_fp64_MC) * (_fp64_H64(wp.float64(1.0)) + (_fp64_H64(wp.float64(1.0)) - _fp64_H64(_fp64_k0)) * value))

@wp.kernel
def hc_gradient(uc: wp.array2d(dtype=dtype), grad: wp.array3d(dtype=dtype)):
    i, j = wp.tid()
    gx = _fp64_H64(wp.float64(0.0))
    gy = _fp64_H64(wp.float64(0.0))
    for a in range(1, _fp64_Q):
        ix = _fp64_clamp_i(i + _fp64_ei[a, 0], 0, _fp64_NX - 1)
        jy = _fp64_clamp_i(j + _fp64_ei[a, 1], 0, _fp64_NY - 1)
        val = _fp64_H64(uc[ix, jy])
        gx += _fp64_H64(wp.float64(3.0)) * _fp64_HW[a] * _fp64_H64(_fp64_ed[a, 0]) * val
        gy += _fp64_H64(wp.float64(3.0)) * _fp64_HW[a] * _fp64_H64(_fp64_ed[a, 1]) * val
    grad[i, j, 0] = wp.float64(gx)
    grad[i, j, 1] = wp.float64(gy)

@wp.kernel
def hc_collide(pop: wp.array3d(dtype=H64), phi: wp.array2d(dtype=dtype), velocity: wp.array3d(dtype=dtype), tau_out: wp.array2d(dtype=dtype), gamma_out: wp.array2d(dtype=dtype), alpha_out: wp.array2d(dtype=dtype), diag: wp.array3d(dtype=H64), error: wp.array(dtype=wp.int32)):
    i, j = wp.tid()
    p = _fp64_H64(phi[i, j])
    q = _fp64_hc_capacity(p)
    D = _fp64_hc_effective_diffusion(p)
    mix = D * q
    tau = _fp64_H64(wp.float64(0.5)) + _fp64_H64(wp.float64(3.0)) * D
    gx = _fp64_H64(wp.float64(0.0))
    gy = _fp64_H64(wp.float64(0.0))
    for a in range(1, _fp64_Q):
        ix = _fp64_clamp_i(i + _fp64_ei[a, 0], 0, _fp64_NX - 1)
        jy = _fp64_clamp_i(j + _fp64_ei[a, 1], 0, _fp64_NY - 1)
        qq = _fp64_hc_capacity(_fp64_H64(phi[ix, jy]))
        gx += _fp64_H64(wp.float64(3.0)) * _fp64_HW[a] * _fp64_H64(_fp64_ed[a, 0]) * qq
        gy += _fp64_H64(wp.float64(3.0)) * _fp64_HW[a] * _fp64_H64(_fp64_ed[a, 1]) * qq
    vx = _fp64_H64(velocity[i, j, 0]) + D * gx / q
    vy = _fp64_H64(velocity[i, j, 1]) + D * gy / q
    pv = _fp64_HV9()
    eq = _fp64_HV9()
    mass = _fp64_H64(wp.float64(0.0))
    valid = int(1)
    for a in range(_fp64_Q):
        pv[a] = pop[i, j, a]
        mass += pv[a]
        if pv[a] < _fp64_H64(wp.float64(0.0)) or not wp.isfinite(pv[a]):
            valid = 0
    if q <= _fp64_H64(wp.float64(0.0)) or mix < _fp64_H64(wp.float64(0.0)) or (not wp.isfinite(tau)):
        valid = 0
    if valid == 0:
        wp.atomic_max(error, 2, 14)
    elif mass > _fp64_H64(wp.float64(0.0)):
        eqrest = _fp64_H64(wp.float64(0.0))
        for a in range(1, _fp64_Q):
            eu = _fp64_H64(_fp64_ed[a, 0]) * vx + _fp64_H64(_fp64_ed[a, 1]) * vy
            eq[a] = _fp64_HW[a] * mass * (_fp64_H64(wp.float64(1.0)) + _fp64_H64(wp.float64(3.0)) * eu + _fp64_H64(wp.float64(4.5)) * eu * eu - _fp64_H64(wp.float64(1.5)) * (vx * vx + vy * vy))
            eqrest += eq[a]
            if eq[a] <= _fp64_H64(wp.float64(0.0)):
                valid = 0
        eq[0] = mass - eqrest
        if eq[0] <= _fp64_H64(wp.float64(0.0)):
            valid = 0
        if valid == 0:
            wp.atomic_max(error, 2, 15)
        else:
            result, gamma, alpha, ghost = _fp64_hc_entropy(pv, eq, tau)
            incoming = _fp64_hc_reference(phi, i, j, 1)
            outgoing = _fp64_hc_reference(phi, i, j, 0)
            reference_eq = _fp64_HV9()
            reference_rest = _fp64_H64(wp.float64(0.0))
            drx = D * gx / q
            dry = D * gy / q
            for a in range(1, _fp64_Q):
                eu = _fp64_H64(_fp64_ed[a, 0]) * drx + _fp64_H64(_fp64_ed[a, 1]) * dry
                reference_eq[a] = _fp64_HW[a] * q * (_fp64_H64(wp.float64(1.0)) + _fp64_H64(wp.float64(3.0)) * eu + _fp64_H64(wp.float64(4.5)) * eu * eu - _fp64_H64(wp.float64(1.5)) * (drx * drx + dry * dry))
                reference_rest += reference_eq[a]
            reference_eq[0] = q - reference_rest
            reference_post, rg, ra, rghost = _fp64_hc_entropy(incoming, reference_eq, tau)
            change = _fp64_HV9()
            balance_norm = _fp64_H64(wp.float64(0.0))
            total_change = _fp64_H64(wp.float64(0.0))
            for a in range(1, _fp64_Q):
                correction = mass / q * (outgoing[a] - reference_post[a])
                balance_norm += wp.abs(correction)
                change[a] = result[a] + correction - pv[a]
                total_change += change[a]
            change[0] = -total_change
            factor = _fp64_H64(wp.float64(1.0))
            floor = mass * _fp64_H64(wp.float64(1e-15))
            for a in range(_fp64_Q):
                if change[a] < _fp64_H64(wp.float64(0.0)):
                    factor = wp.min(factor, (pv[a] - floor) / -change[a])
            factor = wp.max(_fp64_H64(wp.float64(0.0)), wp.min(_fp64_H64(wp.float64(1.0)), factor))
            if factor < _fp64_H64(wp.float64(1.0)):
                factor *= _fp64_H64(wp.float64(1.0)) - _fp64_H64(wp.float64(9.5367431640625e-07))
            rest = _fp64_H64(wp.float64(0.0))
            for a in range(1, _fp64_Q):
                result[a] = pv[a] + factor * change[a]
                rest += result[a]
            result[0] = mass - rest
            minimum = result[0]
            for a in range(_fp64_Q):
                pop[i, j, a] = result[a]
                minimum = wp.min(minimum, result[a])
                if result[a] < _fp64_H64(wp.float64(0.0)) or not wp.isfinite(result[a]):
                    wp.atomic_max(error, 2, 16)
            diag[i, j, 0] = minimum
            diag[i, j, 1] = alpha
            diag[i, j, 2] = ghost
            diag[i, j, 6] = factor
            diag[i, j, 7] = balance_norm
            gamma_out[i, j] = wp.float64(gamma)
            alpha_out[i, j] = wp.float64(alpha * factor)
    tau_out[i, j] = wp.float64(tau)

@wp.kernel
def hc_antitrap(pop: wp.array3d(dtype=H64), jat: wp.array3d(dtype=dtype), diag: wp.array3d(dtype=H64), error: wp.array(dtype=wp.int32)):
    i, j = wp.tid()
    transfer = _fp64_HV9()
    requested = _fp64_H64(wp.float64(0.0))
    for a in range(1, _fp64_Q):
        ix = i + _fp64_ei[a, 0]
        jy = j + _fp64_ei[a, 1]
        if ix >= 0 and ix < _fp64_NX and (jy >= 0) and (jy < _fp64_NY):
            value = _fp64_H64(wp.float64(3.0)) * _fp64_HW[a] * (_fp64_H64(wp.float64(1.0)) - _fp64_H64(_fp64_k0)) * ((_fp64_H64(jat[0, i, j]) + _fp64_H64(jat[0, ix, jy])) * _fp64_H64(_fp64_ed[a, 0]) + (_fp64_H64(jat[1, i, j]) + _fp64_H64(jat[1, ix, jy])) * _fp64_H64(_fp64_ed[a, 1]))
            if value > _fp64_H64(wp.float64(0.0)):
                transfer[a] = value
                requested += value
        elif ix < 0 and _fp64_SYMMETRY_X0 and (jy >= 0) and (jy < _fp64_NY):
            value = _fp64_H64(wp.float64(3.0)) * _fp64_HW[a] * (_fp64_H64(wp.float64(1.0)) - _fp64_H64(_fp64_k0)) * ((_fp64_H64(jat[0, i, j]) - _fp64_H64(jat[0, i, jy])) * _fp64_H64(_fp64_ed[a, 0]) + (_fp64_H64(jat[1, i, j]) + _fp64_H64(jat[1, i, jy])) * _fp64_H64(_fp64_ed[a, 1]))
            if value > _fp64_H64(wp.float64(0.0)):
                transfer[a] = value
                requested += value
    factor = _fp64_H64(wp.float64(1.0))
    if requested > _fp64_H64(wp.float64(0.0)):
        factor = wp.min(_fp64_H64(wp.float64(1.0)), pop[i, j, 0] * (_fp64_H64(wp.float64(1.0)) - _fp64_H64(wp.float64(9.5367431640625e-07))) / requested)
    before = _fp64_H64(wp.float64(0.0))
    for a in range(_fp64_Q):
        before += pop[i, j, a]
    rest = _fp64_H64(wp.float64(0.0))
    for a in range(1, _fp64_Q):
        pop[i, j, a] += factor * transfer[a]
        rest += pop[i, j, a]
    pop[i, j, 0] = before - rest
    if pop[i, j, 0] < _fp64_H64(wp.float64(0.0)) or not wp.isfinite(factor):
        wp.atomic_max(error, 2, 17)
    diag[i, j, 3] = requested
    diag[i, j, 4] = factor * requested
    diag[i, j, 5] = factor

@wp.kernel
def hc_stream(pop: wp.array3d(dtype=H64), out: wp.array3d(dtype=H64)):
    i, j = wp.tid()
    for a in range(_fp64_Q):
        ix = i + _fp64_ei[a, 0]
        jy = j + _fp64_ei[a, 1]
        rx = ix < 0 or ix >= _fp64_NX
        ry = jy < 0 or jy >= _fp64_NY
        if rx:
            ix = i
        if ry:
            jy = j
        aa = _fp64_reflected_direction(a, rx, ry)
        out[ix, jy, aa] = pop[i, j, a]
for _precision_name, _precision_value in list(globals().items()):
    if not _precision_name.startswith('_fp64_'):
        globals()['_fp64_' + _precision_name] = wp.constant(wp.float64(_precision_value)) if isinstance(_precision_value, float) else _precision_value
for _precision_module in ['m', 'math']:
    if _precision_module in globals():
        for _precision_name, _precision_value in list(vars(globals()[_precision_module]).items()):
            globals()['_fp64_' + _precision_module + '_' + _precision_name] = wp.constant(wp.float64(_precision_value)) if isinstance(_precision_value, float) else _precision_value

def _archive_run():
    out = _cli.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    m = sys.modules[__name__]
    wp.set_module_options({'enable_backward': False}, module=m)
    assert (nF, nG, nT, nH, MR_RATIO) == (1, 1, 1, 1, 1)
    assert COLLISION_MRT and COLLISION_SCOPE_ALL and (not COLLISION_BGK)
    manifest = {'case': _cli.case, 'parameters': PHYSICAL, 'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), 'grid': [NX, NY], 'R_cells': SEED_RADIUS, 'physical_dt_s': PHYS['dt_s'], 'requested_steps': _cli.steps, 'graph_enabled': _cli.graph, 'geometry': '2D right half-circle, mirror at x=0 cell face' if SYMMETRY_X0 else '2D full circle', 'full_grid': [2 * NX if SYMMETRY_X0 else NX, NY], 'physical_box_m': [NX * PHYS['dx_m'], NY * PHYS['dx_m']], 'physical_radius_m_actual': SEED_RADIUS * PHYS['dx_m'], 'symmetry_imposed': bool(SYMMETRY_X0), 'G': 'unchanged current JFM signed MRT', 'T_H': 'T original M-matrix MRT collision; current T equilibrium/source/boundary/order retained; H FP64 entropy unchanged', 'collision_models': {'F': 'Guo pressure-based MRT, fixed inertial rho0=1', 'G': 'current signed isotropic JFM MRT', 'T': 'original M-matrix MRT, S=(1,1,1,1/tau,1,1/tau,1,1,1)', 'H': 'unchanged FP64 conservative entropy'}, 'T_MRT_provenance': 'original frozen_original.py mrtT_kernel relaxation matrix; only source-free collision restored, current equilibrium and source schedule retained', 'F': 'unchanged Guo pressure MRT; inherited internal partial bounce-back; x=0 specular mirror, remaining physical outer walls no-slip', 'clocks': [nF, nG, nT, nH, MR_RATIO]}

    def json_safe(value):
        if isinstance(value, float) and (not np.isfinite(value)):
            return None
        if isinstance(value, dict):
            return {k: json_safe(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [json_safe(v) for v in value]
        return value

    def write(name, data):
        p = out / name
        q = p.with_suffix('.tmp')
        q.write_text(json.dumps(json_safe(data), indent=2, allow_nan=False))
        q.replace(p)
    write('manifest.json', manifest)
    started = time.perf_counter()
    s = FlowStepper('immediate')
    s.initialize()
    wp.synchronize()

    def f_module():
        return m

    def fields():
        p = psi.numpy().astype(np.float64)
        uv = UC.numpy().astype(np.float64)
        velocity = u.numpy().astype(np.float64)
        rhof = rho.numpy().astype(np.float64)
        return {'psi': p, 'U': uv, 'temperature_C': Temp.numpy().astype(np.float64) * T_SCALE, 'u_lattice': velocity, 'u_m_s': velocity * PHYS['dx_m'] / PHYS['dt_s'], 'rho_lattice': rhof, 'thermal_buoyancy_lattice': thermal_buoyancy.numpy().astype(np.float64), 'solutal_buoyancy_lattice': solutal_buoyancy.numpy().astype(np.float64), 'salt_mass_fraction': Ceq * hc.numpy().sum(axis=2), 'pressure_lattice': pressureF.numpy().astype(np.float64), 'pressure_Pa': pressureF.numpy().astype(np.float64) * PHYSICAL['liquid']['0.0']['density_kg_m3'] * (PHYS['dx_m'] / PHYS['dt_s']) ** 2, 'pressure_carrier_lattice': f_module().f.numpy().astype(np.float64).sum(axis=2)}

    def inspect_arrays():
        arrs = {k: getattr(m, k).numpy() for k in ['psi', 'UC', 'Temp', 'g', 't', 'h', 'tauH_field', 'tauT_field', 'Grad_UC', 'Grad_Temp', 'f', 'rho', 'u', 'BF', 'pressureF']}
        result = {}
        for name, value in arrs.items():
            locations = np.argwhere(~np.isfinite(value))
            result[name] = {'nonfinite_count': int(len(locations)), 'first_nonfinite_index': locations[0].tolist() if len(locations) else None}
        return result

    def flow_diagnostics(f):
        vel = f['u_lattice']
        gx = np.gradient(vel[:, :, 0], axis=0)
        gy = np.gradient(vel[:, :, 1], axis=1)
        div = gx + gy
        mask = f['psi'] < -0.99
        mask[:2] = False
        mask[-2:] = False
        mask[:, :2] = False
        mask[:, -2:] = False
        grad2 = sum((np.gradient(vel[:, :, c], axis=a) ** 2 for c in [0, 1] for a in [0, 1]))
        rms = float(np.sqrt(np.mean(div[mask] ** 2))) if mask.any() else None
        grms = float(np.sqrt(np.mean(grad2[mask]))) if mask.any() else None
        return {'reference_density_is_prescribed': True, 'liquid_cells_excluding_wall2': int(mask.sum()), 'divergence_liquid_rms_lattice': rms, 'divergence_liquid_max_abs_lattice': float(abs(div[mask]).max()) if mask.any() else None, 'divergence_rms_over_gradient_rms': rms / max(grms, 1e-30) if rms is not None else None, 'pressure_mean_Pa': float(f['pressure_Pa'].mean()), 'pressure_range_Pa': [float(f['pressure_Pa'].min()), float(f['pressure_Pa'].max())], 'pressure_carrier_range': [float(f['pressure_carrier_lattice'].min()), float(f['pressure_carrier_lattice'].max())], 'pressure_carrier_mean': float(f['pressure_carrier_lattice'].mean())}

    def snapshot(done):
        f = fields()
        finite = all((np.isfinite(v).all() for v in f.values()))
        return {'step': done, 'time_s': done * PHYS['dt_s'], 'finite_fields': finite, 'stage_codes': s.error.numpy().tolist(), 'first_fault_record': s.first_fault.numpy().tolist(), 'first_flow_fault': s.first_flow_fault.numpy().tolist(), 'array_health': inspect_arrays(), 'observed_device_step': int(s.device_clock.numpy()[0]), 'maximum_Mach': float(np.linalg.norm(f['u_lattice'], axis=2).max() * np.sqrt(3.0)), 'minimum_flow_population': float(f_module().f.numpy().min()), 'ranges': {k: [float(v.min()), float(v.max())] for k, v in f.items()} if finite else {}, 'kp_nonpositive_cells': int(np.count_nonzero(1 + k0 - (1 - k0) * f['psi'] <= 0)), 'F_pressure_diagnostics': flow_diagnostics(f), 'T_collision_diagnostics': {'minimum_alpha': float(alphaT_field.numpy().min()), 'maximum_alpha': float(alphaT_field.numpy().max()), 'maximum_gamma_minus_2tau': float(abs(gammaT_field.numpy() - 2 * tauT_field.numpy()).max()), 'tau_range': [float(tauT_field.numpy().min()), float(tauT_field.numpy().max())], 'minimum_population': float(t.numpy().min())}, 'H_diagnostics': {'minimum_population': float(hc.numpy().min()), 'minimum_entropy_alpha': float(hc_diagnostics.numpy()[:, :, 1].min()), 'minimum_balance_alpha': float(hc_diagnostics.numpy()[:, :, 6].min()), 'balance_correction_L1': float(hc_diagnostics.numpy()[:, :, 7].sum()), 'antitrap_limited_cells': int(np.count_nonzero(hc_diagnostics.numpy()[:, :, 5] < 1)), 'antitrap_requested': float(hc_diagnostics.numpy()[:, :, 3].sum()), 'antitrap_accepted': float(hc_diagnostics.numpy()[:, :, 4].sum())}, 'solid_area_m2': float((0.5 * (1 + f['psi'])).sum() * PHYS['dx_m'] ** 2) if finite else None, 'solid_area_is_half_domain': bool(SYMMETRY_X0), 'full_equivalent_solid_area_m2': float((0.5 * (1 + f['psi'])).sum() * PHYS['dx_m'] ** 2) * (2.0 if SYMMETRY_X0 else 1.0) if finite else None, 'wall_seconds': time.perf_counter() - started}
    d = snapshot(0)
    f = fields()
    np.savez_compressed(out / 'initial.npz', **f)
    failed = [name for name, v in d['array_health'].items() if v['nonfinite_count']]
    if failed or d['kp_nonpositive_cells']:
        result = {'status': 'invalid_initialization', 'completed_steps': 0, 'requested_steps': _cli.steps, 'first_failure_step': 0, 'failure': 'Exact k0=DS=0 gives zero k_phi in pure ice; retained H initialization/source transform is singular.', 'final': d, 'manifest': manifest}
        np.savez_compressed(out / 'failure_arrays.npz', **f, tauH=tauH_field.numpy(), gradU=Grad_UC.numpy(), g=g.numpy(), h=hc.numpy(), hc_diagnostics=hc_diagnostics.numpy(), t=t.numpy())
        write('result.json', result)
        write('progress.json', result)
        print(json.dumps(result), flush=True)
        raise SystemExit(2)
    done = 0
    status = 'running'
    c0 = float(f['salt_mass_fraction'].sum())
    graph = None
    batch = 32
    if _cli.graph and _cli.steps > 2:
        s.advance()
        s.advance()
        wp.synchronize()
        done = 2
        d = snapshot(done)
        if not d['finite_fields'] or any(d['stage_codes']) or d['first_fault_record'][0] or d['first_flow_fault'][0]:
            status = 'invalid'
        else:
            with wp.ScopedCapture() as capture:
                for _ in range(batch):
                    s.advance()
            graph = capture.graph
            s.step = 2
    while done < _cli.steps and status == 'running':
        target = min(_cli.steps, done + _cli.probe)
        while done < target:
            if graph is not None and done + batch <= target:
                wp.capture_launch(graph)
                done += batch
            else:
                s.advance()
                done += 1
        wp.synchronize()
        d = snapshot(done)
        f = fields()
        d['salt_inventory_relative_change'] = (float(f['salt_mass_fraction'].sum()) - c0) / abs(c0) if d['finite_fields'] else None
        write('progress.json', {'status': 'running', **d})
        if _cli.save_every > 0 and done // _cli.save_every > (done - _cli.probe) // _cli.save_every:
            np.savez_compressed(out / ('checkpoint_%09d.npz' % done), **f)
        with (out / 'history.jsonl').open('a') as fp:
            fp.write(json.dumps(json_safe(d), allow_nan=False) + '\n')
        if not d['finite_fields'] or any(d['stage_codes']) or d['first_fault_record'][0] or d['first_flow_fault'][0]:
            status = 'invalid'
            break
        if time.perf_counter() - started > _cli.seconds:
            status = 'timeout'
            break
    if status == 'running':
        status = 'completed'
    d = snapshot(done)
    f = fields()
    d['salt_inventory_relative_change'] = (float(f['salt_mass_fraction'].sum()) - c0) / abs(c0) if d['finite_fields'] else None
    np.savez_compressed(out / 'final.npz', **fields())
    if status != 'completed':
        np.savez_compressed(out / 'failure_arrays.npz', **fields(), g=g.numpy(), h=hc.numpy(), hc_diagnostics=hc_diagnostics.numpy(), t=t.numpy(), tauH=tauH_field.numpy(), gradU=Grad_UC.numpy(), f_flow=f_module().f.numpy(), force=BF.numpy())
    result = {'status': status, 'completed_steps': done, 'requested_steps': _cli.steps, 'first_failure_step': min([x for x in [d['first_fault_record'][0], d['first_flow_fault'][0]] if x] or [0]) or None, 'final': d, 'manifest': manifest}
    write('result.json', result)
    print(json.dumps(result), flush=True)
    if status != 'completed':
        raise SystemExit(2)
if __name__ == '__main__':
    _archive_run()
