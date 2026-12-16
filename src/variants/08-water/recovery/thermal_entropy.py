"""Direct positive p, sigma=1; A=old split advection, B=Tu second-order equilibrium.
No gauge advection, no material latent derivative, no clipping or tau floor.
"""
"""Temperature-only repair. FP64 positive entropy diffusion and SSPRK2 MUSCL
nonconservative advection. Store q_i=p_i-w_i*(SHIFT+B_i), with fixed initial B_i; entropy is evaluated on positive p_i. No gauge is advected. The target equation is
cp(phi)*(T_t+u.grad(T))=div(k(phi)*grad(T))+L*phi_t/2.
All quantities here are in lattice units. Source changes are never clipped.
"""
import warp as wp
from d2q9_equilibrium import equilibrium as d2q9_equilibrium
import baseline_solver as m
V9 = wp.types.vector(length=9, dtype=wp.float64)
SHIFT = wp.constant(wp.float64(1.0))
CP_L = wp.constant(wp.float64(m.CPL))
CP_S = wp.constant(wp.float64(m.CPS))
K_L = wp.constant(wp.float64(m.kL))
K_S = wp.constant(wp.float64(m.kS))
LATENT = wp.constant(wp.float64(m.Latent))

@wp.func
def weight(q: int):
    v = wp.float64(1.0) / wp.float64(36.0)
    if q == 0:
        v = wp.float64(4.0) / wp.float64(9.0)
    elif q < 5:
        v = wp.float64(1.0) / wp.float64(9.0)
    return v

@wp.func
def cp(p: wp.float64):
    return wp.float64(0.5) * ((wp.float64(1.0) + p) * _fp64_CP_S + (wp.float64(1.0) - p) * _fp64_CP_L)

@wp.func
def conductivity(p: wp.float64):
    return wp.float64(0.5) * ((wp.float64(1.0) + p) * _fp64_K_S + (wp.float64(1.0) - p) * _fp64_K_L)

@wp.func
def minmod(a: wp.float64, b: wp.float64):
    r = wp.float64(0.0)
    if a * b > wp.float64(0.0):
        r = wp.sign(a) * wp.min(wp.abs(a), wp.abs(b))
    return r

@wp.func
def index(v: int, n: int, periodic: int):
    if periodic == 1:
        return (v + n) % n
    return wp.clamp(v, 0, n - 1)

@wp.func
def slope(t: wp.array2d(dtype=wp.float64), i: int, j: int, axis: int, nx: int, ny: int, periodic: int):
    im = _fp64_index(i - 1, nx, periodic)
    ip = _fp64_index(i + 1, nx, periodic)
    jm = _fp64_index(j - 1, ny, periodic)
    jp = _fp64_index(j + 1, ny, periodic)
    a = t[i, j] - t[im, j]
    b = t[ip, j] - t[i, j]
    if axis == 1:
        a = t[i, j] - t[i, jm]
        b = t[i, jp] - t[i, j]
    return _fp64_minmod(wp.float64(2.0) * a, _fp64_minmod(wp.float64(0.5) * (a + b), wp.float64(2.0) * b))

@wp.func
def advection(t: wp.array2d(dtype=wp.float64), u: wp.array3d(dtype=wp.float64), i: int, j: int, nx: int, ny: int, periodic: int):
    im = _fp64_index(i - 1, nx, periodic)
    ip = _fp64_index(i + 1, nx, periodic)
    jm = _fp64_index(j - 1, ny, periodic)
    jp = _fp64_index(j + 1, ny, periodic)
    ur = wp.float64(0.5) * (wp.float64(u[i, j, 0]) + wp.float64(u[ip, j, 0]))
    ul = wp.float64(0.5) * (wp.float64(u[im, j, 0]) + wp.float64(u[i, j, 0]))
    ut = wp.float64(0.5) * (wp.float64(u[i, j, 1]) + wp.float64(u[i, jp, 1]))
    ub = wp.float64(0.5) * (wp.float64(u[i, jm, 1]) + wp.float64(u[i, j, 1]))
    if periodic == 0:
        if i == 0:
            ul = wp.float64(0.0)
        if i == nx - 1:
            ur = wp.float64(0.0)
        if j == 0:
            ub = wp.float64(0.0)
        if j == ny - 1:
            ut = wp.float64(0.0)
    sx = _fp64_slope(t, i, j, 0, nx, ny, periodic)
    sy = _fp64_slope(t, i, j, 1, nx, ny, periodic)
    tr = t[i, j] + wp.float64(0.5) * sx
    tl = t[im, j] + wp.float64(0.5) * _fp64_slope(t, im, j, 0, nx, ny, periodic)
    tt = t[i, j] + wp.float64(0.5) * sy
    tb = t[i, jm] + wp.float64(0.5) * _fp64_slope(t, i, jm, 1, nx, ny, periodic)
    if ur < wp.float64(0.0):
        tr = t[ip, j] - wp.float64(0.5) * _fp64_slope(t, ip, j, 0, nx, ny, periodic)
    if ul < wp.float64(0.0):
        tl = t[i, j] - wp.float64(0.5) * sx
    if ut < wp.float64(0.0):
        tt = t[i, jp] - wp.float64(0.5) * _fp64_slope(t, i, jp, 1, nx, ny, periodic)
    if ub < wp.float64(0.0):
        tb = t[i, j] - wp.float64(0.5) * sy
    return -(ur * (tr - t[i, j]) - ul * (tl - t[i, j]) + ut * (tt - t[i, j]) - ub * (tb - t[i, j]))

@wp.kernel
def adv_stage1(t: wp.array2d(dtype=wp.float64), u: wp.array3d(dtype=wp.float64), stage: wp.array2d(dtype=wp.float64), nx: int, ny: int, periodic: int):
    i, j = wp.tid()
    stage[i, j] = t[i, j] + _fp64_advection(t, u, i, j, nx, ny, periodic)

@wp.kernel
def adv_stage2(t: wp.array2d(dtype=wp.float64), stage: wp.array2d(dtype=wp.float64), u: wp.array3d(dtype=wp.float64), increment: wp.array2d(dtype=wp.float64), nx: int, ny: int, periodic: int):
    i, j = wp.tid()
    increment[i, j] = wp.float64(0.5) * (stage[i, j] - t[i, j] + _fp64_advection(stage, u, i, j, nx, ny, periodic))

@wp.kernel
def add_source(pop: wp.array3d(dtype=wp.float64), source: wp.array2d(dtype=wp.float64), error: wp.array(dtype=wp.int32), ledger: wp.array3d(dtype=wp.float64), channel: int):
    i, j = wp.tid()
    mass = wp.float64(0.0)
    rest = wp.float64(0.0)
    delta = source[i, j]
    for q in range(9):
        mass += pop[i, j, q]
    for q in range(1, 9):
        pop[i, j, q] += _fp64_weight(q) * delta
        rest += pop[i, j, q]
    pop[i, j, 0] = mass + delta - rest
    ledger[i, j, channel] += delta
    for q in range(9):
        if pop[i, j, q] <= wp.float64(0.0) or not wp.isfinite(pop[i, j, q]):
            wp.atomic_max(error, 1, 31)

@wp.kernel
def phase_source(oldphi: wp.array2d(dtype=wp.float64), phi: wp.array2d(dtype=wp.float64), source: wp.array2d(dtype=wp.float64), error: wp.array(dtype=wp.int32)):
    i, j = wp.tid()
    c0 = _fp64_cp(wp.float64(oldphi[i, j]))
    c1 = _fp64_cp(wp.float64(phi[i, j]))
    delta = wp.float64(phi[i, j]) - wp.float64(oldphi[i, j])
    s = wp.float64(0.0)
    if c0 <= wp.float64(0.0) or c1 <= wp.float64(0.0):
        wp.atomic_max(error, 1, 32)
    elif wp.abs(_fp64_CP_S - _fp64_CP_L) > wp.float64(1e-14):
        z = wp.float64(0.5) * (_fp64_CP_S - _fp64_CP_L) * delta / c0
        logratio = wp.log(wp.float64(1.0) + z)
        if wp.abs(z) < wp.float64(0.01):
            logratio = z * (wp.float64(1.0) + z * (wp.float64(-wp.float64(0.5)) + z * (wp.float64(wp.float64(1.0) / wp.float64(3.0)) + z * (wp.float64(-wp.float64(0.25)) + z * wp.float64(0.2)))))
        s = _fp64_LATENT / (_fp64_CP_S - _fp64_CP_L) * logratio
    else:
        s = wp.float64(0.5) * _fp64_LATENT * delta / c1
    source[i, j] = s

@wp.kernel
def cp_source(grad_temp: wp.array3d(dtype=wp.float64), phi: wp.array2d(dtype=wp.float64), grad_phi: wp.array3d(dtype=wp.float64), source: wp.array2d(dtype=wp.float64)):
    i,j=wp.tid()
    c=_fp64_cp(phi[i,j])
    k=_fp64_conductivity(phi[i,j])
    cx=wp.float64(0.5)*(_fp64_CP_S-_fp64_CP_L)*grad_phi[i,j,0]
    cy=wp.float64(0.5)*(_fp64_CP_S-_fp64_CP_L)*grad_phi[i,j,1]
    source[i,j]=wp.float64(0.5)*k/(c*c)*(cx*grad_temp[i,j,0]+cy*grad_temp[i,j,1])



@wp.kernel
def combined_source(grad_temp: wp.array3d(dtype=wp.float64), oldphi: wp.array2d(dtype=wp.float64), phi: wp.array2d(dtype=wp.float64), grad_phi: wp.array3d(dtype=wp.float64), source: wp.array2d(dtype=wp.float64), latent_part: wp.array2d(dtype=wp.float64), cp_part: wp.array2d(dtype=wp.float64), error: wp.array(dtype=wp.int32), phase: int):
    i,j=wp.tid()
    c=_fp64_cp(phi[i,j])
    k=_fp64_conductivity(phi[i,j])
    latent=wp.float64(0.0)
    capacity=wp.float64(0.0)
    if c<=wp.float64(0.0) or not wp.isfinite(c+k):
        wp.atomic_max(error,1,32)
    else:
        if phase==1:
            latent=wp.float64(0.5)*_fp64_LATENT*(phi[i,j]-oldphi[i,j])/c
        capacity=wp.float64(0.5)*(_fp64_CP_S-_fp64_CP_L)*k/(c*c)*(grad_temp[i,j,0]*grad_phi[i,j,0]+grad_temp[i,j,1]*grad_phi[i,j,1])
    latent_part[i,j]=latent
    cp_part[i,j]=capacity
    source[i,j]=latent+capacity

@wp.kernel
def inject_combined(pop: wp.array3d(dtype=wp.float64), source: wp.array2d(dtype=wp.float64), latent_part: wp.array2d(dtype=wp.float64), cp_part: wp.array2d(dtype=wp.float64), error: wp.array(dtype=wp.int32), ledger: wp.array3d(dtype=wp.float64)):
    i,j=wp.tid()
    mass=wp.float64(0.0)
    rest=wp.float64(0.0)
    delta=source[i,j]
    for q in range(9):
        mass+=pop[i,j,q]
    for q in range(1,9):
        pop[i,j,q]+=_fp64_weight(q)*delta
        rest+=pop[i,j,q]
    pop[i,j,0]=mass+delta-rest
    ledger[i,j,0]+=latent_part[i,j]
    ledger[i,j,2]+=cp_part[i,j]
    for q in range(9):
        if pop[i,j,q]<=wp.float64(0.0) or not wp.isfinite(pop[i,j,q]):
            wp.atomic_max(error,1,31)

@wp.kernel
def initialize(t: wp.array2d(dtype=wp.float64), pop: wp.array3d(dtype=wp.float64)):
    i, j = wp.tid()
    rest = wp.float64(0.0)
    for q in range(1, 9):
        pop[i, j, q] = _fp64_weight(q) * (t[i, j] + _fp64_SHIFT)
        rest += pop[i, j, q]
    pop[i, j, 0] = t[i, j] + _fp64_SHIFT - rest

@wp.kernel
def macro(pop: wp.array3d(dtype=wp.float64), t: wp.array2d(dtype=wp.float64), bridge: wp.array2d(dtype=wp.float64), error: wp.array(dtype=wp.int32)):
    i, j = wp.tid()
    mass = wp.float64(0.0)
    for q in range(9):
        mass += pop[i, j, q]
    t[i, j] = mass - _fp64_SHIFT
    bridge[i, j] = wp.float64(t[i, j])
    if not wp.isfinite(mass):
        wp.atomic_max(error, 1, 33)

@wp.kernel
def gradient(pop: wp.array3d(dtype=wp.float64), temp: wp.array2d(dtype=wp.float64), velocity: wp.array3d(dtype=wp.float64), phi: wp.array2d(dtype=wp.float64), out: wp.array3d(dtype=wp.float64), error: wp.array(dtype=wp.int32)):
    i,j=wp.tid()
    # Subtract T*u, never (T+SHIFT)*u. Use the same current source-stage state.
    jx=wp.float64(0.0)
    jy=wp.float64(0.0)
    for k in range(1,9):
        jx+=pop[i,j,k]*wp.float64(_fp64_m_ed[k,0])
        jy+=pop[i,j,k]*wp.float64(_fp64_m_ed[k,1])
    c=_fp64_cp(phi[i,j])
    tau=wp.float64(0.5)+wp.float64(3.0)*_fp64_conductivity(phi[i,j])/c
    jx-=(temp[i,j]-wp.float64(1.0))*velocity[i,j,0]
    jy-=(temp[i,j]-wp.float64(1.0))*velocity[i,j,1]
    if c<=wp.float64(0.0) or tau<=wp.float64(0.0) or not wp.isfinite(tau+jx+jy):
        wp.atomic_max(error,1,72)
    else:
        out[i,j,0]=-wp.float64(3.0)*jx/tau
        out[i,j,1]=-wp.float64(3.0)*jy/tau


@wp.kernel
def collide(pop: wp.array3d(dtype=wp.float64), phi: wp.array2d(dtype=wp.float64), gamma: wp.array2d(dtype=wp.float64), alpha: wp.array2d(dtype=wp.float64), error: wp.array(dtype=wp.int32), ledger: wp.array3d(dtype=wp.float64), velocity: wp.array3d(dtype=wp.float64), stage_b: int, diagnostics: wp.array3d(dtype=wp.float64), extrema: wp.array3d(dtype=wp.float64)):
    i, j = wp.tid()
    pv = _fp64_V9()
    eq = _fp64_V9()
    ds = _fp64_V9()
    dh = _fp64_V9()
    mass = wp.float64(0.0)
    for q in range(9):
        pv[q] = pop[i, j, q]
        mass += pv[q]
    ux = velocity[i, j, 0]
    uy = velocity[i, j, 1]
    temperature = mass - _fp64_SHIFT
    eq_rest = wp.float64(0.0)
    for q in range(9):
        eq[q] = _fp64_weight(q) * mass
    if stage_b == 1:
        for q in range(1, 9):
            eq[q] = _fp64_d2q9_equilibrium(q, mass, (temperature-wp.float64(1.0))*ux, (temperature-wp.float64(1.0))*uy,
                        (temperature-wp.float64(1.0))*ux*ux, (temperature-wp.float64(1.0))*ux*uy, (temperature-wp.float64(1.0))*uy*uy)
            eq_rest += eq[q]
        eq[0] = mass - eq_rest
    eq_minimum = wp.float64(1.e30)
    before_minimum = wp.float64(1.e30)
    valid_eq = True
    for q in range(9):
        eq_minimum = wp.min(eq_minimum, eq[q])
        before_minimum = wp.min(before_minimum, pv[q])
        if eq[q] <= wp.float64(0.0) or not wp.isfinite(eq[q]):
            valid_eq = False
    diagnostics[i,j,0] = eq_minimum
    diagnostics[i,j,1] = before_minimum
    extrema[i,j,0] = wp.min(extrema[i,j,0], eq_minimum)
    extrema[i,j,1] = wp.min(extrema[i,j,1], before_minimum)
    if not valid_eq:
        wp.atomic_max(error, 1, 36)
        return
    c = _fp64_cp(wp.float64(phi[i, j]))
    tau = wp.float64(0.5) + wp.float64(3.0) * _fp64_conductivity(wp.float64(phi[i, j])) / c
    beta = wp.float64(0.5) / tau
    jx = wp.float64(0.0)
    jy = wp.float64(0.0)
    for q in range(1, 9):
        jx += (pv[q] - eq[q]) * wp.float64(_fp64_m_ed[q, 0])
        jy += (pv[q] - eq[q]) * wp.float64(_fp64_m_ed[q, 1])
    residual = wp.float64(0.0)
    for q in range(1, 9):
        ds[q] = wp.float64(3.0) * _fp64_weight(q) * (wp.float64(_fp64_m_ed[q, 0]) * jx + wp.float64(_fp64_m_ed[q, 1]) * jy)
        dh[q] = pv[q] - eq[q] - ds[q]
        residual += dh[q]
    dh[0] = -residual
    sh = wp.float64(0.0)
    hh = wp.float64(0.0)
    ade_c = wp.float64(0.0)
    for q in range(9):
        positive_eq = eq[q]
        sh += dh[q] * ds[q] / positive_eq
        hh += dh[q] * dh[q] / positive_eq
        if stage_b == 1:
            ade_c += dh[q] * wp.log(positive_eq / _fp64_weight(q))
    gam = wp.float64(1.0) / beta
    cross_gamma = wp.float64(0.0)
    ade_gamma = wp.float64(0.0)
    if hh > wp.float64(1e-26):
        cross_gamma = -(wp.float64(2.0) - wp.float64(1.0) / beta) * sh / hh
        ade_gamma = ade_c / (beta * hh)
        gam += cross_gamma + ade_gamma
        if phi[i,j] < wp.float64(-0.999):
            gam = wp.clamp(beta*gam, wp.float64(1.65), wp.float64(1.9))/beta
    om = _fp64_V9()
    total = wp.float64(0.0)
    factor = wp.float64(1.0)
    for q in range(1, 9):
        om[q] = -beta * (wp.float64(2.0) * ds[q] + gam * dh[q])
        total += om[q]
    om[0] = -total
    for q in range(9):
        if om[q] < wp.float64(0.0):
            factor = wp.min(factor, (pv[q] - wp.float64(1e-30)) / -om[q])
    factor = wp.max(wp.float64(0.0), wp.min(wp.float64(1.0), factor))
    if factor < wp.float64(1.0):
        factor *= wp.float64(wp.float64(1.0) - wp.float64(9.5367431640625e-07))
    rest = wp.float64(0.0)
    h0 = wp.float64(0.0)
    h1 = wp.float64(0.0)
    after_minimum = wp.float64(1.e30)
    for q in range(1, 9):
        pop[i, j, q] = pv[q] + factor * om[q]
        rest += pop[i, j, q]
    pop[i, j, 0] = mass - rest
    for q in range(9):
        before = pv[q]
        after = pop[i, j, q]
        after_minimum = wp.min(after_minimum, after)
        if before <= wp.float64(0.0) or after <= wp.float64(0.0) or (not wp.isfinite(pop[i, j, q])):
            wp.atomic_max(error, 1, 34)
        else:
            h0 += before * wp.log(before / _fp64_weight(q))
            h1 += after * wp.log(after / _fp64_weight(q))
    gamma[i, j] = wp.float64(gam)
    alpha[i, j] = wp.float64(factor)
    ledger[i, j, 4] = wp.max(ledger[i, j, 4], h1 - h0)
    diagnostics[i,j,2] = after_minimum
    diagnostics[i,j,3] = gam - wp.float64(1.0)/beta
    diagnostics[i,j,4] = sh
    diagnostics[i,j,5] = hh
    diagnostics[i,j,6] = ade_c
    diagnostics[i,j,7] = cross_gamma
    diagnostics[i,j,8] = ade_gamma
    diagnostics[i,j,9] = factor
    diagnostics[i,j,10] = wp.float64(1.0)/beta
    diagnostics[i,j,11] = temperature
    extrema[i,j,2] = wp.min(extrema[i,j,2], after_minimum)
    extrema[i,j,3] = wp.min(extrema[i,j,3], factor)
    extrema[i,j,4] = wp.max(extrema[i,j,4], wp.abs(gam-wp.float64(1.0)/beta))
    if factor < wp.float64(1.0):extrema[i,j,5] += wp.float64(1.0)
    extrema[i,j,6] += wp.float64(1.0)

@wp.kernel
def stream(src: wp.array3d(dtype=wp.float64), dst: wp.array3d(dtype=wp.float64), nx: int, ny: int, periodic: int, wall_side: int, wall_temp: wp.float64, ledger: wp.array3d(dtype=wp.float64), error: wp.array(dtype=wp.int32), temperature: wp.array2d(dtype=wp.float64), phi: wp.array2d(dtype=wp.float64)):
    i, j = wp.tid()
    for q in range(9):
        ix = i + _fp64_m_ei[q, 0]
        jy = j + _fp64_m_ei[q, 1]
        value = src[i, j, q]
        r = q
        if periodic == 1:
            ix = (ix + nx) % nx
            jy = (jy + ny) % ny
        else:
            rx = ix < 0 or ix >= nx
            ry = jy < 0 or jy >= ny
            r = _fp64_m_reflected_direction(q, rx, ry)
            if wall_side == 1 and jy < 0 or (wall_side == 2 and jy >= ny) or (wall_side == 3 and ix < 0) or (wall_side == 4 and ix >= nx):
                old = value
                diff = _fp64_conductivity(wp.float64(phi[i, j])) / _fp64_cp(wp.float64(phi[i, j]))
                value += wp.float64(12.0) * _fp64_weight(q) * diff * (wall_temp - temperature[i, j])
                ledger[i, j, 3] += value - old
            ix = wp.clamp(ix, 0, nx - 1)
            jy = wp.clamp(jy, 0, ny - 1)
        dst[ix, jy, r] = value
        if value <= wp.float64(0.0) or not wp.isfinite(value):
            wp.atomic_max(error, 1, 35)
for _precision_name, _precision_value in list(globals().items()):
    if not _precision_name.startswith('_fp64_'):
        globals()['_fp64_' + _precision_name] = wp.constant(wp.float64(_precision_value)) if isinstance(_precision_value, float) else _precision_value
for _precision_module in ['m', 'math']:
    if _precision_module in globals():
        for _precision_name, _precision_value in list(vars(globals()[_precision_module]).items()):
            globals()['_fp64_' + _precision_module + '_' + _precision_name] = wp.constant(wp.float64(_precision_value)) if isinstance(_precision_value, float) else _precision_value

class Temperature:

    def __init__(self, initial, nx, ny, periodic=False, wall_side=0, wall_temp=0.0):
        self.shape = (nx, ny)
        self.nx = nx
        self.ny = ny
        self.periodic = int(periodic)
        self.wall_side = wall_side
        self.wall_temp = wall_temp
        import os, numpy as np
        self.scheme = os.environ.get('RELBM_T_STAGE','B')
        if self.scheme != 'B':raise ValueError('Local gradients require the direct-temperature equilibrium branch')
        if self.scheme not in ['A','B']:raise ValueError('RELBM_T_STAGE must be A or B')
        self.muscl_launches = 0
        self.diagnostics = wp.zeros((nx, ny, 12), dtype=wp.float64)
        extrema = np.zeros((nx, ny, 7), dtype=np.float64)
        extrema[:,:,:4] = 1.e30
        self.extrema = wp.array(extrema, dtype=wp.float64)
        self.temp = wp.array(initial, dtype=wp.float64)
        self.pop = wp.zeros((nx, ny, 9), dtype=wp.float64)
        self.dst = wp.zeros((nx, ny, 9), dtype=wp.float64)
        self.stage = wp.zeros(self.shape, dtype=wp.float64)
        self.source = wp.zeros(self.shape, dtype=wp.float64)
        self.source_latent = wp.zeros(self.shape, dtype=wp.float64)
        self.source_cp = wp.zeros(self.shape, dtype=wp.float64)
        self.ledger = wp.zeros((nx, ny, 5), dtype=wp.float64)
        self.gamma = wp.zeros(self.shape, dtype=wp.float64)
        self.alpha = wp.ones(self.shape, dtype=wp.float64)
        wp.launch(initialize, self.shape, [self.temp, self.pop])

    def positive_population_numpy(self):
        return self.pop.numpy()

    def recover(self, bridge, grad, error):
        wp.launch(macro, self.shape, [self.pop, self.temp, bridge, error])
        wp.launch(gradient, self.shape, [self.pop, self.temp, m.u, m.psi, grad, error])

    def source_apply(self, error, channel):
        wp.launch(add_source, self.shape, [self.pop, self.source, error, self.ledger, channel])

    def step(self, u, phi, oldphi, bridge, grad, error, phase=True, heatcapacity=True):
        # Direct temperature: recover source-free collision input and freeze the
        # full capacity-gradient plus actual phase-increment source at new phi.
        self.recover(bridge, grad, error)
        wp.launch(combined_source, self.shape, [grad, oldphi, phi, m.Grad_psi_new, self.source, self.source_latent, self.source_cp, error, int(phase)])
        wp.launch(collide, self.shape, [self.pop, phi, self.gamma, self.alpha, error, self.ledger, u, int(self.scheme == "B"), self.diagnostics, self.extrema])
        wp.launch(inject_combined, self.shape, [self.pop, self.source, self.source_latent, self.source_cp, error, self.ledger])
        if error.numpy().any():
            raise RuntimeError('Single thermal injection infeasible; state preserved, no clipping or source rescaling')
        # The unchanged boundary formula samples the full-source temperature.
        wp.launch(macro, self.shape, [self.pop, self.temp, bridge, error])
        wp.launch(stream, self.shape, [self.pop, self.dst, self.nx, self.ny, self.periodic, self.wall_side, wp.float64(self.wall_temp), self.ledger, error, self.temp, phi])
        self.pop, self.dst = (self.dst, self.pop)
        self.recover(bridge, grad, error)
