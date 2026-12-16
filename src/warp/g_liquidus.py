"""G-only liquidus correction: theta=(T-Tm-m Cl)/DTREF.
MRT moments/rates, Qpsi form, source clock and boundaries otherwise unchanged.
"""
from baseline_solver import wp, dtype, Ceq, k0, Tm, mm, JFM_DTREF, JFM_DG, JFM_EPS, JFM_GAUGE, dtG, vec9f, Q, M, invM, w, ed

@wp.kernel
def collide_g_liquidus(phi: wp.array2d(dtype=dtype), uc: wp.array2d(dtype=dtype), temp: wp.array2d(dtype=dtype), pop: wp.array3d(dtype=dtype), backup: wp.array3d(dtype=dtype), tau: wp.array2d(dtype=dtype), gamma: wp.array2d(dtype=dtype), alpha_out: wp.array2d(dtype=dtype), source_ok: wp.array2d(dtype=dtype), eq_min: wp.array2d(dtype=dtype), eq_positive: wp.array2d(dtype=dtype), post_min: wp.array2d(dtype=dtype), diag: wp.array4d(dtype=dtype), error: wp.array(dtype=wp.int32)):
    i, j = wp.tid()
    p = phi[i, j]
    C_liquid = _fp64_Ceq * (wp.float64(1.0) + (wp.float64(1.0) - _fp64_k0) * uc[i, j])
    theta = (temp[i, j] - _fp64_Tm - _fp64_mm * C_liquid) / _fp64_JFM_DTREF
    Qpsi = _fp64_JFM_DG / (wp.float64(2.0) * _fp64_JFM_EPS * _fp64_JFM_EPS) * (p - p * p * p - theta * (wp.float64(1.0) - p * p))
    tg = wp.float64(0.5) + wp.float64(3.0) * _fp64_dtG * _fp64_JFM_DG
    tau[i, j] = tg
    mass = p + _fp64_JFM_GAUGE
    eq = _fp64_vec9f()
    eq[0] = mass
    eq[1] = -wp.float64(2.0) * mass
    eq[2] = mass
    rates = _fp64_vec9f(wp.float64(1.0), wp.float64(1.0), wp.float64(1.0), wp.float64(1.0) / tg, wp.float64(1.0) / tg, wp.float64(1.0) / tg, wp.float64(1.0) / tg, wp.float64(1.0), wp.float64(1.0))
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
def reset_g_ce(phi: wp.array2d(dtype=dtype), pop: wp.array3d(dtype=dtype), vel: wp.array3d(dtype=dtype), tau: wp.array2d(dtype=dtype), aa: wp.array2d(dtype=dtype), gp: wp.array3d(dtype=dtype), initial_grad: wp.array3d(dtype=dtype)):
    i, j = wp.tid()
    vel[i, j, 0] = wp.float64(0.0)
    vel[i, j, 1] = wp.float64(0.0)
    aa[i, j] = wp.float64(1.0)
    gp[i, j, 0] = wp.float64(0.0)
    gp[i, j, 1] = wp.float64(0.0)
    tg = wp.float64(0.5) + wp.float64(3.0) * _fp64_dtG * _fp64_JFM_DG
    tau[i, j] = tg
    rates = _fp64_vec9f(wp.float64(1.0), wp.float64(1.0), wp.float64(1.0), wp.float64(1.0) / tg, wp.float64(1.0) / tg, wp.float64(1.0) / tg, wp.float64(1.0) / tg, wp.float64(1.0), wp.float64(1.0))
    correction = _fp64_vec9f()
    for m in range(1, _fp64_Q):
        derivative = wp.float64(0.0)
        for q in range(_fp64_Q):
            derivative += _fp64_M[m, q] * _fp64_w[q] * (_fp64_ed[q, 0] * initial_grad[i, j, 0] + _fp64_ed[q, 1] * initial_grad[i, j, 1])
        correction[m] = -derivative / rates[m]
    rest = wp.float64(0.0)
    for q in range(1, _fp64_Q):
        value = _fp64_w[q] * (phi[i, j] + _fp64_JFM_GAUGE)
        for m in range(_fp64_Q):
            value += _fp64_invM[q, m] / wp.float64(36.0) * correction[m]
        pop[i, j, q] = value
        rest += value
    pop[i, j, 0] = phi[i, j] + _fp64_JFM_GAUGE - rest
for _precision_name, _precision_value in list(globals().items()):
    if not _precision_name.startswith('_fp64_'):
        globals()['_fp64_' + _precision_name] = wp.constant(wp.float64(_precision_value)) if isinstance(_precision_value, float) else _precision_value
for _precision_module in ['m', 'math']:
    if _precision_module in globals():
        for _precision_name, _precision_value in list(vars(globals()[_precision_module]).items()):
            globals()['_fp64_' + _precision_module + '_' + _precision_name] = wp.constant(wp.float64(_precision_value)) if isinstance(_precision_value, float) else _precision_value
