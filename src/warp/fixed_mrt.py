"""Fixed matrix MRT collision adapters for the frozen 2026-10-27 model.

No entropy gamma selection or alpha scaling. The caller retains its own
equilibrium, source, boundary and (for H) complete-increment eta guard.
"""
import warp as wp
import baseline_solver as m
EPS = wp.constant(wp.float64(m.ENTROPY_EPS))


@wp.func
def ghost_l1(pop: m.vec9f, eq: m.vec9f):
    """Retain the existing diagnostic's projected high-mode L1 meaning."""
    jx = wp.float64(0.0)
    jy = wp.float64(0.0)
    for q in range(1, 9):
        jx += (pop[q] - eq[q]) * m.ed[q, 0]
        jy += (pop[q] - eq[q]) * m.ed[q, 1]
    residual = wp.float64(0.0)
    norm = wp.float64(0.0)
    for q in range(1, 9):
        ds = wp.float64(3.0) * m.w[q] * (m.ed[q, 0] * jx + m.ed[q, 1] * jy)
        dh = pop[q] - eq[q] - ds
        residual += dh
        norm += wp.abs(dh)
    return norm + wp.abs(residual)


@wp.func
def g_collision(pop: m.vec9f, eq: m.vec9f, tau: wp.float64):
    # Match the current G entropy carrier's admission and postcollision checks.
    valid = int(1)
    for q in range(9):
        if not wp.isfinite(pop[q]) or not wp.isfinite(eq[q]):
            valid = 0
        if pop[q] <= EPS or eq[q] <= EPS:
            valid = 0
    if not wp.isfinite(tau) or tau < wp.float64(0.5):
        valid = 0
    result = pop
    norm = wp.float64(0.0)
    if valid == 1:
        result, unused_gamma, unused_alpha, unused_norm, matrix_valid = m.original_matrix_mrt_temperature_collision(pop, eq, tau)
        norm = ghost_l1(pop, eq)
        if matrix_valid == 0:
            valid = 0
        for q in range(9):
            if not wp.isfinite(result[q]) or result[q] <= EPS:
                valid = 0
    return result, wp.float64(2.0) * tau, wp.float64(1.0), norm, valid


@wp.func
def h_collision(pop: m.HV9, eq: m.HV9, tau: m.H64):
    # H's caller checks input/equilibrium feasibility. Do not add a bare-post
    # rejection: the existing shared eta acts on collision + reference defect.
    p = m.vec9f()
    e = m.vec9f()
    mass = wp.float64(0.0)
    for q in range(9):
        p[q] = pop[q]
        e[q] = eq[q]
        mass += p[q]
    post, unused_gamma, unused_alpha, unused_norm, unused_valid = m.original_matrix_mrt_temperature_collision(p, e, tau)
    result = m.HV9()
    rest = wp.float64(0.0)
    for q in range(1, 9):
        result[q] = post[q]
        rest += result[q]
    result[0] = mass - rest
    return result, wp.float64(2.0) * tau, wp.float64(1.0), ghost_l1(p, e)
