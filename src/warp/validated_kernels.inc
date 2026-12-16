@wp.kernel
def thermal_initialize(temp: wp.array2d(dtype=wp.float64), pop: wp.array3d(dtype=wp.float64), phi: wp.array2d(dtype=wp.float64), tau: wp.array2d(dtype=wp.float64)):
    i, j = wp.tid()
    pp = phi[i, j]
    cp = wp.float64(0.5) * ((wp.float64(1.0) + pp) * _fp64_m_CPS + (wp.float64(1.0) - pp) * _fp64_m_CPL)
    thermal = wp.float64(0.5) * ((wp.float64(1.0) + pp) * _fp64_m_kS + (wp.float64(1.0) - pp) * _fp64_m_kL) / cp
    tau[i, j] = wp.float64(0.5) + wp.float64(3.0) * thermal
    for q in range(9):
        pop[i, j, q] = _fp64_m_w[q] * temp[i, j]

@wp.kernel
def thermal_collision_signed(pop: wp.array3d(dtype=wp.float64), mid: wp.array3d(dtype=wp.float64), tau: wp.array2d(dtype=wp.float64), error: wp.array(dtype=wp.int32)):
    i, j = wp.tid()
    pv = _fp64_m_vec9f()
    eq = _fp64_m_vec9f()
    mass = wp.float64(0.0)
    for q in range(9):
        pv[q] = pop[i, j, q] + wp.float64(0.5) * mid[1, i, j] * _fp64_m_source_projection(q, wp.float64(0.0), wp.float64(0.0))
        mass += pv[q]
    for q in range(9):
        eq[q] = _fp64_m_w[q] * mass
    result, gamma, alpha, ghost, valid = _fp64_m_original_matrix_mrt_temperature_collision(pv, eq, tau[i, j])
    for q in range(9):
        pop[i, j, q] = result[q]
    if valid == 0:
        wp.atomic_max(error, 1, 3)

@wp.kernel
def thermal_finish_signed(pop: wp.array3d(dtype=wp.float64), mid: wp.array3d(dtype=wp.float64), pending: wp.array2d(dtype=wp.float64), error: wp.array(dtype=wp.int32)):
    i, j = wp.tid()
    for q in range(9):
        projection = _fp64_m_source_projection(q, wp.float64(0.0), wp.float64(0.0))
        pc = pop[i, j, q] + pending[i, j] * projection
        val = pc + wp.float64(0.5) * mid[1, i, j] * projection
        pop[i, j, q] = val
        if not wp.isfinite(val):
            wp.atomic_max(error, 1, 5)
    pending[i, j] = wp.float64(0.0)

@wp.kernel
def thermal_macro_signed(pop: wp.array3d(dtype=wp.float64), temp: wp.array2d(dtype=wp.float64), tau: wp.array2d(dtype=wp.float64), grad: wp.array3d(dtype=wp.float64), error: wp.array(dtype=wp.int32)):
    i, j = wp.tid()
    mass = wp.float64(0.0)
    gx = wp.float64(0.0)
    gy = wp.float64(0.0)
    for q in range(9):
        mass += pop[i, j, q]
    for q in range(1, 9):
        neq = pop[i, j, q] - _fp64_m_w[q] * mass
        gx += neq * _fp64_m_ed[q, 0]
        gy += neq * _fp64_m_ed[q, 1]
    temp[i, j] = mass
    denom = -(tau[i, j] * _fp64_m_dx / wp.float64(3.0))
    grad[i, j, 0] = gx / denom
    grad[i, j, 1] = gy / denom
    if not wp.isfinite(mass + gx + gy):
        wp.atomic_max(error, 1, 6)

@wp.kernel
def tick(clock: wp.array(dtype=wp.int32)):
    clock[0] += 1

@wp.kernel
def thermal_stream_faces(src: wp.array3d(dtype=wp.float64), dst: wp.array3d(dtype=wp.float64), right: wp.array(dtype=wp.float64), clock: wp.array(dtype=wp.int32), left: wp.float64, thermal_exchange: wp.array(dtype=wp.float64)):
    i, j = wp.tid()
    for q in range(9):
        ix = i + _fp64_m_ei[q, 0]
        jy = (j + _fp64_m_ei[q, 1] + _fp64_NY) % _fp64_NY
        rx = ix < 0 or ix >= _fp64_NX
        k = _fp64_m_reflected_direction(q, rx, False)
        value = src[i, j, q]
        if ix < 0 and _fp64_LEFT_FIXED == 1 or (ix >= _fp64_NX and _fp64_RIGHT_FIXED == 1):
            boundary = left
            if ix >= _fp64_NX:
                boundary = right[clock[0] - 1]
            newvalue = wp.float64(2.0) * _fp64_m_w[q] * boundary - value
            wp.atomic_add(thermal_exchange, j, wp.float64(newvalue - value))
            value = newvalue
        dst[wp.clamp(ix, 0, _fp64_NX - 1), wp.clamp(jy, 0, _fp64_NY - 1), k] = value

@wp.kernel
def solute_stream_faces(src: wp.array3d(dtype=wp.float64), dst: wp.array3d(dtype=wp.float64), right: wp.array(dtype=wp.float64), clock: wp.array(dtype=wp.int32), exchange: wp.array(dtype=wp.float64), error: wp.array(dtype=wp.int32)):
    i, j = wp.tid()
    flux = wp.float64(0.0)
    for q in range(9):
        ix = i + _fp64_m_ei[q, 0]
        jy = (j + _fp64_m_ei[q, 1] + _fp64_NY) % _fp64_NY
        rx = ix < 0 or ix >= _fp64_NX
        k = _fp64_m_reflected_direction(q, rx, False)
        value = src[i, j, q]
        if False:
            value = wp.float64(2.0) * _fp64_m_HW[q] * right[clock[0] - 1] - value
            flux += value - src[i, j, q]
        dst[wp.clamp(ix, 0, _fp64_NX - 1), wp.clamp(jy, 0, _fp64_NY - 1), k] = value
        if value < wp.float64(0.0) or not wp.isfinite(value):
            wp.atomic_max(error, 2, 18)
    if i == _fp64_NX - 1:
        exchange[j] += flux

@wp.kernel
def periodic_g_stream(space: wp.array2d(dtype=wp.int32), as_field: wp.array2d(dtype=wp.float64), src: wp.array3d(dtype=wp.float64), dst: wp.array3d(dtype=wp.float64)):
    i, j = wp.tid()
    for q in range(9):
        ix = i + _fp64_m_ei[q, 0]
        jy = (j + _fp64_m_ei[q, 1] + _fp64_NY) % _fp64_NY
        rx = ix < 0 or ix >= _fp64_NX
        k = _fp64_m_reflected_direction(q, rx, False)
        ix = wp.clamp(ix, 0, _fp64_NX - 1)
        av = as_field[i, j]
        dst[ix, jy, k] = (src[i, j, q] - (wp.float64(1.0) - av * av) * dst[ix, jy, k]) / (av * av)

@wp.kernel
def antitrap_periodic(pop: wp.array3d(dtype=wp.float64), jat: wp.array3d(dtype=wp.float64), diag: wp.array3d(dtype=wp.float64), error: wp.array(dtype=wp.int32)):
    i, j = wp.tid()
    transfer = _fp64_m_HV9()
    requested = wp.float64(0.0)
    for a in range(1, 9):
        ix = i + _fp64_m_ei[a, 0]
        jy = (j + _fp64_m_ei[a, 1] + _fp64_NY) % _fp64_NY
        if ix >= 0 and ix < _fp64_NX:
            value = wp.float64(3.0) * _fp64_m_HW[a] * (wp.float64(1.0) - wp.float64(_fp64_m_k0)) * ((wp.float64(jat[0, i, j]) + wp.float64(jat[0, ix, jy])) * wp.float64(_fp64_m_ed[a, 0]) + (wp.float64(jat[1, i, j]) + wp.float64(jat[1, ix, jy])) * wp.float64(_fp64_m_ed[a, 1]))
            if value > wp.float64(0.0):
                transfer[a] = value
                requested += value
    factor = wp.float64(1.0)
    if requested > wp.float64(0.0):
        factor = wp.min(wp.float64(1.0), pop[i, j, 0] * (wp.float64(1.0) - wp.float64(9.5367431640625e-07)) / requested)
    before = wp.float64(0.0)
    for a in range(9):
        before += pop[i, j, a]
    rest = wp.float64(0.0)
    for a in range(1, 9):
        pop[i, j, a] += factor * transfer[a]
        rest += pop[i, j, a]
    pop[i, j, 0] = before - rest
    if pop[i, j, 0] < wp.float64(0.0) or not wp.isfinite(factor):
        wp.atomic_max(error, 2, 17)
    diag[i, j, 3] = requested
    diag[i, j, 4] = factor * requested
    diag[i, j, 5] = factor

@wp.kernel
def health(phi: wp.array2d(dtype=wp.float64), temp: wp.array2d(dtype=wp.float64), hc: wp.array3d(dtype=wp.float64), clock: wp.array(dtype=wp.int32), error: wp.array(dtype=wp.int32), first: wp.array(dtype=wp.int32)):
    i, j = wp.tid()
    p = phi[i, j]
    bad = not wp.isfinite(p + temp[i, j]) or wp.abs(p) > wp.float64(1.1)
    for q in range(9):
        if hc[i, j, q] < wp.float64(0.0) or not wp.isfinite(hc[i, j, q]):
            bad = True
    if bad or error[0] != 0 or error[1] != 0 or (error[2] != 0):
        wp.atomic_min(first, 0, clock[0])
for _precision_name, _precision_value in list(globals().items()):
    if not _precision_name.startswith('_fp64_'):
        globals()['_fp64_' + _precision_name] = wp.constant(wp.float64(_precision_value)) if isinstance(_precision_value, float) else _precision_value
for _precision_module in ['m', 'math']:
    if _precision_module in globals():
        for _precision_name, _precision_value in list(vars(globals()[_precision_module]).items()):
            globals()['_fp64_' + _precision_module + '_' + _precision_name] = wp.constant(wp.float64(_precision_value)) if isinstance(_precision_value, float) else _precision_value
