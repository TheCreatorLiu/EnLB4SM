"""Boundary-only clones: periodic horizontal neighbors, reflecting vertical neighbors. Body algebra unchanged."""

import warp as wp

import baseline_solver as m

import thermal_entropy as te

@wp.func
def slope(t: wp.array2d(dtype=wp.float64), i: int, j: int, axis: int, nx: int, ny: int, periodic: int):
    im = ((i - 1 + nx) % nx)
    ip = ((i + 1 + nx) % nx)
    jm = wp.clamp(j - 1, 0, ny - 1)
    jp = wp.clamp(j + 1, 0, ny - 1)
    a = t[i, j] - t[im, j]
    b = t[ip, j] - t[i, j]
    if axis == 1:
        a = t[i, j] - t[i, jm]
        b = t[i, jp] - t[i, j]
    return _fp64_minmod(wp.float64(2.0) * a, _fp64_minmod(wp.float64(0.5) * (a + b), wp.float64(2.0) * b))

@wp.func
def advection(t: wp.array2d(dtype=wp.float64), u: wp.array3d(dtype=wp.float64), i: int, j: int, nx: int, ny: int, periodic: int):
    im = ((i - 1 + nx) % nx)
    ip = ((i + 1 + nx) % nx)
    jm = wp.clamp(j - 1, 0, ny - 1)
    jp = wp.clamp(j + 1, 0, ny - 1)
    ur = wp.float64(0.5) * (wp.float64(u[i, j, 0]) + wp.float64(u[ip, j, 0]))
    ul = wp.float64(0.5) * (wp.float64(u[im, j, 0]) + wp.float64(u[i, j, 0]))
    ut = wp.float64(0.5) * (wp.float64(u[i, j, 1]) + wp.float64(u[i, jp, 1]))
    ub = wp.float64(0.5) * (wp.float64(u[i, jm, 1]) + wp.float64(u[i, j, 1]))
    if periodic == 0:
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
def cp_source(t: wp.array2d(dtype=wp.float64), phi: wp.array2d(dtype=wp.float64), source: wp.array2d(dtype=wp.float64), nx: int, ny: int, periodic: int):
    i, j = wp.tid()
    im = ((i - 1 + nx) % nx)
    ip = ((i + 1 + nx) % nx)
    jm = wp.clamp(j - 1, 0, ny - 1)
    jp = wp.clamp(j + 1, 0, ny - 1)
    gx = wp.float64(0.5) * (t[ip, j] - t[im, j])
    gy = wp.float64(0.5) * (t[i, jp] - t[i, jm])
    cx = wp.float64(0.5) * (_fp64_cp(wp.float64(phi[ip, j])) - _fp64_cp(wp.float64(phi[im, j])))
    cy = wp.float64(0.5) * (_fp64_cp(wp.float64(phi[i, jp])) - _fp64_cp(wp.float64(phi[i, jm])))
    c = _fp64_cp(wp.float64(phi[i, j]))
    k = _fp64_conductivity(wp.float64(phi[i, j]))
    source[i, j] = wp.float64(0.5) * k / (c * c) * (cx * gx + cy * gy)

@wp.kernel
def gradient(t: wp.array2d(dtype=wp.float64), g: wp.array3d(dtype=wp.float64), nx: int, ny: int, periodic: int):
    i, j = wp.tid()
    im = ((i - 1 + nx) % nx)
    ip = ((i + 1 + nx) % nx)
    jm = wp.clamp(j - 1, 0, ny - 1)
    jp = wp.clamp(j + 1, 0, ny - 1)
    g[i, j, 0] = wp.float64(wp.float64(0.5) * (t[ip, j] - t[im, j]))
    g[i, j, 1] = wp.float64(wp.float64(0.5) * (t[i, jp] - t[i, jm]))

for _key,_value in list(vars(te).items()):
    if _key.startswith("_fp64_"):globals()[_key]=_value
_fp64_slope=slope
_fp64_advection=advection
