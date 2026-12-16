from baseline_solver import *

@wp.kernel
def jfm_hybrid_prepare_h_off(g_in: wp.array3d(dtype=dtype), phi: wp.array2d(dtype=dtype), uc: wp.array2d(dtype=dtype), temp: wp.array2d(dtype=dtype), gp: wp.array3d(dtype=dtype), gu: wp.array3d(dtype=dtype), gt: wp.array3d(dtype=dtype), vv: wp.array3d(dtype=dtype), aa: wp.array2d(dtype=dtype), tg: wp.array2d(dtype=dtype), tt: wp.array2d(dtype=dtype), th: wp.array2d(dtype=dtype), fu_out: wp.array2d(dtype=dtype), qf_out: wp.array2d(dtype=dtype), previous: wp.array3d(dtype=dtype), midpoint: wp.array3d(dtype=dtype), step: int, extrapolate: int, error: wp.array(dtype=wp.int32)):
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
        if cp <= wp.float64(0.0) or not wp.isfinite(cp + pp):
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
            diffusivity = wp.float64(0.0)
            thermal = wp.float64(0.5) * ((wp.float64(1.0) + pp) * _fp64_kS + (wp.float64(1.0) - pp) * _fp64_kL) / cp
            tt[i, j] = wp.float64(0.5) + wp.float64(3.0) * _fp64_dtT * thermal
            for field in range(3):
                rate = wp.float64(0.0)
                if field == 1:
                    rate = wp.float64(0.5) * thermal * (_fp64_CPS - _fp64_CPL) / cp * (gx * gt[i, j, 0] + gy * gt[i, j, 1])
                elif field == 2:
                    rate = wp.float64(0.0)
                mid = rate
                if step > 1 and extrapolate == 1:
                    mid = wp.float64(1.5) * rate - wp.float64(0.5) * previous[field, i, j]
                previous[field, i, j] = rate
                midpoint[field, i, j] = mid * _fp64_dtG

@wp.kernel
def hybrid_phase_increments_h_off(phi: wp.array2d(dtype=dtype), uc: wp.array2d(dtype=dtype), dp: wp.array2d(dtype=dtype), jx: wp.array2d(dtype=dtype), jy: wp.array2d(dtype=dtype), pt: wp.array2d(dtype=dtype), ph: wp.array2d(dtype=dtype), error: wp.array(dtype=wp.int32)):
    i, j = wp.tid()
    pt[i, j] = wp.float64(0.0)
    ph[i, j] = wp.float64(0.0)
    if i >= 0 and j >= 0:
        pp = phi[i, j]
        kp = wp.float64(1.0) + _fp64_k0 - (wp.float64(1.0) - _fp64_k0) * pp
        cp = wp.float64(0.5) * ((wp.float64(1.0) + pp) * _fp64_CPS + (wp.float64(1.0) - pp) * _fp64_CPL)
        if cp <= wp.float64(0.0) or not wp.isfinite(cp + pp):
            wp.atomic_max(error, 2, 1)
        else:
            div = wp.float64(0.0)
            pt[i, j] = _fp64_Latent * dp[i, j] / (wp.float64(2.0) * cp)
            ph[i, j] = wp.float64(0.0)
for _precision_name, _precision_value in list(globals().items()):
    if not _precision_name.startswith('_fp64_'):
        globals()['_fp64_' + _precision_name] = wp.constant(wp.float64(_precision_value)) if isinstance(_precision_value, float) else _precision_value
for _precision_module in ['m', 'math']:
    if _precision_module in globals():
        for _precision_name, _precision_value in list(vars(globals()[_precision_module]).items()):
            globals()['_fp64_' + _precision_module + '_' + _precision_name] = wp.constant(wp.float64(_precision_value)) if isinstance(_precision_value, float) else _precision_value
