"""Local gradient candidate. Source-only delivery; no time integration performed.
Nominal nonequilibrium estimators use incoming populations and lattice units.
Their gradient interpretation assumes the unrestricted, resolved diffusive regime.
"""
import warp as wp
import baseline_solver as m
dtype=m.dtype
H64=m.H64
for _name, _value in vars(m).items():
    if _name.startswith('_fp64_'):globals()[_name]=_value

@wp.kernel
def phase_gradient(pop: wp.array3d(dtype=wp.float64), phi: wp.array2d(dtype=wp.float64), tau: wp.array2d(dtype=wp.float64), out: wp.array3d(dtype=wp.float64), error: wp.array(dtype=wp.int32)):
    i,j=wp.tid()
    gx=wp.float64(0.0)
    gy=wp.float64(0.0)
    for k in range(1,9):
        neq=pop[i,j,k]-_fp64_w[k]*(phi[i,j]+wp.float64(2.0))
        gx+=neq*_fp64_ed[k,0]
        gy+=neq*_fp64_ed[k,1]
    tt=tau[i,j]
    if tt<=wp.float64(0.0) or not wp.isfinite(tt+gx+gy):
        wp.atomic_max(error,0,71)
    else:
        out[i,j,0]=-wp.float64(3.0)*gx/tt
        out[i,j,1]=-wp.float64(3.0)*gy/tt

@wp.kernel
def hc_collide_local(pop: wp.array3d(dtype=H64), phi: wp.array2d(dtype=dtype), velocity: wp.array3d(dtype=dtype), grad_phi_new: wp.array3d(dtype=dtype), tau_out: wp.array2d(dtype=dtype), gamma_out: wp.array2d(dtype=dtype), alpha_out: wp.array2d(dtype=dtype), diag: wp.array3d(dtype=H64), error: wp.array(dtype=wp.int32)):
    i, j = wp.tid()
    p = _fp64_H64(phi[i, j])
    q = _fp64_hc_capacity(p)
    D = _fp64_hc_effective_diffusion(p)
    mix = D * q
    tau = _fp64_H64(wp.float64(0.5)) + _fp64_H64(wp.float64(3.0)) * D
    # Same post-G time level as phi; shared by physical and reference equilibria.
    coefficient = _fp64_H64(wp.float64(0.5)) * (_fp64_k0 - _fp64_H64(wp.float64(1.0)))
    gx = coefficient * _fp64_H64(grad_phi_new[i, j, 0])
    gy = coefficient * _fp64_H64(grad_phi_new[i, j, 1])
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
