"""AFiD concentration PDE, zero-flow conservative capacity formulation.
P=(1+psi)/2, p=1-P+1e-6, S=p Cl/C0.
S_t=DL div(p grad(S/p)) = DL lap(S)-div(S DL grad(log p)).
Cl_t=DL(lap Cl-grad(P).grad(Cl)/p)+Cl Pt/p.
Entropy function imported unchanged; stationary-defect correction retained.
This test does NOT implement nonzero-flow div(p u) source.
No capacity/concentration clipping, diffusivity floor or salt refill.
"""
import os
DELTA = float(os.environ.get('H_AFID_DELTA', '1e-6'))
import baseline_solver as m
from baseline_solver import wp, HV9, H64, dtype, k0, DL, NX, NY, Q, HW, ed, ei, clamp_i, Le, MC, hc_entropy

@wp.func
def af_capacity(p: H64):
    return (_fp64_H64(wp.float64(1.0)) - p) * _fp64_H64(wp.float64(0.5)) + _fp64_H64(_fp64_DELTA)

@wp.func
def af_effective_diffusion(p: H64):
    return _fp64_H64(_fp64_DL)

@wp.func
def af_reference(phi: wp.array2d(dtype=dtype), i: int, j: int, reverse: int):
    q = _fp64_af_capacity(_fp64_H64(phi[i, j]))
    out = _fp64_HV9()
    rest = _fp64_H64(wp.float64(0.0))
    direction = int(1)
    if reverse == 1:
        direction = -1
    for a in range(1, _fp64_Q):
        ix = (i + direction * _fp64_ei[a, 0] + _fp64_NX) % _fp64_NX
        jy = _fp64_clamp_i(j + direction * _fp64_ei[a, 1], 0, _fp64_NY - 1)
        qq = _fp64_af_capacity(_fp64_H64(phi[ix, jy]))
        out[a] = _fp64_HW[a] * (_fp64_H64(wp.float64(0.5)) * (q + qq))
        rest += out[a]
    out[0] = q - rest
    return out

@wp.kernel
def af_initialize(phi: wp.array2d(dtype=dtype), uc: wp.array2d(dtype=dtype), pop: wp.array3d(dtype=H64), error: wp.array(dtype=wp.int32)):
    i, j = wp.tid()
    q = _fp64_af_capacity(_fp64_H64(phi[i, j]))
    mass = q * (_fp64_H64(wp.float64(1.0)) + (_fp64_H64(wp.float64(1.0)) - _fp64_H64(_fp64_k0)) * _fp64_H64(uc[i, j]))
    if q <= _fp64_H64(wp.float64(0.0)) or mass < _fp64_H64(wp.float64(0.0)):
        wp.atomic_max(error, 2, 11)
    reference = _fp64_af_reference(phi, i, j, 1)
    for a in range(_fp64_Q):
        pop[i, j, a] = reference[a] * (mass / q)

@wp.kernel
def af_macro(pop: wp.array3d(dtype=H64), phi: wp.array2d(dtype=dtype), uc: wp.array2d(dtype=dtype), fu: wp.array2d(dtype=dtype), error: wp.array(dtype=wp.int32)):
    i, j = wp.tid()
    mass = _fp64_H64(wp.float64(0.0))
    for a in range(_fp64_Q):
        val = pop[i, j, a]
        mass += val
        if val < _fp64_H64(wp.float64(0.0)) or not wp.isfinite(val):
            wp.atomic_max(error, 2, 12)
    q = _fp64_af_capacity(_fp64_H64(phi[i, j]))
    if q <= _fp64_H64(wp.float64(0.0)):
        wp.atomic_max(error, 2, 13)
    value = (mass / q - _fp64_H64(wp.float64(1.0))) / (_fp64_H64(wp.float64(1.0)) - _fp64_H64(_fp64_k0))
    uc[i, j] = wp.float64(value)
    fu[i, j] = wp.float64(_fp64_H64(wp.float64(1.0)) / _fp64_H64(_fp64_Le) + _fp64_H64(_fp64_MC) * (_fp64_H64(wp.float64(1.0)) + (_fp64_H64(wp.float64(1.0)) - _fp64_H64(_fp64_k0)) * value))


@wp.kernel
def hc_collide_export(pop: wp.array3d(dtype=H64), phi: wp.array2d(dtype=dtype), velocity: wp.array3d(dtype=dtype), grad_phi_new: wp.array3d(dtype=dtype), tau_out: wp.array2d(dtype=dtype), gamma_out: wp.array2d(dtype=dtype), alpha_out: wp.array2d(dtype=dtype), diag: wp.array3d(dtype=H64), error: wp.array(dtype=wp.int32), vectors: wp.array4d(dtype=H64)):
    i, j = wp.tid()
    p = _fp64_H64(phi[i, j])
    q = _fp64_af_capacity(p)
    D = _fp64_af_effective_diffusion(p)
    mix = D * q
    tau = _fp64_H64(wp.float64(0.5)) + _fp64_H64(wp.float64(3.0)) * D
    # Same post-G time level as phi; shared by physical and reference equilibria.
    coefficient = _fp64_H64(wp.float64(0.5)) * (-_fp64_H64(wp.float64(1.0)))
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
            incoming = _fp64_af_reference(phi, i, j, 1)
            outgoing = _fp64_af_reference(phi, i, j, 0)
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
            # Same-input diagnostic only; the unmodified observed kernel advances H.
            for aa in range(_fp64_Q):
                vectors[i,j,aa,0]=result[aa]
                vectors[i,j,aa,1]=incoming[aa]
                vectors[i,j,aa,2]=outgoing[aa]
                vectors[i,j,aa,3]=reference_eq[aa]
                vectors[i,j,aa,4]=eq[aa]
                vectors[i,j,aa,5]=reference_post[aa]

            req_min = reference_eq[0]
            eq_minimum = eq[0]
            rin_min = incoming[0]
            rout_min = outgoing[0]
            for a in range(_fp64_Q):
                req_min = wp.min(req_min, reference_eq[a])
                eq_minimum = wp.min(eq_minimum, eq[a])
                rin_min = wp.min(rin_min, incoming[a])
                rout_min = wp.min(rout_min, outgoing[a])
            diag[i, j, 8] = ra
            diag[i, j, 9] = rg
            diag[i, j, 10] = req_min
            diag[i, j, 11] = eq_minimum
            diag[i, j, 12] = rin_min
            diag[i, j, 13] = incoming[0]
            diag[i, j, 14] = rout_min
            diag[i, j, 15] = outgoing[0]
            diag[i, j, 16] = req_min / q
            diag[i, j, 17] = eq_minimum / mass

            change = _fp64_HV9()
            balance_norm = _fp64_H64(wp.float64(0.0))
            total_change = _fp64_H64(wp.float64(0.0))
            for a in range(1, _fp64_Q):
                correction = mass / q * (outgoing[a] - reference_post[a])
                balance_norm += wp.abs(correction)
                change[a] = result[a] + correction - pv[a]
                total_change += change[a]
            change[0] = -total_change
            for aa in range(_fp64_Q):
                vectors[i,j,aa,6]=change[aa]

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

for _precision_name, _precision_value in list(globals().items()):
    if not _precision_name.startswith('_fp64_'):
        globals()['_fp64_' + _precision_name] = wp.constant(wp.float64(_precision_value)) if isinstance(_precision_value, float) else _precision_value
for _precision_module in ['m', 'math']:
    if _precision_module in globals():
        for _precision_name, _precision_value in list(vars(globals()[_precision_module]).items()):
            globals()['_fp64_' + _precision_module + '_' + _precision_name] = wp.constant(wp.float64(_precision_value)) if isinstance(_precision_value, float) else _precision_value

@wp.kernel
def export_reference(phi: wp.array2d(dtype=dtype), incoming: wp.array3d(dtype=H64), outgoing: wp.array3d(dtype=H64), chi: wp.array2d(dtype=H64)):
    i,j=wp.tid()
    rin=_fp64_af_reference(phi,i,j,1)
    rout=_fp64_af_reference(phi,i,j,0)
    chi[i,j]=_fp64_af_capacity(phi[i,j])
    for a in range(_fp64_Q):
        incoming[i,j,a]=rin[a]
        outgoing[i,j,a]=rout[a]
