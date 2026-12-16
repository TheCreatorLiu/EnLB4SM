"""Lattice-unit D3Q7 entropic phase and temperature updates for a melting sphere.

Spatial array axes are x,y,z. Phase +1 denotes solid, -1 liquid. FP64
distributions store phi+2 and T+1; only T-ambient enters the advective moments.
The axial stencil supports three diagonal second moments, and no mixed ones.
"""
from q7 import W, CS2


def _flux(pop, xp):
    return xp.stack((pop[..., 1]-pop[..., 2], pop[..., 3]-pop[..., 4],
                     pop[..., 5]-pop[..., 6]), axis=-1)


def _check_positive(arr, xp, floor, field):
    if bool(xp.any(~xp.isfinite(arr) | (arr <= floor))):
        raise FloatingPointError(f"{field} contains an inadmissible population")


def _stream(post, xp, closed=False):
    result = xp.empty_like(post)
    result[..., 0] = post[..., 0]
    for axis in range(3):
        positive = 1 + 2*axis
        result[..., positive] = xp.roll(post[..., positive], 1, axis=axis)
        result[..., positive+1] = xp.roll(post[..., positive+1], -1, axis=axis)
        if closed:
            # Half-way, zero-normal-flux wall: the missing incoming
            # population equals the opposite outgoing one at the same cell.
            lower = [slice(None)] * 3
            upper = lower.copy()
            lower[axis], upper[axis] = 0, -1
            result[tuple(lower)+(positive,)] = post[tuple(lower)+(positive+1,)]
            result[tuple(upper)+(positive+1,)] = post[tuple(upper)+(positive,)]
    return result


def _collide(pop, eq, tau, xp, phase=None):
    """Recover scalar flux at 1/tau and adapt the remaining modes by entropy."""
    heat = phase is not None
    floor = 1e-30 if heat else 1e-12
    _check_positive(eq, xp, 0.0 if heat else floor, "Equilibrium")
    _check_positive(pop, xp, 0.0 if heat else floor, "Collision input")
    diff = pop - eq
    ds = xp.zeros_like(diff)
    for axis in range(3):
        pos = 1 + 2*axis
        ds[..., pos] = 0.5*(diff[..., pos] - diff[..., pos+1])
        ds[..., pos+1] = -ds[..., pos]
    dh = diff - ds
    dh[..., 0] = -dh[..., 1:].sum(axis=-1)
    sh = xp.sum(dh*ds/eq, axis=-1)
    hh = xp.sum(dh*dh/eq, axis=-1)
    inv_tau = 1/tau
    if heat:
        log_ratio = xp.log(eq/xp.asarray(W))
        corr = xp.sum(dh*(log_ratio-log_ratio[..., :1]), axis=-1)
        active = hh > 1e-26
    else:
        # G equilibrium equals w_i * mass, so its entropy-gradient
        # contraction with the zero-mass higher-order residual vanishes.
        corr = 0.0
        active = (hh > 1e-12) & (xp.sum(xp.abs(dh),axis=-1) > 1e-7*eq.sum(axis=-1))
    rate = 1 + (corr - (inv_tau-1)*sh)/xp.where(active, hh, 1)
    if heat:
        rate = xp.where(phase < -0.999, xp.clip(rate, 1.65, 1.9), rate)
    rate = xp.where(active, rate, 1)
    omega = -xp.asarray(inv_tau)[..., None]*ds - rate[..., None]*dh
    omega[..., 0] = -omega[..., 1:].sum(axis=-1)
    decreasing = omega < 0
    ratios = xp.where(decreasing, (pop-floor)/xp.where(decreasing, -omega, 1), 1)
    alpha = xp.clip(ratios.min(axis=-1), 0, 1)
    buffer = 1-2**-20 if heat else 0.999999
    alpha = xp.where(alpha < 1, alpha*buffer, alpha)
    post = pop + alpha[..., None]*omega
    post[..., 0] = pop.sum(axis=-1) - post[..., 1:].sum(axis=-1)
    return post


def phase_init(phi, dg, xp, gradient=None):
    phi = xp.asarray(phi, dtype=xp.float64)
    pop = (phi[..., None]+2)*xp.asarray(W)
    if gradient is not None:
        tau = 0.5 + dg/CS2
        for axis in range(3):
            pos = 1 + 2*axis
            correction = tau*W[pos]*gradient[..., axis]
            pop[..., pos] -= correction
            pop[..., pos+1] += correction
    _check_positive(pop, xp, 1e-12, "Initial G")
    return pop


def phase_step(g, temp, cl, dg, eps, dtref, tm, slope, xp, open_x=True, closed=False):
    """Return streamed G, phi and its same-level local non-equilibrium gradient."""
    if dg <= 0 or eps <= 0 or dtref <= 0:
        raise ValueError("Phase diffusivity, width and temperature scale must be positive")
    if closed and open_x:
        raise ValueError("Closed walls require open_x=False")
    mass = g.sum(axis=-1)
    phi = mass - 2
    theta = (temp-tm-slope*cl)/dtref
    source = (dg/(2*eps**2)) * (1-phi**2)*(phi-theta)
    reacted = mass + source
    if bool(xp.any(~xp.isfinite(reacted) | (reacted < 1-1e-13) | (reacted > 3+1e-13))):
        raise FloatingPointError("G source left the admissible phase interval")
    weights = xp.asarray(W)
    tau = 0.5 + dg/CS2
    post = _collide(g, mass[..., None]*weights, tau, xp) + source[..., None]*weights
    post[..., 0] = reacted - post[..., 1:].sum(axis=-1)
    _check_positive(post, xp, 1e-12, "G collision/source")
    # Bound the outgoing directions about their same-mass equilibrium.
    # The per-direction interval is inherited by ordinary streaming.
    ref = reacted[..., None]*weights
    delta = post - ref
    ratio = xp.where(post > 3*weights, (3*weights-ref)/xp.where(delta>0,delta,1), 1)
    ratio = xp.where(post < weights, (weights-ref)/xp.where(delta<0,delta,1), ratio)
    post = ref + xp.clip(ratio.min(axis=-1),0,1)[..., None]*delta
    result = _stream(post, xp, closed)
    if open_x:
        result[0] = weights
        result[-1] = post[-2]
    phi_new = result.sum(axis=-1) - 2
    grad = -_flux(result,xp)/(CS2*tau)
    return result, phi_new, grad


def _thermal_eq(temp, u, xp, ambient):
    """Match mass, anomaly flux and the representable diagonal second moments."""
    mass = temp+1
    anomaly = temp-ambient
    eq = xp.empty(temp.shape+(7,),dtype=xp.float64)
    for axis in range(3):
        pos = 1 + 2*axis
        speed = u[..., axis]
        pair = CS2*mass + anomaly*speed**2
        flux = anomaly*speed
        eq[..., pos] = 0.5*(pair+flux)
        eq[..., pos+1] = 0.5*(pair-flux)
    eq[..., 0] = mass - eq[..., 1:].sum(axis=-1)
    return eq


def thermal_init(temp,u,xp,ambient=1.0):
    eq = _thermal_eq(xp.asarray(temp,dtype=xp.float64),u,xp,ambient)
    _check_positive(eq,xp,0,"Initial T")
    return eq


def _heated_top_links(result, post, temp, u, diffusivity, ambient, wall, xp):
    """Bound wall-normal flux corrections, conserving each internal pair.

    The prescribed wall is a node one lattice interval from the first fluid
    node. Use Fourier conduction on that link. A D3Q7 direction would instead
    inject w_z*(Twall-T) on the first step, independent of diffusivity.
    """
    if temp.shape[2] < 3:
        raise ValueError("The heated enclosure requires at least three z planes")
    left, right = temp[:,:,:-1], temp[:,:,1:]
    dl, dr = diffusivity[:,:,:-1], diffusivity[:,:,1:]
    dface = 2*dl*dr/(dl+dr)
    speed = .5*(u[:,:,:-1,2]+u[:,:,1:,2])
    # Signed transfer from lower to higher z. At the wall the normal speed
    # is zero and only the adjacent fluid's conductivity is relevant.
    low = speed*(xp.where(speed>=0,left,right)-ambient) + dface*(left-right)
    low[:,:,-1] = dl[:,:,-1]*(left[:,:,-1]-wall)
    forward = post[:,:,:-1,5]
    backward = post[:,:,1:,6]
    correction = forward-backward-low
    correction[:,:,-1] = 0.

    # Low-order fluid temperature, using the actual streamed transverse links
    # and the complete thermal source already present in post.
    reflected = result[..., :5].sum(axis=-1)+post[...,5:].sum(axis=-1)-1.
    low_temp = reflected.copy()
    low_temp[:,:,:-1] -= low
    low_temp[:,:,1:] += low
    lo, hi = temp.copy(), temp.copy()
    lo[:,:,:-1] = xp.minimum(left,right)
    hi[:,:,:-1] = xp.maximum(left,right)
    lo[:,:,1:] = xp.minimum(lo[:,:,1:],left)
    hi[:,:,1:] = xp.maximum(hi[:,:,1:],left)
    # Retain true local source and transverse transport in the admissible
    # change. Restrict only the extra, antisymmetric kinetic z-face flux.
    lo += reflected-temp
    hi += reflected-temp
    pos = xp.maximum(correction,0.)
    neg = xp.maximum(-correction,0.)
    incoming = xp.zeros_like(temp)
    outgoing = xp.zeros_like(temp)
    incoming[:,:,1:] += pos
    incoming[:,:,:-1] += neg
    outgoing[:,:,:-1] += pos
    outgoing[:,:,1:] += neg
    gain = xp.clip((hi-low_temp)/xp.where(incoming>0,incoming,1.),0.,1.)
    loss = xp.clip((low_temp-lo)/xp.where(outgoing>0,outgoing,1.),0.,1.)
    factor = xp.where(correction>=0, xp.minimum(loss[:,:,:-1],gain[:,:,1:]),
                      xp.minimum(gain[:,:,:-1],loss[:,:,1:]))
    flux = low + factor*correction
    result[:,:,:-1,6] = forward-flux
    result[:,:,1:,5] = backward+flux
    fixed = (1.+wall)*xp.asarray(W)
    _check_positive(fixed,xp,0,"Top-wall T")
    result[:,:,-1,:] = fixed
    _check_positive(result[...,5:],xp,0,"Heated-top normal transfer")


def thermal_step(t, phi_old, phi_new, grad_phi_new, u, k_l, k_s, cp_l, cp_s,
                 latent, xp, open_x=True, ambient=1.0, closed=False, top_temperature=None):
    """Return T populations, temperature and the local source before any wall flux.

    With closed walls, an optional fixed temperature is imposed on the z-max
    node plane after streaming, at zero wall velocity, as in the archive.
    """
    if min(k_l,k_s,cp_l,cp_s) <= 0 or latent < 0:
        raise ValueError("Check thermal conductivities, heat capacities and latent heat")
    if closed and open_x:
        raise ValueError("Closed walls require open_x=False")
    if top_temperature is not None and not closed:
        raise ValueError("A fixed top temperature requires closed walls")
    fs = .5*(1+phi_new)
    cp = cp_l + (cp_s-cp_l)*fs
    k = k_l + (k_s-k_l)*fs
    tau = 0.5 + k/(CS2*cp)
    temp = t.sum(axis=-1)-1
    eq = _thermal_eq(temp,u,xp,ambient)
    source = 0.5*latent*(phi_new-phi_old)/cp
    if cp_s != cp_l:
        flux_neq = _flux(t,xp) - (temp-ambient)[...,None]*u
        grad_temp = -flux_neq/(CS2*tau[...,None])
        source += 0.5*(cp_s-cp_l)*k/cp**2*xp.sum(grad_phi_new*grad_temp,axis=-1)
    post = _collide(t,eq,tau,xp,phase=phi_new) + source[...,None]*xp.asarray(W)
    post[...,0] = (temp+1+source) - post[...,1:].sum(axis=-1)
    _check_positive(post,xp,0,"T source injection")
    result = _stream(post,xp,closed)
    if top_temperature is not None:
        _heated_top_links(result,post,temp,u,k/cp,ambient,top_temperature,xp)
    if open_x:
        # Copy nonequilibrium from the interior after streaming. The inlet
        # fixes T, and backflow at the outlet takes T from the same reservoir.
        for x,interior in ((0,1),(-1,-2)):
            ti = result[interior].sum(axis=-1)-1
            value = xp.full_like(ti,ambient) if x==0 else xp.where(u[-1,...,0]<0,ambient,ti)
            interior_eq = _thermal_eq(ti,u[interior],xp,ambient)
            target_eq = _thermal_eq(value,u[interior],xp,ambient)
            result[x] = target_eq + (result[interior]-interior_eq)
            result[x,...,0] = value+1-result[x,...,1:].sum(axis=-1)
            _check_positive(result[x],xp,0,"Open thermal face")
    return result, result.sum(axis=-1)-1, source
