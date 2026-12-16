"""Three-dimensional D3Q7 finite-capacity salt transport, in lattice units.

S = sum(h) = q * a, q = (1 - phi)/2 + delta, a = C_liquid/C_infty.
The axial pairs transfer one signed flux per internal face; no explicit source
is needed when the phase changes. Arrays use (x, y, z, direction) ordering.
"""
from q7 import CS2, W


def _neighbor(field, axis, offset, xp, bounded_axes):
    """Sample at coordinate + offset with constant extension at physical walls."""
    arr = xp.roll(field, -offset, axis=axis)
    if axis in bounded_axes:
        plane = -1 if offset == 1 else 0
        arr.swapaxes(0, axis)[plane] = field.swapaxes(0, axis)[plane]
    return arr


def _capacity(phi, delta, xp):
    q = (1 - phi) * 0.5 + delta
    if not bool(xp.all(xp.isfinite(q) & (q > 0))):
        raise ValueError("Nonpositive or nonfinite salt capacity")
    return q


def _incoming_reference(q, xp, bounded_axes):
    ref = xp.empty(q.shape + (7,), dtype=q.dtype)
    for axis in range(3):
        plus = 1 + 2*axis
        ref[...,plus] = W[plus] * xp.minimum(q, _neighbor(q, axis, -1, xp, bounded_axes))
        ref[...,plus+1] = W[plus+1] * xp.minimum(q, _neighbor(q, axis, 1, xp, bounded_axes))
    ref[...,0] = q - ref[...,1:].sum(axis=-1)
    return ref


def salt_init(phi, activity, xp, *, delta=1.e-6, open_x=True, closed=False):
    q = _capacity(phi, delta, xp)
    a = xp.asarray(activity, dtype=xp.float64)
    if not bool(xp.all(xp.isfinite(a) & (a >= 0))):
        raise ValueError("Liquid salt activity must be finite and nonnegative")
    bounded_axes = (0,1,2) if closed else (0,) if open_x else ()
    return _incoming_reference(q, xp, bounded_axes) * a[...,None]


def _equilibrium(mass, v, xp):
    eq = xp.empty(mass.shape + (7,), dtype=mass.dtype)
    # D3Q7 supports the three diagonal second moments, no off-diagonal ones.
    second = CS2 + v*v
    eq[...,1::2] = 0.5 * mass[...,None] * (second + v)
    eq[...,2::2] = 0.5 * mass[...,None] * (second - v)
    eq[...,0] = mass - eq[...,1:].sum(axis=-1)
    return eq


def _positive_update(pop, change, mass, xp):
    change[...,0] = -change[...,1:].sum(axis=-1)
    falling = change < 0
    bound = (pop - 1.e-15*mass[...,None]) / xp.where(falling, -change, 1.)
    alpha = xp.clip(xp.where(falling, bound, 1.).min(axis=-1), 0., 1.)
    alpha = xp.where(alpha < 1., alpha * (1.-2.**-20), alpha)
    result = pop + alpha[...,None]*change
    result[...,0] = mass - result[...,1:].sum(axis=-1)
    return result


def _entropy(pop, eq, mass, beta, xp):
    """Cylinder H flux/ghost entropy split projected on three axial fluxes."""
    if bool(xp.any((~xp.isfinite(eq)) | ((mass[...,None] > 0) & (eq <= 0)))):
        raise FloatingPointError("Inadmissible D3Q7 salt equilibrium")
    diff = pop - eq
    ds = xp.zeros_like(pop)
    ds[...,1::2] = 0.5*(diff[...,1::2] - diff[...,2::2])
    ds[...,2::2] = -ds[...,1::2]
    dh = diff - ds
    dh[...,0] = -dh[...,1:].sum(axis=-1)
    positive = xp.where(mass[...,None] > 0, eq, xp.asarray(W))
    weighted = dh / positive
    hh = (weighted*dh).sum(axis=-1)
    sh = (weighted*ds).sum(axis=-1)
    logeq = xp.log(positive/xp.asarray(W))
    corr = (dh*(logeq - logeq[...,:1])).sum(axis=-1)
    active = (hh > mass*1.e-28) & (xp.abs(dh).sum(axis=-1) > mass*1.e-7)
    # Rate = beta*gamma. On empty or near-equilibrium sites the ghost rate is 1.
    rate = 1. + xp.where(active, (corr - (2.*beta-1.)*sh)/xp.where(active, hh, 1.), 0.)
    return _positive_update(pop, -2.*beta*ds-rate[...,None]*dh, mass, xp)


def _slope(values, axis, xp, bounded_axes):
    left = values - _neighbor(values, axis, -1, xp, bounded_axes)
    right = _neighbor(values, axis, 1, xp, bounded_axes) - values
    magnitude = xp.minimum(.5*xp.abs(left+right), 2.*xp.minimum(xp.abs(left),xp.abs(right)))
    return xp.where(left*right > 0., xp.sign(left)*magnitude, 0.)


def salt_step(h, phi, u, diffusivity, xp, *, delta=1.e-6, gray=True,
              open_x=True, closed=False, inlet_activity=1., grad_phi=None, return_boundary=False):
    """Advance one step using new phi and the transport velocity at the old level.

    If provided, grad_phi is the local new-phase gradient in lattice units.
    Otherwise use an axial centred difference. With closed=True all six faces
    have zero salt flux. Otherwise open_x=False is triply periodic.
    return_boundary=True also returns the net imposed boundary mass this step.
    """
    if diffusivity < 0 or inlet_activity < 0:
        raise ValueError("Negative salt diffusivity or inlet activity")
    open_x = open_x and not closed
    bounded_axes = (0,1,2) if closed else (0,) if open_x else ()
    if open_x and h.shape[0] < 3:
        raise ValueError("Open salt boundaries need at least three x planes")
    q = _capacity(phi, delta, xp)
    if not bool(xp.all(xp.isfinite(h) & (h >= 0))):
        raise FloatingPointError("Invalid pre-collision salt population")
    mass = h.sum(axis=-1)
    activity = mass/q
    if grad_phi is None:
        grad = xp.stack([.5*(_neighbor(q, i, 1, xp, bounded_axes) - _neighbor(q, i, -1, xp, bounded_axes))
                         for i in range(3)], axis=-1)
    else:
        grad = -.5*grad_phi
    drift = diffusivity*grad/q[...,None]
    beta = .5 / (.5 + diffusivity/CS2)
    incoming = _incoming_reference(q, xp, bounded_axes)
    opposite = (0,2,1,4,3,6,5)
    outgoing = incoming[...,opposite]
    post = _entropy(h, _equilibrium(mass, u+drift, xp), mass, beta, xp)
    ref_post = _entropy(incoming, _equilibrium(q, drift, xp), q, beta, xp)
    post = _positive_update(h, post-h + activity[...,None]*(outgoing-ref_post), mass, xp)
    if gray:
        fs = xp.clip(.5*(1.+phi),0.,1.)[...,None]
        post = (1.-fs)*post + fs*h[...,opposite]

    predictor = xp.zeros_like(mass)
    for axis in range(3):
        adv = mass*u[...,axis]
        predictor -= .25*(_neighbor(adv,axis,1,xp,bounded_axes) - _neighbor(adv,axis,-1,xp,bounded_axes))
    dest = xp.empty_like(post)
    dest[...,0] = post[...,0]
    for axis in range(3):
        plus = 1 + 2*axis
        right_q = _neighbor(q,axis,1,xp,bounded_axes)
        right_a = _neighbor(activity,axis,1,xp,bounded_axes)
        right_s = _neighbor(mass,axis,1,xp,bounded_axes)
        speed = .5*(u[...,axis]+_neighbor(u[...,axis],axis,1,xp,bounded_axes))
        diffusion = diffusivity*2.*q*right_q/(q+right_q)*(activity-right_a)
        centered = .5*speed*(mass+right_s+predictor+_neighbor(predictor,axis,1,xp,bounded_axes))
        relative_jump = (activity-right_a)/xp.where(activity+right_a > 0., activity+right_a, 1.)
        spread = relative_jump**2
        left_adv, right_adv = speed*mass, speed*right_s
        lower = diffusion+centered+spread*(xp.minimum(left_adv,right_adv)-centered)
        upper = diffusion+centered+spread*(xp.maximum(left_adv,right_adv)-centered)
        forward = post[...,plus]
        back = _neighbor(post[...,plus+1],axis,1,xp,bounded_axes)
        requested = xp.clip(forward-back, lower, upper)
        slope = _slope(mass,axis,xp,bounded_axes)
        donor = xp.where(speed>=0.,mass,right_s)
        signed_slope = xp.where(speed>=0.,slope,-_neighbor(slope,axis,1,xp,bounded_axes))
        donor_flux = diffusion+speed*donor
        face_flux = donor_flux+.5*speed*signed_slope
        requested = xp.clip(requested, xp.minimum(donor_flux,face_flux), xp.maximum(donor_flux,face_flux))
        transfer = xp.clip(requested,-back,forward)
        dest[...,plus+1] = forward-transfer
        dest[...,plus] = xp.roll(back+transfer,1,axis=axis)
        if axis in bounded_axes:
            # Each outward population stays in the same boundary cell.
            dst = dest.swapaxes(0,axis)
            src = post.swapaxes(0,axis)
            dst[-1,...,plus+1] = src[-1,...,plus]
            dst[0,...,plus] = src[0,...,plus+1]

    net = xp.asarray(0., dtype=xp.float64)
    if open_x:
        inlet_mass = q[0]*inlet_activity
        outlet_flux = u[-1,...,0]*xp.where(u[-1,...,0]>=0,mass[-1],q[-1]*inlet_activity)
        outlet_mass = dest[-1].sum(axis=-1)-outlet_flux
        net = (inlet_mass-dest[0].sum(axis=-1)).sum() - outlet_flux.sum()
        inlet_eq = _equilibrium(inlet_mass,u[0],xp)
        interior_eq = _equilibrium(dest[1].sum(axis=-1),u[1],xp)
        dest[0] = _positive_update(inlet_eq,dest[1]-interior_eq,inlet_mass,xp)
        dest[-1] = _equilibrium(outlet_mass,u[-1],xp)
    if not bool(xp.all(xp.isfinite(dest) & (dest >= 0))):
        raise FloatingPointError("Salt transfer produced a nonfinite or negative population")
    return (dest,net) if return_boundary else dest
