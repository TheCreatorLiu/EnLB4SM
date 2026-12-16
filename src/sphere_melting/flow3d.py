"""D3Q19 pressure MRT in lattice units (rho0=dx=dt=1), direction index last.

The pressure equilibrium, product-form forcing and half-step momentum recovery
extend paper_flow.py from the cylinder. The full 19-moment basis below chooses
relaxation rates for the additional 3-D modes. Ice couples through symmetric
partial link reflection; the caller supplies any liquid-weighted body force.
"""
from functools import lru_cache
import numpy as np


DIRECTIONS = (
    (0, 0, 0), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0),
    (0, 0, 1), (0, 0, -1), (1, 1, 0), (-1, 1, 0), (1, -1, 0),
    (-1, -1, 0), (1, 0, 1), (-1, 0, 1), (1, 0, -1), (-1, 0, -1),
    (0, 1, 1), (0, -1, 1), (0, 1, -1), (0, -1, -1),
)
OPPOSITE = tuple(DIRECTIONS.index(tuple(-v for v in c)) for c in DIRECTIONS)
_WEIGHTS = np.array([1/3] + [1/18]*6 + [1/36]*12)
_C = np.array(DIRECTIONS, dtype=np.float64)
_X, _Y, _Z = _C.T
_X2, _Y2, _Z2 = _C.T**2
_M = np.array([
    np.ones(19), _X, _Y, _Z, _X2 + _Y2 + _Z2,
    _X2 - _Y2, _Y2 - _Z2, _X*_Y, _X*_Z, _Y*_Z,
    _X*_Y2, _X*_Z2, _Y*_X2, _Y*_Z2, _Z*_X2, _Z*_Y2,
    _X2*_Y2, _X2*_Z2, _Y2*_Z2,
])
_M_INV = np.linalg.inv(_M)


@lru_cache(maxsize=16)
def _relaxation(nu):
    if not np.isfinite(nu) or nu <= 0:
        raise ValueError("Lattice kinematic viscosity must be finite and positive")
    shear = 1 / (0.5 + 3*nu)
    rates = np.array([1] + [1.1]*3 + [1] + [shear]*5 + [1.2]*6 + [1]*3)
    # Distributions are row vectors, whereas M maps column populations to moments.
    return np.ascontiguousarray((_M_INV @ (rates[:, None]*_M)).T)


def _kinetic(u, xp):
    eu = u @ xp.asarray(_C.T)
    u2 = xp.sum(u*u, axis=-1, keepdims=True)
    return xp.asarray(_WEIGHTS)*(3*eu + 4.5*eu*eu - 1.5*u2)


def _equilibrium(p, kinetic, xp):
    pressure = 3*xp.asarray(p)[..., None]
    eq = kinetic + pressure*xp.asarray(_WEIGHTS)
    eq[..., 0] -= pressure[..., 0]
    return eq


def flow_macros(f, force, xp):
    """Return velocity and gauge pressure of populations at the same time level."""
    u = f @ xp.asarray(_C)
    if force is not None:
        u += .5*force
    # p=cs²/(1-w0)*(sum(moving f_i) - 3/2*w0*u²), w0=cs²=1/3.
    p = .5*(f[..., 1:].sum(axis=-1) - .5*(u*u).sum(axis=-1))
    return u, p


def flow_init(u, xp, *, p=0., force=None):
    """Initialize a given velocity field and pressure, optionally with half force."""
    u = xp.asarray(u, dtype=xp.float64)
    if u.ndim != 4 or u.shape[-1] != 3:
        raise ValueError("Velocity requires shape (nx,ny,nz,3)")
    kinetic = _kinetic(u, xp)
    f = _equilibrium(p, kinetic, xp)
    if force is not None:
        # Half-force initialization needs to preserve pressure as well as velocity.
        # A pure first-moment offset has zero moving sum by lattice symmetry.
        f -= 1.5*xp.asarray(_WEIGHTS)*(xp.asarray(force) @ xp.asarray(_C.T))
    return f


def flow_step(f, fs, force, nu, uin, xp, open_x=True, closed=False):
    """Advance once. Return (f_next, u_n, p_n) for old-time explicit scalar advection.

    fs is the solid fraction at cells. force may be None, a three-vector, or a
    field broadcastable to f.shape[:-1] + (3,). open_x=True prescribes axial
    velocity on the left and zero pressure on the right, with periodic y/z.
    With open_x=False, all faces are periodic unless closed=True, which places
    stationary halfway bounce-back walls on all six external faces.
    """
    if f.ndim != 4 or f.shape[-1] != 19 or fs.shape != f.shape[:-1]:
        raise ValueError("Expected (...,19) populations and matching 3-D solid fraction")
    if open_x and f.shape[0] < 4:
        raise ValueError("Open x faces need two distinct interior planes")
    if open_x and closed:
        raise ValueError("Open x faces and six closed walls are mutually exclusive")
    if force is not None:
        force = xp.asarray(force, dtype=xp.float64)
    u, p = flow_macros(f, force, xp)
    kinetic = _kinetic(u, xp)
    equilibrium = _equilibrium(p, kinetic, xp)
    drive = equilibrium - f
    if force is None:
        post = f + drive @ xp.asarray(_relaxation(float(nu)))
    else:
        projection = force @ xp.asarray(_C.T) - (u*force).sum(axis=-1, keepdims=True)
        forcing = 3*projection*(xp.asarray(_WEIGHTS) + kinetic)
        post = f + forcing + (drive - .5*forcing) @ xp.asarray(_relaxation(float(nu)))
    streamed = xp.empty_like(post)
    streamed[..., 0] = post[..., 0]
    for i, c in enumerate(DIRECTIONS[1:], start=1):
        incoming = xp.roll(post[..., i], c, axis=(0, 1, 2))
        weight = .5*(fs + xp.roll(fs, c, axis=(0, 1, 2)))
        streamed[..., i] = incoming + weight*(post[..., OPPOSITE[i]] - incoming)
        if closed:
            # A pull that crosses any face reflects the outgoing opposite at
            # this same cell, also for diagonal links that cross two faces.
            for axis, shift in enumerate(c):
                if shift:
                    face = [slice(None)]*3
                    face[axis] = 0 if shift > 0 else -1
                    face = tuple(face)
                    streamed[face + (i,)] = post[face + (OPPOSITE[i],)]
    if open_x:
        # Overwrite all wrapped x-face entries by non-equilibrium extrapolation.
        for face, inside in ((0, 1), (-1, -2)):
            force_inside = None
            if force is not None:
                force_inside = xp.broadcast_to(force, u.shape)[inside]
            ui, pi = flow_macros(streamed[inside], force_inside, xp)
            ub, pb = ui, 0.
            if face == 0:
                ub = xp.zeros_like(ui)
                ub[..., 0] = uin
                pb = pi
            streamed[face] = (streamed[inside] - _equilibrium(pi, _kinetic(ui, xp), xp)
                              + _equilibrium(pb, _kinetic(ub, xp), xp))
    return streamed, u, p
