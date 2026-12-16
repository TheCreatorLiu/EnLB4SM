"""Waasdorp ch. 5. SI inputs and independent, cell-centred Cartesian grids."""
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(BASE))
from phase_heat3d import phase_init, thermal_init
from salt3d import salt_init
from flow3d import DIRECTIONS, flow_init

DEFAULT_CELLS = 120
DEFAULT_EXTENT = 'square-full-depth'
GRID_CELLS = (24, 48, 120, 240)
PENALTY_RELAXATION_S = .001
# Box before applying the vertical symmetry planes. Heights are modelled water depths.
BOXES_M = {
    'square-full-depth': (.3, .3, .5),
    'near-full-depth': (.4, .2, .5),
    'near': (.4, .2, .3),
    'experimental': (.8, .4, .5),
}

def density(t, c, xp=np):
    """Freshwater density and Laliberte-Cooper NaCl apparent solute density."""
    water = 1000 * (1 - (t + 288.9414) * (t - 3.9863)**2 / (508929.2 * (t + 68.12963)))
    apparent = ((-.00324112223655149*c + .0636354335906616) *
                xp.exp(1e-6*(3317.34854426537+t)**2) /
                (c + 1.01371399467365 + .0145951015210159*t))
    return 1 / ((1-c)/water + c/apparent)

def buoyancy_z(fl, tc, cl, c, xp):
    return c['gravity_lu']*fl**3*(density(tc,cl,xp)/c['rho_ref']-1)


def penalty_velocity(f, fl, tc, cl, c, xp):
    """Physical macroscopic velocity in lattice units, including the half-step drag."""
    u = f @ xp.asarray(DIRECTIONS, dtype=xp.float64)
    u[..., 2] += .5*buoyancy_z(fl, tc, cl, c, xp)
    u /= (1.+.5*c['penalty_gamma_lattice']*(fl < .5))[..., None]
    return u


def configuration(fluid, cells=DEFAULT_CELLS, domain='quarter', extent=DEFAULT_EXTENT, flow_mrt='filtered-shear', boundary=None,
                  salt_advection=None, thermal_transport=None, *, dt_s=None):
    if cells not in GRID_CELLS or fluid not in ('water', 'nacl10') or domain not in ('full', 'half', 'quarter'):
        raise ValueError('Choose water/nacl10, D24/D48/D120/D240, and full/half/quarter')
    if flow_mrt not in ('weighted-shear','filtered-shear','legacy'):
        raise ValueError('Unknown pressure-MRT shear projection')
    if salt_advection is None:
        salt_advection={'legacy':'inventory','weighted-shear':'anomaly','filtered-shear':'balanced-anomaly'}[flow_mrt]
    if salt_advection not in ('inventory','anomaly','balanced-anomaly','capacity-anomaly'):
        raise ValueError('Unknown salt advection')
    if thermal_transport is None:
        thermal_transport='limited' if flow_mrt=='filtered-shear' else 'kinetic'
    if thermal_transport not in ('kinetic','limited'):
        raise ValueError('Unknown thermal face transport')
    if extent not in BOXES_M:
        raise ValueError(f'Choose an extent from {tuple(BOXES_M)}')
    if boundary is None:
        boundary={'square-full-depth':'lateral-reservoir', 'near-full-depth':'lateral-reservoir',
                  'near':'reservoir', 'experimental':'tank'}[extent]
    if boundary not in ('reservoir','lateral-reservoir','tank') or (extent=='experimental' and boundary!='tank'):
        raise ValueError('Reservoir boundaries require a cropped near domain')
    lengths = BOXES_M[extent]
    c0 = .10 if fluid == 'nacl10' else 0.
    dx = .120/cells
    dt = .048/cells if dt_s is None else float(dt_s)
    if not np.isfinite(dt) or dt <= 0.:
        raise ValueError('The physical time step must be positive and finite')
    full = [round(length/dx) for length in lengths]
    mirrors = [domain != 'full', domain == 'quarter', False]
    shape = [n//2 if m else n for n, m in zip(full, mirrors)]
    rho = float(density(20., c0))
    nu = 1.115e-6 if c0 else 1.004e-6
    pr = 7.79 if c0 else 6.95
    alpha = nu/pr
    cp = 3710. if c0 else 4182.
    scale = dt/dx**2
    # Volumetric heat capacities relative to the ambient liquid.
    cp_s = 917.*2050./(rho*cp)
    return dict(fluid=fluid, domain=domain, extent=extent, flow_mrt=flow_mrt, boundary=boundary,
                thermal_transport=thermal_transport,
                salt_advection=salt_advection,salt_transport_reference=1.+1.e-6 if c0 and salt_advection!='inventory' else 0.,
                flow_ice_coupling='brinkman-positive-phi', penalty_relaxation_s=PENALTY_RELAXATION_S,
                initial_salt='bath-inventory-times-liquid-fraction',
                penalty_gamma_lattice=dt/PENALTY_RELAXATION_S,
                cells=cells, shape=shape, full_shape=full,
                mirrors=mirrors, volume_multiplier=2**sum(mirrors), dx_m=dx, dt_s=dt,
                diameter_m=.12, tank_m=list(lengths), sphere_center_m=[l/2 for l in lengths],
                ice_C=-16., ambient_C=20., T_scale=36., T_offset=-16.,
                c0=c0, rho_ref=rho, nu_si=nu, alpha_si=alpha, cp_l_si=cp, Pr=pr,
                D_salt_si=1.5e-9 if c0 else None, Le=alpha/1.5e-9 if c0 else None,
                nu=nu*scale, kl=alpha*scale, ks=2.2/(rho*cp)*scale, cp_s=cp_s,
                latent=917.*333500./(rho*cp*36.), dl=1.5e-9*scale if c0 else 0.,
                gravity_lu=-9.81*dt**2/dx, eps=.004/dx, dg=1.2*alpha*scale,
                dtref=15./36., tm=16./36., slope=-65.6/36. if c0 else 0.,
                delta=1.e-6, uin=0., thermal_ref=1., observation_interval_s=10,
                contour_interval_s=100, experimental_time_ratio=.69 if c0 else 1.)


def initial(c, xp):
    coords=[]
    for axis,(n,mirror) in enumerate(zip(c['shape'],c['mirrors'])):
        offset=c.get('origin_x',0) if axis==0 else 0
        full_extent=c.get('global_nx',n) if axis==0 else n
        coords.append(xp.arange(n,dtype=xp.float64)+.5+offset-(0 if mirror else full_extent/2))
    x,y,z = xp.ix_(*coords)
    r = xp.sqrt(x*x+y*y+z*z)
    phi = xp.tanh((c['cells']/2-r)/(2*c['eps']))
    grad = xp.stack(xp.broadcast_arrays(x,y,z), axis=-1)
    grad *= (-(1-phi**2)/(2*c['eps']*xp.where(r>0,r,1)))[...,None]
    fl = .5*(1-phi)
    u = xp.zeros(phi.shape+(3,), dtype=xp.float64)
    s = dict(g=phase_init(phi,c['dg'],xp,grad), t=thermal_init(fl,u,xp,1.))
    cl0 = 0.
    if c['c0']:
        # Even q has the same mirror neighbour as the boundary cell.
        # Interpolate total salt from pure ice to the bath: S=(1+delta)*fl.
        # q is the stored carrier capacity; the ambient activity is exactly one.
        activity = (1.+c['delta'])*fl/(fl+c['delta'])
        s['h'] = salt_init(phi,activity,xp,delta=c['delta'],open_x=False,closed=True)
        cl0 = c['c0']*activity
    force = xp.zeros_like(u)
    # At the specified quiescent initial velocity the Brinkman force is zero.
    force[...,2] = buoyancy_z(fl,36*fl-16,cl0,c,xp)
    s['f'] = flow_init(u,xp,force=force)
    return s
