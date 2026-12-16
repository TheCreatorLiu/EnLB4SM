"""Specialize the R17 entropy kernels in a separate process for a cylindrical bath."""
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / 'waasdorp_bounded_heat'
sys.path.insert(0, str(BASE))
import kernels
from config import configuration, buoyancy_z, density
from phase_heat3d import phase_init, thermal_init
from salt3d import salt_init


TABLE = {0: (6.95,.251,1.), 1: (7.,.248,1.23), 1.2: (7.01,.247,1.22),
         3.4: (7.15,.240,1.), 7: (7.46,.229,.75), 10: (7.79,.222,.69)}
FLOW_CUTOFF_MODES = ('baseline', 'drag', 'buoyancy', 'both')


def settings(wt=10., *, cells=120, dt_s=.001, init_mode='legacy', flow_cutoff='baseline',
             buoyancy_weight='cubic', phase_width_mm=None, conductive_source='moments'):
    """Map the fixed SI tank and sphere to a grid with `cells` per diameter."""
    cfg = configuration('nacl10' if wt else 'water', cells, dt_s=dt_s, salt_advection='capacity-anomaly')
    if wt not in (0.,10.):
        pr,ste,ratio=TABLE[wt]
        # Retain the two calibrated end-member viscosities. Table 5.1 fixes
        # Pr and Ste for the intermediate baths at 20 C.
        nu=(1.004+.111*wt/10.)*1.e-6
        cp=ste*333500./20.
        rho=float(density(20.,wt/100.))
        alpha=nu/pr
        scale=cfg['dt_s']/cfg['dx_m']**2
        cfg.update(fluid=f'nacl{wt:g}',c0=wt/100.,Pr=pr,nu_si=nu,cp_l_si=cp,rho_ref=rho,
                   alpha_si=alpha,nu=nu*scale,kl=alpha*scale,dg=1.2*alpha*scale,
                   ks=2.2/(rho*cp)*scale,cp_s=917.*2050./(rho*cp),
                   latent=917.*333500./(rho*cp*36.),Le=alpha/cfg['D_salt_si'],
                   experimental_time_ratio=ratio)
    nx, _, nz = cfg['full_shape']
    cfg.update(shape=[nx//2,1,nz], boundary='tank', flow_mrt='weighted-shear')
    if conductive_source not in ('moments','faces'):
        raise ValueError(f"Unknown conductive source {conductive_source}")
    if conductive_source=='faces':
        if cfg['thermal_transport']!='limited':
            raise ValueError('Face capacity correction requires the limited thermal solver')
        cfg['conductive_source']='faces'
    if phase_width_mm is not None:
        if not np.isfinite(phase_width_mm) or phase_width_mm <= 0.:
            raise ValueError('Phase width in mm must be positive and finite')
        cfg['eps'] = phase_width_mm * .001 / cfg['dx_m']
    if init_mode not in ('legacy','sensible','contact'):
        raise ValueError("Unknown temperature initialization: "+str(init_mode))
    if init_mode!='legacy':
        cfg['init_mode']=init_mode
    if flow_cutoff not in FLOW_CUTOFF_MODES:
        raise ValueError(f"Unknown flow cutoff mode: {flow_cutoff}")
    if flow_cutoff in ('drag', 'both'):
        cfg.update(penalty_fl_cutoff=.9, flow_ice_coupling='brinkman-liquid-fraction-cutoff')
    if flow_cutoff in ('buoyancy', 'both'):
        cfg['buoyancy_fl_cutoff']=.9
    if buoyancy_weight not in ('cubic', 'linear'):
        raise ValueError(f"Unknown buoyancy weight: {buoyancy_weight}")
    if buoyancy_weight == 'linear':
        if 'buoyancy_fl_cutoff' in cfg:
            raise ValueError("Linear and step-function buoyancy weights are mutually exclusive")
        cfg['buoyancy_weight'] = 'linear'
    # Physical outer-r reservoir is applied by radial_boundary after streaming.
    return cfg


def sphere_ring_fraction(r, z, radius, xp):
    """Exact sphere fraction of a unit-height annular cell at (r,z), in LU."""
    inner = r-.5
    area = 2.*r  # (r+.5)^2 - (r-.5)^2, omitting the common pi
    span = xp.maximum(radius**2-inner**2, 0.)
    z_full = xp.sqrt(xp.maximum(span-area, 0.))
    z_empty = xp.sqrt(span)

    def integral(face):
        # Integrate the filled area fraction from the equator to the face.
        # For |z| from z_full to z_empty, area/pi equals span - z^2.
        height = xp.abs(face)
        cap = xp.maximum(xp.minimum(height,z_empty)-z_full, 0.)
        curved = cap*(xp.minimum(span,area)-cap*(z_full+cap/3.))/area
        return xp.sign(face)*(xp.minimum(height,z_full)+curved)

    return xp.clip(integral(z+.5)-integral(z-.5), 0., 1.)


def initial(c, xp):
    nr, _, nz = c['shape']
    r, z = xp.ix_(xp.arange(nr)+.5, xp.arange(nz)+.5-nz/2)
    distance = xp.sqrt(r*r+z*z)[:,None,:]
    phi = xp.tanh((c['cells']/2.-distance)/(2.*c['eps']))
    grad = xp.zeros(phi.shape+(3,))
    slope = -(1.-phi**2)/(2.*c['eps']*distance)
    grad[...,0] = slope*r[:,None,:]
    grad[...,2] = slope*z[:,None,:]
    fl = .5*(1.-phi)
    from wall_temperature import initial_theta
    temperature=initial_theta(r,z,c,xp,c['wall_profile'])[:,None,:]
    mode=c.get('init_mode','legacy')
    if mode=='sensible':
        # Each diffuse cell inherits the sensible energy of its liquid and
        # solid fractions, referenced to the initial ice temperature.
        temperature = fl / (fl+c['cp_s']*(1.-fl))
    elif mode=='contact':
        solid=sphere_ring_fraction(r,z,c['cells']/2.,xp)[:,None,:]
        liquid=1.-solid
        temperature=liquid/(liquid+c['cp_s']*solid)
    activity = (1.+c['delta'])*fl/(fl+c['delta'])
    u = xp.zeros_like(grad)
    s = dict(g=phase_init(phi,c['dg'],xp,grad), t=thermal_init(temperature,u,xp,1.))
    if c['c0']:
        s['h']=salt_init(phi,activity,xp,delta=c['delta'],open_x=False,closed=True)
    if 'buoyancy_fl_cutoff' in c or c.get('buoyancy_weight') == 'linear':
        rho = density(36.*temperature-16.,c['c0']*activity,xp)
        if 'buoyancy_fl_cutoff' in c:
            buoy = xp.where(fl>=c['buoyancy_fl_cutoff'], c['gravity_lu']*(rho/c['rho_ref']-1.), 0.)
        else:
            buoy = c['gravity_lu']*fl*(rho/c['rho_ref']-1.)
        force = buoy*r[:,None,:]
    else:
        force = buoyancy_z(fl,36.*temperature-16.,c['c0']*activity,c,xp)*r[:,None,:]
    f = xp.zeros(phi.shape+(19,))
    for j, cz in enumerate((0,0,0,1,-1,1,1,-1,-1)):
        f[...,j] = -1.5*(1./9 if j<5 else 1./36)*cz*force
    s['f'] = f
    return s


def specialize(code, nu, salted=True, *, penalty_fl_cutoff=None, buoyancy_fl_cutoff=None,
               buoyancy_weight='cubic', conductive_source='moments'):
    edit = kernels.change
    if penalty_fl_cutoff is not None:
        code = edit(code, 'const double gamma=phi>0. ? PENALTY_GAMMA : 0.;',
                    f'const double gamma=fl<{penalty_fl_cutoff.hex()} ? PENALTY_GAMMA : 0.;')
    if buoyancy_fl_cutoff is not None:
        code = edit(code, 'const double buoyancy=GACC*fl*fl*fl*(rho/RHOREF-1.);',
                    f'const double buoyancy=fl>={buoyancy_fl_cutoff.hex()} ? GACC*(rho/RHOREF-1.) : 0.;')
    elif buoyancy_weight == 'linear':
        code = edit(code, 'const double buoyancy=GACC*fl*fl*fl*(rho/RHOREF-1.);',
                    'const double buoyancy=GACC*fl*(rho/RHOREF-1.);')
    code = edit(code, '#define HEAT_OPEN_AXES 0', '#define HEAT_OPEN_AXES 1')
    if salted:
        code = edit(code, '#define SALT_OPEN_AXES 0', '#define SALT_OPEN_AXES 1')
    code = edit(code, 'extern "C" __global__ void collide_fg(',
                '#define AXI_SALTED '+str(int(salted))+'\n#define NU '+nu.hex()+'\n'+(HERE/'flow.cuh').read_text()+
                '\nextern "C" __global__ void collide_fg(')
    if conductive_source=='faces':
        if 'void thermal_limited_stream(' not in code:
            raise ValueError('Face capacity correction requires the limited thermal solver')
        marker='extern "C" __global__ void collide_t('
        code=edit(code,marker,(HERE/'conductive_source.cuh').read_text()+'\n'+marker)
        start=code.index('    if(CPS!=1.)',code.index(marker))
        end=code.index('    scalar_collision<true>',start)
        code=code[:start]+'    source+=capacity_face_source(k,temp,phinew,capacity,conductivity);\n'+code[end:]
    start = code.index('    fmacro(f,u,uu,p);')
    end = code.index('    const double theta=', start)
    code = code[:start]+'''
    meridian_flow(k,f,fp,buoyancy,gamma,u);
    for(int j=0;j<3;j++)uall[3*k+j]=u[j];
'''+code[end:]
    code = edit(code,'const double source=(DG/', '''
    int ir=k/NZ, l=ir>0?k-NZ:k, right=ir+1<NX?k+NZ:k;
    double curved=.5*DG*(sum7(gall+7*right)-sum7(gall+7*l))/radius(k);
    const double source=curved+(DG/''')
    start = code.index('    for(int i=0;i<19;i++)',code.index('void tank_stream_fg'))
    end = code.index('    newphi[k]=',start)
    code = code[:start]+'''
    for(int j=0;j<9;j++){
        int a=x-cr[j],d=z-cz[j];
        if(d<0 || d>=NZ || a>=NX) f[19*k+j]=fp[19*k+reverse9[j]];
        else if(a<0) f[19*k+j]=-fp[19*d+reflect9[j]];
        else f[19*k+j]=fp[19*(a*NZ+d)+j];
    }
    for(int j=0;j<7;j++){
        int a=x-e[j][0],d=z-e[j][2];
        bool wall=a<0 || a>=NX || d<0 || d>=NZ;
        g[7*k+j]=wall?gp[7*k+opp[j]]:gp[7*(a*NZ+d)+j];
    }
'''+code[end:]
    # Flux requests are per unit face area. Donor budgets and transferred
    # populations are per unit cell volume, hence different on either side.
    for old,new in (
        ('plus/guard-h[j],minus/guard-h[j+1]', 'area(i,k,1)*plus/guard-h[j],area(i,k,-1)*minus/guard-h[j+1]'),
        ('double physical=physical_heat_flux','f/=area(i,k,1); b/=area(r,k,-1);\n    double physical=physical_heat_flux'),
        ('net-=side*base;', 'base*=area(i,k,side);extra*=area(i,k,side);net-=side*base;'),
        ('if(flux>=forward)flux=nextafter(forward,0.);','double debit=area(i,k,1)*flux, credit=area(r,k,-1)*flux;'),
        ('if(flux<=-back)flux=-nextafter(back,0.);',''),
        ('=forward-flux;', '=forward-debit;'),('=back+flux;', '=back+area(r,k,-1)*flux;'),
        ('positive-h[j],negative-h[j+1]', 'area(i,k,1)*positive-h[j],area(i,k,-1)*negative-h[j+1]'),
        ('clamp(request[3*i+k],-back,fwd)', 'clamp(request[3*i+k],-back/area(r,k,-1),fwd/area(i,k,1))'),
        ('=fwd-flux;', '=fmax(0.,fwd-area(i,k,1)*flux);'),
        ('predict-=.25*(r-l);','predict-=.25*(r-l); if(k==0)predict-=.5*(m[i]-q[i])*u[3*i]/radius(i);'),
    ):
        if not salted and old.startswith(('positive-h','clamp(request','=fwd-flux','predict-=')):
            continue
        if old=='=back+flux;' and salted:
            assert code.count(old)==2
            code=code.replace(old,new,1)
            code=edit(code,old,'=fmax(0.,back+area(r,k,-1)*flux);')
        else:
            code=edit(code,old,new)
    # Every transport step, including the reservoir budget, uses the same
    # face-normal speed. The collision and latent source use the MRT velocity.
    old='double v=.5*(u[3*i+k]+u[3*r+k]);'
    assert code.count(old)==2
    code=code.replace(old,'double v=face_speed(i,k);')
    if salted:
        code=edit(code,'speed=.5*(u[3*i+k]+u[3*r+k])','speed=face_speed(i,k)')
    for old in ('double un=sign*u[3*i+axis];','double un=sign*u[3*site+axis];'):
        cell='site' if 'site' in old else 'i'
        if not salted and cell=='site':continue
        code=edit(code,old,'double un=sign*face_speed('+cell+',axis);')
    if not salted:return code
    start=code.index('        double l=(m[left]-q[left])')
    end=code.index(';',code.index('if(k==0)predict',start))+1
    code=code[:start]+'''
        double anomaly=m[i]-q[i];
        double positive=right!=i ? face_speed(i,k)*.5*(anomaly+m[right]-q[right])
                                 : (k==0 ? fmax(face_speed(i,k),0.)*anomaly : 0.);
        double negative=left!=i ? face_speed(left,k)*.5*(anomaly+m[left]-q[left]) : 0.;
        predict-=.5*(area(i,k,1)*positive-area(i,k,-1)*negative);'''+code[end:]
    return code


class Meridian(kernels.Step):
    def __init__(self,c,cp):
        cartesian_module=kernels.module
        class Backend:
            def RawModule(self,code,options):
                source=specialize(code,c['nu'],bool(c['c0']),
                                  penalty_fl_cutoff=c.get('penalty_fl_cutoff'),
                                  buoyancy_fl_cutoff=c.get('buoyancy_fl_cutoff'),
                                  buoyancy_weight=c.get('buoyancy_weight','cubic'),
                                  conductive_source=c.get('conductive_source','moments'))
                self.compiled=cp.RawModule(code=source,options=options)
                return self.compiled
        build=Backend()
        try:
            kernels.module=lambda config,unused: cartesian_module(config,build)
            super().__init__(c,cp)
        finally:
            kernels.module=cartesian_module
        self.outer=build.compiled.get_function('radial_boundary')
        self.nz=c['shape'][2]
        if not c['c0']:
            self.mass=self.q=self.hp=self.t
        self.salt_net=cp.zeros(self.nz)
        self.shear_lap=build.compiled.get_function('shear_lap')
        self.shear_correct=build.compiled.get_function('shear_correct')
        self.lap=cp.empty(tuple(c['shape'])+(2,))
        self.faces=build.compiled.get_function('volume_faces')
        self.face_check=cp.empty_like(self.lap)

    def filter_post_shear(self,f):
        self.faces(((self.nz+127)//128,),(128,),(self.u,self.face_check))
        self.shear_lap(self.grid,(128,),(self.fp,self.lap))
        self.shear_correct(self.grid,(128,),(self.fp,self.lap))

    def __call__(self,s,b):
        super().__call__(s,b)
        self.outer(((self.nz+127)//128,),(128,),
                   (self.u,self.t,self.mass,self.q,self.tp,self.hp,b['f'],b['t'],b.get('h',b['t']),self.salt_net,self.err))
