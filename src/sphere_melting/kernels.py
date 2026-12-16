"""Specialize the existing FP64 kernels for closed tank faces and Guo forcing."""
import numpy as np
from config import HERE, BASE
from flow3d import DIRECTIONS, OPPOSITE, _relaxation
from repair_flow.mrt import pressure_relaxation
from repair_boundary.reservoir import Reservoir, uses_reservoir

SHARED = BASE/'xue_fig27'


def array_literal(array):
    if isinstance(array, (list,tuple)):
        return '{'+','.join(array_literal(v) for v in array)+'}'
    return str(array)


def change(source, old, new):
    if source.count(old) != 1:
        raise ValueError('Shared kernel interface changed: '+old[:70])
    return source.replace(old,new)


def module(c, cp):
    nx,ny,nz = c['shape']
    macros = dict(NX=nx, NY=ny, NZ=nz, NN=nx*ny*nz, MX=int(c['mirrors'][0]),
                  MY=int(c['mirrors'][1]), UIN=0)
    for name in ('dg','eps','dtref','tm','slope','c0','delta','kl','ks','latent'):
        macros[name.upper()] = float(c[name]).hex()
    macros.update(CPS=c['cp_s'].hex(), RHOREF=c['rho_ref'].hex(), GACC=c['gravity_lu'].hex())
    macros['PENALTY_GAMMA'] = float(c['penalty_gamma_lattice']).hex()
    header = ''.join(f'#define {k} {v}\n' for k,v in macros.items())
    reflection = [[DIRECTIONS.index(tuple(-v if mask & (1<<a) else v for a,v in enumerate(d)))
                   for d in DIRECTIONS] for mask in range(8)]
    for name, data in [('e[19][3]', DIRECTIONS),('opp[19]',OPPOSITE),('mirror_dir[8][19]',reflection)]:
        header += '__device__ __constant__ int '+name+'='+array_literal(data)+';\n'
    source = (SHARED/'fast_fgt.cu').read_text(encoding='utf8')
    before = source.index('    fmacro(f,u,uu,p);')
    after = source.index('    const double theta=', before)
    # Use the same product forcing and pressure recovery as flow3d.flow_step.
    forced = r"""
    const double gm=sum7(g), phi=gm-2., t=sum7(tall+7*k)-1.;
    phiold[k]=phi;
    temp[k]=t;
    const double fl=.5*(1.-phi), cl=C0==0.?0.:C0*sum7(hall+7*k)/(fl+DELTA);
    const double tc=36.*t-16.;
    const double water=1000.*(1.-(tc+288.9414)*(tc-3.9863)*(tc-3.9863)/(508929.2*(tc+68.12963)));
    const double apparent=(-.00324112223655149*cl+.0636354335906616)*exp(1.e-6*(3317.34854426537+tc)*(3317.34854426537+tc))
            /(cl+1.01371399467365+.0145951015210159*tc);
    const double rho=1./((1.-cl)/water+cl/apparent);
    const double buoyancy=GACC*fl*fl*fl*(rho/RHOREF-1.);
    const double gamma=phi>0. ? PENALTY_GAMMA : 0.;
    fmacro(f,u,uu,p);
    const double prev_uu=uu;
    const double denom=1.+.5*gamma;
    u[0]/=denom;
    u[1]/=denom;
    u[2]=(u[2]+.5*buoyancy)/denom;
    const double fx=-gamma*u[0], fy=-gamma*u[1], fz=buoyancy-gamma*u[2];
    uu=u[0]*u[0]+u[1]*u[1]+u[2]*u[2];
    p-=.25*(uu-prev_uu);
    double forcing[19];
    for(int d=0;d<3;d++) uall[3*k+d]=u[d];
    for(int i=0;i<19;i++){
        const double kinetic=feq(i,u,uu,0.);
        const double projection=(e[i][0]-u[0])*fx+(e[i][1]-u[1])*fy+(e[i][2]-u[2])*fz;
        forcing[i]=3.*projection*(w19(i)+kinetic);
        drive[i]=feq(i,u,uu,p)-f[i]-.5*forcing[i];
    }
"""
    relax = pressure_relaxation(c['nu']) if c.get('flow_mrt') in ('weighted-shear','filtered-shear') else _relaxation(c['nu'])
    for j in range(19):
        terms = [f'({relax[i,j].hex()})*drive[{i}]' for i in range(19) if relax[i,j]]
        forced += f'fp[{j}]=f[{j}]+forcing[{j}]+'+'+'.join(terms)+';\n'
    source = source[:before]+forced+source[after:]
    source += (HERE/'tank.cu').read_text(encoding='utf8')
    if c.get('flow_mrt')=='filtered-shear':
        source += (HERE/'repair_flow/stress_filter.cu').read_text(encoding='utf8')
    if c.get('thermal_transport')=='limited':
        open_axes={'lateral-reservoir':2,'reservoir':3}.get(c.get('boundary'),0)
        header+=f'#define HEAT_OPEN_AXES {open_axes}\n'
        key='    #pragma unroll\n    for(int i=0;i<7;++i) if(!(post[i]>input_floor && isfinite(post[i])))'
        source=change(source,key,(HERE/'repair_thermal'/'source.cuh').read_text(encoding='utf8')+'\n'+key)
        source += (HERE/'repair_thermal'/'heat.cu').read_text(encoding='utf8')
    if c['c0']:
        salt = (SHARED/'fast_salt_rect.cu').read_text(encoding='utf8')
        # The face update already transmits the prescribed salt flux. A second
        # reflection here changes its odd moment even for a uniform moving state.
        salt = change(salt, '    double fs=clamp(.5*(1.+phi[i]),0.,1.);\n'
                      '    for(int j=0;j<7;j++)post[7*i+j]=(1.-fs)*out[j]+fs*h[7*i+opposite(j)];',
                      '    for(int j=0;j<7;j++)post[7*i+j]=out[j];')
        salt = change(salt,'return axis==0?i:i-dir*(extent-1)*stride;', 'return i;')
        header += '#define SALT_REF '+float(c.get('salt_transport_reference',0.)).hex()+'\n'
        # A normal momentum flux is odd in the mirror ghost. Scalar values are even.
        salt = change(salt,'predict-=.25*(m[right]*u[3*right+k]-m[left]*u[3*left+k]);', '''
        double l=(m[left]-SALT_REF)*u[3*left+k], r=(m[right]-SALT_REF)*u[3*right+k];
        if(left==i && ((k==0 && MX) || (k==1 && MY))) l=-l;
        if(right==i && k==2) r=-r;
        predict-=.25*(r-l);''')
        # div(u S_ref)=0 in the target incompressible PDE. Transporting the anomaly
        # prevents pressure-population divergence from advecting a uniform salt bath.
        # S_ref is global, including in the diffuse interface. Internal face transfers
        # remain antisymmetric, with their original diffusion and donor-availability bound.
        salt=change(salt,'(m[i]+m[r]+pred[i]+pred[r])','((m[i]-SALT_REF)+(m[r]-SALT_REF)+pred[i]+pred[r])')
        salt=change(salt,'ladv=speed*m[i],radv=speed*m[r]','ladv=speed*(m[i]-SALT_REF),radv=speed*(m[r]-SALT_REF)')
        if c.get('salt_advection') in ('balanced-anomaly','capacity-anomaly'):
            # Match the odd collision moment to transported anomaly in the bulk.
            # In salt-poor cells constrain only this equilibrium velocity to the
            # original admissible drift range. The physical face target is intact.
            salt=change(salt,'v[k]=u[3*i+k]+drift[k];',
                        'v[k]=(m[i]>0.?fmax(-1.,1.-SALT_REF/m[i]):0.)*u[3*i+k]+drift[k];')
        else:
            salt=change(salt,'req=clamp(fwd-back,lower,upper)','req=clamp((fwd-back)-speed*SALT_REF,lower,upper)')
        salt = change(salt,'k==0 && i<NY*NZ','nb(i,k,-1)==i')
        salt = change(salt,'k==0 && i>=(NX-1)*NY*NZ','nb(i,k,1)==i')
        if c.get('salt_advection')=='capacity-anomaly':
            from repair_flow.capacity_reference import capacity_flux_source
            salt=capacity_flux_source(salt)
            # Preserve the kinetic face request before funding either endpoint.
            salt=change(salt,'void saltfaces(', 'void saltrequests(')
            salt=change(salt,'    dest[7*i]=post[7*i];', '')
            salt=change(salt,'''        if(nb(i,k,-1)==i)dest[7*i+j]=post[7*i+j+1];
        if(nb(i,k,1)==i){dest[7*i+j+1]=post[7*i+j];continue;}
        int r=nb(i,k,1);''','''        int r=nb(i,k,1);
        if(r==i){dest[3*i+k]=0.;continue;}''')
            salt=change(salt,'''        double flux=clamp(req,-back,fwd);
        dest[7*i+j+1]=fwd-flux;dest[7*r+j]=back+flux;''',
                        '        dest[3*i+k]=req;')
            open_axes={'lateral-reservoir':2,'reservoir':3}.get(c.get('boundary'),0)
            header+=f'#define SALT_OPEN_AXES {open_axes}\n'
        source += salt[:salt.index('extern "C" __global__ void saltbounds')]
        if c.get('salt_advection')=='capacity-anomaly':
            source += (HERE/'pair_fund.cu').read_text(encoding='utf8')
    return cp.RawModule(code=header+source, options=('--std=c++17','--fmad=false'))


class Step:
    def __init__(self,c,cp):
        shape=tuple(c['shape'])
        mod=module(c,cp)
        self.kernels=[mod.get_function(name) for name in (
            ['collide_fg','tank_stream_fg','collide_t','tank_stream_t']+
            (['inventory','saltcoll','saltfaces'] if c['c0'] else []))]
        self.grid=((int(np.prod(shape))+127)//128,)
        def buf(n=0):
            return cp.empty(shape+((n,) if n else ()), dtype=cp.float64)
        self.fp,self.gp,self.tp=buf(19),buf(7),buf(7)
        self.u,self.grad=buf(3),buf(3)
        self.old,self.new,self.t=buf(),buf(),buf()
        self.err=cp.zeros(1,dtype=cp.int32)
        self.stress_filter=None
        if c.get('flow_mrt')=='filtered-shear':
            self.stress_filter=[mod.get_function(n) for n in ('old_stress','stress_lap','correct_stress')]
            self.stress,self.lap_stress=buf(5),buf(5)
            self.post_shear_factor=np.float64(1.-1./(.5+3.*c['nu']))
        self.thermal_faces=None
        if c.get('thermal_transport')=='limited':
            self.thermal_faces=[mod.get_function(n) for n in ('thermal_budget','thermal_limited_stream')]
            self.ratio_t=buf(2)
            self.heat_kinetic=buf(3)
            self.heat_kinetic_kernel=mod.get_function('reconstruct_heat_faces')
            self.heat_fund_kernel=mod.get_function('fund_heat_pairs')
        self.boundary=None
        if uses_reservoir(c):
            boundary_type=Reservoir
            if c['c0'] and c.get('salt_advection')=='capacity-anomaly':
                from repair_flow.capacity_reference import CapacityReservoir
                boundary_type=CapacityReservoir
            self.boundary=boundary_type(c,cp)
        if c['c0']:
            self.q,self.mass,self.pred,self.hp=buf(),buf(),buf(),buf(7)
            self.dl,self.delta=np.float64(c['dl']),np.float64(c['delta'])
            self.salt_requests=None
            if c.get('salt_advection')=='capacity-anomaly':
                # All uses of the frozen heat flux precede the H collision and fluxes.
                self.salt_requests=self.heat_kinetic if self.thermal_faces is not None else buf(3)
                self.salt_request_kernel=mod.get_function('saltrequests')
                self.salt_fund_kernel=mod.get_function('fund_salt_pairs')

    def stream_heat(self,dest):
        origin,nx=(self.boundary.slab[:2] if self.boundary is not None
                   else (np.int32(0),np.int32(self.t.shape[0])))
        self.heat_kinetic_kernel(self.grid,(128,),(self.t,self.u,self.heat_kinetic))
        self.heat_fund_kernel(self.grid,(128,),(self.tp,self.t,self.new,self.u,origin,nx))
        args=(self.tp,self.t,self.new,self.u,self.heat_kinetic,self.ratio_t)
        self.thermal_faces[0](self.grid,(128,),args)
        self.thermal_faces[1](self.grid,(128,),args+(dest,))

    def stream_salt(self,dest):
        if self.salt_requests is None:
            self.kernels[6](self.grid,(128,),(self.hp,self.u,self.q,self.mass,self.pred,dest,self.dl))
            return
        origin,nx=(self.boundary.slab[:2] if self.boundary is not None
                   else (np.int32(0),np.int32(self.mass.shape[0])))
        self.salt_request_kernel(self.grid,(128,),
                                 (self.hp,self.u,self.q,self.mass,self.pred,self.salt_requests,self.dl))
        self.salt_fund_kernel(self.grid,(128,),(self.hp,self.salt_requests,self.u,self.mass,self.q,origin,nx))
        self.kernels[6](self.grid,(128,),(self.hp,self.salt_requests,dest))

    def filter_post_shear(self,f):
        if self.stress_filter is not None:
            self.stress_filter[0](self.grid,(128,),(f,self.u,self.stress,self.post_shear_factor))
            self.stress_filter[1](self.grid,(128,),(self.stress,self.lap_stress))
            self.stress_filter[2](self.grid,(128,),(self.lap_stress,self.fp))

    def __call__(self,s,b):
        def launch(index,*args):
            self.kernels[index](self.grid,(128,),args)
        launch(0,s['f'],s['g'],s['t'],s.get('h',s['g']),self.fp,self.gp,self.u,self.old,self.t,self.err)
        self.filter_post_shear(s['f'])
        launch(1,self.fp,self.gp,self.old,b['f'],b['g'],self.new,self.grad)
        launch(2,s['t'],self.t,self.u,self.old,self.new,self.grad,self.tp,self.err)
        if self.thermal_faces is None:
            launch(3,self.tp,b['t'])
        else:
            self.stream_heat(b['t'])
        if 'h' in s:
            launch(4,s['h'],self.new,self.mass,self.q,self.delta,self.err)
            launch(5,s['h'],self.new,self.grad,self.u,self.mass,self.q,self.pred,self.hp,self.dl,self.err)
            self.stream_salt(b['h'])
        if self.boundary is not None:
            self.boundary(self,b)
