"""Independent GPU exterior/moment audits; no simulation or source mutation."""
from pathlib import Path
import sys,os,json,hashlib,ast
import numpy as np
D=Path(__file__).resolve().parent;c=json.loads((D/'CASE.json').read_text());shape=(c['nx'],c['ny'])
os.environ.update(ABLATION_COLLISION='mrt',VALIDATION_COLLISION_SCOPE='all',MR_DT='1',MR_RATIO='1')
sys.argv=['baseline_solver.py','--case','melting','--out',str(D/'audit_unused'),'--nx',str(shape[0]),'--ny',str(shape[1]),'--geometry','full','--radius-cells','4','--steps','1']
import baseline_solver as m
import thermal_entropy as te
import thermal_faces as ta
import flow_faces as ba
import penalty_flow as penalty_mod
wp=m.wp;assert wp.get_device().is_cuda
@wp.kernel
def compare_advection(t:wp.array2d(dtype=wp.float64),u:wp.array3d(dtype=wp.float64),old:wp.array2d(dtype=wp.float64),new:wp.array2d(dtype=wp.float64),nx:int,ny:int):
    i,j=wp.tid();old[i,j]=te._fp64_advection(t,u,i,j,nx,ny,0);new[i,j]=ta.advection(t,u,i,j,nx,ny,0)
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
rng=np.random.default_rng(20261008);nx,ny=shape;codes=wp.zeros(3,dtype=wp.int32);checks={};details={}
def check(name,actual,expected,tol=5e-14):
    diff=float(abs(actual-expected).max());checks[name]=bool(np.isfinite(actual).all() and diff<=tol);details[name]=dict(Linf=diff,tolerance=tol)
weights=np.array([4/9]+[1/9]*4+[1/36]*4);ei=np.array([[0,0],[1,0],[0,1],[-1,0],[0,-1],[1,1],[-1,1],[-1,-1],[1,-1]],dtype=int)
inv=np.array([0,3,4,1,2,7,8,5,6]);ry=np.array([0,1,4,3,2,8,7,6,5])
src=rng.uniform(.1,.2,(nx,ny,9));fs=rng.uniform(0,1,shape);a=wp.array(src,dtype=wp.float64);b=wp.zeros((nx,ny,9),dtype=wp.float64);solid=wp.array(fs,dtype=wp.float64)
wp.launch(ba.stream_f,shape,[solid,a,b]);expected=np.zeros_like(src)
for i in range(nx):
    for j in range(ny):
        for q,(ex,ey) in enumerate(ei):
            ip=(i+ex)%nx;jp=j+ey
            if jp<0 or jp>=ny:expected[i,j,inv[q]]=src[i,j,q]
            else:
                expected[ip,jp,q]=src[i,j,q]
check('F_periodic_no_slip_no_internal_reflection',b.numpy(),expected)
phase=wp.full(shape,-1.,dtype=wp.float64);temp=rng.uniform(-.3,.3,shape);tempGPU=wp.array(temp,dtype=wp.float64);background=rng.uniform(-.2,.2,shape);bg=wp.array(background,dtype=wp.float64)
pop=rng.uniform(-.001,.001,(nx,ny,9));a.assign(pop);ledger=wp.zeros((nx,ny,5),dtype=wp.float64)
wp.launch(ba.stream_t,shape,[a,b,nx,ny,0,1,wp.float64(.5),ledger,codes,tempGPU,phase,bg]);expected=np.zeros_like(pop);flux=np.zeros(shape)
for i in range(nx):
    for j in range(ny):
        for q,(ex,ey) in enumerate(ei):
            ip=(i+ex)%nx;jj=j+ey;rr=q;v=pop[i,j,q]
            if jj<0 or jj>=ny:
                rr=ry[q];target=.5 if jj<0 else -.5;dv=12*weights[q]*float(m.kL)*(target-temp[i,j]);v+=dv;flux[i,j]+=dv
            jp=min(max(jj,0),ny-1);expected[ip,jp,rr]=v+weights[q]*(background[i,j]-background[ip,jp])
check('T_periodic_stream_background_wall',b.numpy(),expected);check('T_halfcell_flux_ledger',ledger.numpy()[:,:,3],flux)
salt=rng.uniform(.8,1.2,shape);s=wp.array(salt,dtype=wp.float64);a.assign(weights[None,None,:]*salt[:,:,None]);sl=wp.zeros(shape,dtype=wp.float64)
wp.launch(ba.stream_h,shape,[a,b,s,sl,codes,wp.float64(1.5),wp.float64(.5)]);pop=a.numpy();expected=np.zeros_like(pop);flux=np.zeros(shape)
for i in range(nx):
    for j in range(ny):
        for q,(ex,ey) in enumerate(ei):
            ip=(i+ex)%nx;jj=j+ey;rr=q;v=pop[i,j,q]
            if jj<0 or jj>=ny:
                rr=ry[q];dv=12*weights[q]*float(m.DL)*((1.5 if jj<0 else .5)-salt[i,j]);v+=dv;flux[i,j]+=dv
            expected[ip,min(max(jj,0),ny-1),rr]=v
check('H_periodic_wall_flux',b.numpy(),expected);check('H_halfcell_ledger',sl.numpy(),flux)
u=wp.array(rng.uniform(-.001,.001,(nx,ny,2)),dtype=wp.float64);old=wp.zeros(shape,dtype=wp.float64);new=wp.zeros(shape,dtype=wp.float64)
wp.launch(compare_advection,shape,[tempGPU,u,old,new,nx,ny]);check('MUSCL_body_interior_identical',new.numpy()[2:-2,2:-2],old.numpy()[2:-2,2:-2],0.)
og=wp.zeros((nx,ny,2),dtype=wp.float64);ng=wp.zeros((nx,ny,2),dtype=wp.float64)
wp.launch(te.gradient,shape,[tempGPU,og,nx,ny,0]);wp.launch(ta.gradient,shape,[tempGPU,ng,nx,ny,0]);check('T_gradient_interior_identical',ng.numpy()[1:-1,1:-1],og.numpy()[1:-1,1:-1],0.)
P=rng.uniform(-.001,.001,shape);BF=rng.uniform(-1e-6,1e-6,(nx,ny,2));pg=wp.array(P,dtype=wp.float64);bf=wp.array(BF,dtype=wp.float64)
wp.launch(ba.initialize_f,shape,[pg,bf,m.f]);wp.launch(m.macroF_kernel,shape,[m.space,m.f,m.rho,bf,m.u,m.pressureF])
check('Guo_initial_macroscopic_velocity_zero',m.u.numpy(),np.zeros((nx,ny,2)));check('Pressure_moment_initialization',m.pressureF.numpy(),P)
check('Carrier_density_constant',m.rho.numpy(),np.ones(shape))
# Actual GPU no-weight force check across solid, mush and liquid.
phi_np=rng.uniform(-1,1,shape);phase.assign(phi_np);m.UC.zero_()
wp.launch(m.update_double_buoyancy,shape,[phase,tempGPU,m.UC,m.BF,m.thermal_buoyancy,m.solutal_buoyancy])
expected_bt=float(m._fp64_AY)*(-float(m._fp64_BETA_T)*float(m._fp64_T_SCALE)*(temp-float(m._fp64_Tm)))
total=float(m._fp64_Ceq)*.5*(1+float(m._fp64_k0)-(1-float(m._fp64_k0))*phi_np)
expected_bc=float(m._fp64_AY)*float(m._fp64_BETA_C)*(total-float(m._fp64_Ceq))
check('unweighted_thermal_force_all_phases',m.thermal_buoyancy.numpy(),expected_bt)
check('unweighted_solutal_formula',m.solutal_buoyancy.numpy(),expected_bc)
check('unweighted_total_force',m.BF.numpy()[:,:,1],expected_bt+expected_bc)
# Independent Guo momentum/reference test at liquid/mush/solid drag.
phi_np=np.tile(np.linspace(-1.,1.,ny),(nx,1));phase.assign(phi_np)
raw=rng.uniform(-1e-6,1e-6,(nx,ny,2));bf.assign(raw)
pop=rng.uniform(.02,.2,(nx,ny,9));m.f.assign(pop)
force_total=wp.zeros((nx,ny,2),dtype=wp.float64);gamma0=float(c['penalty_gamma_lattice'])
wp.launch(penalty_mod.macro_penalty,shape,[m.space,m.f,phase,bf,force_total,m.rho,m.u,m.pressureF,wp.float64(gamma0)])
moment=np.einsum('ijq,qd->ijd',pop,ei);gamma=gamma0*(1+phi_np)/2
expected_u=(moment+.5*raw)/(1+.5*gamma[:,:,None])
expected_force=raw-gamma[:,:,None]*expected_u
check('penalty_implicit_half_force_velocity',m.u.numpy(),expected_u)
check('penalty_total_force',force_total.numpy(),expected_force)
check('Guo_half_force_identity',m.u.numpy(),moment+.5*force_total.numpy())
wp.launch(m.mrtF_kernel,shape,[m.space,m.rho,m.u,force_total,m.f,m.pressureF])
newpop=m.f.numpy();check('MRT_pressure_carrier_reset',newpop.sum(2),np.ones(shape),2e-13)
check('MRT_penalty_momentum',np.einsum('ijq,qd->ijd',newpop,ei),moment+expected_force,2e-13)
# Uniform-flow trapezoidal decay for u_t=-a*u: measured physical velocity after collision.
expected_after=(1-.5*gamma[:,:,None])*expected_u/(1+.5*gamma[:,:,None])
wp.launch(penalty_mod.macro_penalty,shape,[m.space,m.f,phase,bf,force_total,m.rho,m.u,m.pressureF,wp.float64(gamma0)])
# Includes the identical external force in the recurrence.
expected_after+=raw/(1+.5*gamma[:,:,None])
check('uniform_drag_one_step_reference',m.u.numpy(),expected_after,2e-13)
checks['frozen_bulk_bytes']=all(sha(D/n)==h for n,h in c['source_hashes'].items());checks['clocks_one']=[m.nF,m.nG,m.nT,m.nH]==[1.,1.,1.,1.]
checks['FP64_GPU_arrays']=all(v.dtype!=wp.float32 for v in [a,b,solid,phase,tempGPU,bg,ledger,s,sl,u,old,new,og,ng,pg,bf])
receipt=dict(passed=all(checks.values()),checks=checks,details=details,error_codes=codes.numpy().tolist(),scope='stream routes, halfcell wall-flux ledger, Guo initialization and unchanged interior MUSCL/gradient; not coupled stability',case=c['id'],body_source_hashes=c['source_hashes'],harness_hashes={n:sha(D/n) for n in c['harness_hashes']})
(D/'INTERFACE_UNIT_GATE.json').write_text(json.dumps(receipt,indent=2,allow_nan=False));print(json.dumps(receipt),flush=True)
raise SystemExit(0 if receipt['passed'] else 2)
