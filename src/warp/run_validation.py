"""Current, byte-preserved FP64 G/T/H; official Stefan benchmark adapters."""
from pathlib import Path
import os,sys,json,time,hashlib,argparse,math
import numpy as np

p=argparse.ArgumentParser();p.add_argument('--tag',default='full');p.add_argument('--steps',type=int);p.add_argument('--probe',type=int,default=10000);a=p.parse_args()
D=Path(__file__).resolve().parent;ROOT=D.parents[1]
case=json.loads((D/'CASE.json').read_text());OUT=D/a.tag;OUT.mkdir(exist_ok=False)
NX=case['nx'];NY=case['ny'];shape=(NX,NY);SAL=case['salinity'];DIM=case['dimension']
dt=case['dt'];dx=case['dx'];steps=a.steps or case['steps'];t0=case['initial_analytic_time_s']
sys.path.insert(0,str(ROOT))
from freezing_initial_data import Reference
os.environ['RELBM_T_STAGE']='B'
os.environ['RELBM_T_STAGE']='B'
os.environ.update(ABLATION_COLLISION='mrt',VALIDATION_COLLISION_SCOPE='all',MR_DT='1',MR_RATIO='1')
sys.argv=['baseline_solver.py','--case','melting','--out',str(OUT/'unused'),'--nx',str(NX),'--ny',str(NY),'--geometry','full','--radius-cells','4','--steps','1']
import baseline_solver as m
assert abs(float(m.DS)/float(m.DL)-1e-4)<1e-12, "Fixed H input DS/DL must be 1e-4"
import g_entropy as gnew
import thermal_entropy as te
import local_gradients as lg
import jfm_h_mean as jh
m.Grad_psi_new=m.wp.zeros_like(m.Grad_psi)
from diagnostics import thermal_diagnostics
import h_off_interface as hoff
import boundary_adapters as ba
wp=m.wp
assert wp.get_device().is_cuda
from at_relaxation_candidate import scale_at_request
from at_benchmark_boundary import antitrap_xclosed_yperiodic
at_request=wp.zeros_like(m.Jat)
assert [m.nF,m.nG,m.nT,m.nH]==[1.,1.,1.,1.]
sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
assert all(sha(D/f)==h for f,h in case['source_hashes'].items())
te.stream=ba.thermal_stream_faces
prepare=m.jfm_hybrid_prepare if SAL else hoff.jfm_hybrid_prepare_h_off
increments=m.hybrid_phase_increments if SAL else hoff.hybrid_phase_increments_h_off
ref=Reference(case);x=(np.arange(NX)+.5)*dx;y=(np.arange(NY)+.5)*dx
T0,C0,cl0=ref.profiles(x,t0,y,initial=True)
def expand(v):
    z=np.asarray(v,dtype=np.float64)
    return np.broadcast_to(z[:,None],shape).copy() if z.ndim==1 else z.copy()
grad=np.zeros((NX,NY,2),dtype=np.float64)
if DIM==1:
    sign=1. if case['kind'] in ['melting','dd_melting'] else -1.
    phi=expand(sign*np.tanh((x-case['initial_interface'])/(2*dx)))
    grad[:,:,0]=sign*(1-phi*phi)/2
else:
    r=np.hypot(x[:,None]-.5,y[None,:]-.5)
    phi=-np.tanh((r-.1)/(2*dx))
    grad[:,:,0]=-(1-phi*phi)/2*(x[:,None]-.5)/np.maximum(r,1e-30)
    grad[:,:,1]=-(1-phi*phi)/2*(y[None,:]-.5)/np.maximum(r,1e-30)
cl=expand(cl0) if SAL else np.zeros(shape)
if SAL:
    # The similarity liquid profile must not be extrapolated through the solid.
    cl=np.where(phi>=0,float(ref.coeff['Ci'])*.03,cl)
    assert np.isfinite(cl).all() and cl.min()>=0
uc=(cl/.03-1)/(1-float(m.k0))
S=m.MultirateStepper('immediate');S.initialize();S.error.zero_();S.previous.zero_();S.midpoint.zero_()
for n in ['space','u','v','Jat','pendingTempSource','pendingUCSource','dPsiSource','hc','HC','BF']:
    getattr(m,n).zero_()
m.psi.assign(phi);m.psi0.assign(phi);m.fs.assign((1+phi)*.5);m.fl.assign((1-phi)*.5)
m.UC.assign(uc);m.Temp.assign(expand(T0))
initial_grad=wp.array(grad,dtype=wp.float64)
wp.launch(gnew.reset_g_ce,shape,[m.psi,m.g,m.v,m.tauG_field,m.as_field,m.Grad_psi,initial_grad])
wp.launch(lg.phase_gradient,shape,[m.g,m.psi,m.tauG_field,m.Grad_psi_new,S.error])
thermal=te.Temperature(expand(T0),NX,NY,False,case['left_fixed']+2*case['right_fixed'],case['wall_temperature_C'])
m.gammaT_field=thermal.gamma;m.alphaT_field=thermal.alpha
thermal.recover(m.Temp,m.Grad_Temp,S.error)
if SAL:
    wp.launch(jh.af_initialize,shape,[m.psi,m.UC,m.hc,S.error])
    wp.launch(jh.af_macro,shape,[m.hc,m.psi,m.UC,m.FU,S.error])
    wp.launch(m.hc_gradient,shape,[m.UC,m.Grad_UC])
clock=wp.zeros(1,dtype=wp.int32);first=wp.full(1,steps+1,dtype=wp.int32)
gpu_arrays={n:str(v.dtype) for n,v in vars(m).items() if isinstance(v,wp.array)}
assert not any('float32' in t or t=='float' for t in gpu_arrays.values())
manifest=dict(case=case,tag=a.tag,requested_steps=steps,probe=a.probe,cwd=str(D),pid=os.getpid(),
    current_bulk_hashes={f:sha(D/f) for f in case['source_hashes']},
    harness_hashes={f:sha(D/f) for f in ['run_validation.py','boundary_adapters.py']},
    physical_parameters_sha256=sha(D/'PHYSICAL_PARAMETERS.json'),gpu_arrays=gpu_arrays,
    floating_precision='FP64',clocks=[m.nF,m.nG,m.nT,m.nH],flow='prescribed zero',
    time_units='dimensionless AFiD standard, not physical salt-water seconds',
    initial_temperature_recovery_Linf=float(abs(m.Temp.numpy()-expand(T0)).max()),
    H_solid_initialization='finite k solid Cl equals analytical interface Cl; current capacity operator retained' if SAL else 'inactive')

def sanitize(v,paths=None,path=''):
    if paths is None:paths=[]
    if isinstance(v,(float,np.floating)) and not math.isfinite(v):paths.append(path);return None
    if isinstance(v,dict):return {k:sanitize(z,paths,path+'/'+k) for k,z in v.items()}
    if isinstance(v,(list,tuple)):return [sanitize(z,paths,path+'/'+str(i)) for i,z in enumerate(v)]
    return v.item() if isinstance(v,np.generic) else v
def write(name,v):
    paths=[];vv=sanitize(v,paths)
    if isinstance(vv,dict):vv['nonfinite_diagnostic_paths']=paths
    tmp=OUT/(name+'.tmp');tmp.write_text(json.dumps(vv,indent=2,allow_nan=False));tmp.replace(OUT/name)
manifest.update(actual_G='g_entropy.collide_g_liquidus',actual_T='thermal_entropy.collide',actual_H='jfm_h_mean.hc_collide_local' if SAL else 'inactive',H_candidate=case['H_candidate'],effective_H_hashes={n:sha(D/n) for n in case['candidate_hook_hashes']},T_stage=thermal.scheme)
assert thermal.scheme=='B'
assert all(sha(D/n)==h for n,h in case['candidate_hook_hashes'].items())
write('manifest.json',manifest)
def front(pp):
    if DIM==2:
        z=float(np.mean((1+pp)*.5));return math.sqrt(z/np.pi) if z>=0 else None
    v=pp.mean(1);q=np.flatnonzero(v[:-1]*v[1:]<0)
    if len(q)!=1:return None
    i=q[0];return float(x[i]-v[i]*dx/(v[i+1]-v[i]))
initial_salt=float(m.hc.numpy().sum()*.03)
initial_Tsum=float(expand(T0).sum());initial_energy=float(np.sum(expand(T0)-case['S']*(1+phi)*.5))
def snapshot(done):
    pp=m.psi.numpy();tt=m.Temp.numpy();pop=m.hc.numpy();cc=pop.sum(2)*.03
    capacity=(1-pp)*.5+1e-6
    with np.errstate(all='ignore'):cl=cc/capacity if SAL else np.zeros_like(cc)
    ledger=thermal.ledger.numpy();gp=m.g.numpy();tp=thermal.positive_population_numpy()
    finite=bool(all(np.isfinite(z).all() for z in [pp,tt,pop,gp,tp,ledger]))
    at,ac,acl=ref.profiles(x,t0+done*dt,y);at=expand(at);acl=expand(acl)
    codes=S.error.numpy().tolist();ff=int(first.numpy()[0]);ff=ff if ff<=done else None
    tres=float((tt.sum()-initial_Tsum-ledger[:,:,:4].sum())/(NX*NY))
    salt=float((cc.sum()-initial_salt)/initial_salt) if SAL else None
    energy=float((np.sum(tt-case['S']*(1+pp)*.5)-initial_energy-ledger[:,:,3].sum())/(NX*NY))
    liq=pp<-.99
    d=dict(step=done,elapsed=done*dt,time=t0+done*dt,interface=front(pp),analytic_interface=None,
        temperature_L2=float(np.sqrt(np.mean((tt-at)**2))) if np.isfinite(at).all() and finite else None,
        liquid_salt_analytic_relative_RMS=float(np.sqrt(np.mean((cl[liq]-acl[liq])**2))/.03) if SAL and liq.any() and finite else None,
        salt_relative_residual=salt,T_distribution_ledger_mean=tres,enthalpy_balance_residual_per_cell=energy,
        T_min=float(tt.min()),T_max=float(tt.max()),phi_min=float(pp.min()),phi_max=float(pp.max()),
        G_min=float(gp.min()),T_positive_population_min=float(tp.min()),H_min=float(pop.min()) if SAL else None,
        T_entropy_count_min=int(thermal.extrema.numpy()[:,:,6].min()),alphaG_min=float(m.alphaG_field.numpy().min()),alphaT_min=float(thermal.alpha.numpy().min()),
        error_codes=codes,first_fault=ff,finite=finite)
    if SAL:d['H_diagnostics_ranges']={str(i):[float(z.min()),float(z.max())] for i,z in enumerate(m.hc_diagnostics.numpy().transpose(2,0,1))}
    if DIM==2:d.update(symmetry_transpose_Linf=float(abs(pp-pp.T).max()),symmetry_reflection_Linf=float(abs(pp-pp[::-1]).max()))
    if thermal is not None:d["T_transport_diagnostics"]=thermal_diagnostics(thermal)
    d['healthy']=bool(finite and ff is None and not any(codes) and d['T_entropy_count_min']==done and d['phi_min']>=-1.1 and d['phi_max']<=1.1
        and d['G_min']>=0 and d['T_positive_population_min']>0 and (not SAL or d['H_min']>=0)
        and abs(tres)<=1e-10 and (not SAL or abs(salt)<=1e-8))
    fields=dict(phase_gradient_new=m.Grad_psi_new.numpy(),temperature_gradient=m.Grad_Temp.numpy(),alphaG=m.alphaG_field.numpy(),gammaG=m.gammaG_field.numpy(),alphaT=thermal.alpha.numpy(),gammaT=thermal.gamma.numpy(),x=x,y=y,phi=pp,T=tt,Ctotal=cc,Cl=cl,analytic_T=at,analytic_Cl=acl,Jat=m.Jat.numpy(),AT_request=at_request.numpy(),tauH=m.tauH_field.numpy(),H_diagnostics=m.hc_diagnostics.numpy())
    # Raw NaN is preserved; serialization sanitation affects JSON diagnostics only.
    if not d['healthy']:np.savez_compressed(OUT/'failure.npz',**fields);restart(done)
    np.savez_compressed(OUT/f'snapshot_{done:09d}.npz',**fields)
    return d
def restart(done):
    data={n:v.numpy() for n,v in vars(m).items() if isinstance(v,wp.array)}
    data.update({f'thermal_{n}':v.numpy() for n,v in vars(thermal).items() if isinstance(v,wp.array)})
    data.update(previous=S.previous.numpy(),midpoint=S.midpoint.numpy(),error=S.error.numpy(),clock=clock.numpy(),first=first.numpy(),step=done)
    data.update(thermal_storage_schema=np.array("direct-p-v2"), thermal_scheme=np.array(thermal.scheme if thermal else "inactive"), thermal_sigma=np.array(1.,dtype=np.float64))
    np.savez_compressed(OUT/f'restart_{done:09d}.npz',**data)
host_step=0
def advance():
    global host_step
    host_step+=1;wp.launch(ba.tick,1,[clock])
    wp.launch(prepare,shape,[m.g,m.psi,m.UC,m.Temp,m.Grad_psi,m.Grad_UC,m.Grad_Temp,m.v,m.as_field,m.tauG_field,m.tauT_field,m.tauH_field,m.FU,m.exactFUCorrection_field,S.previous,S.midpoint,1 if host_step==1 else 2,1,S.error])
    wp.launch(gnew.collide_g_liquidus,shape,[m.psi,m.UC,m.Temp,m.g,m.G,m.tauG_field,m.gammaG_field,m.alphaG_field,m.sourceOKG_field,m.eqMinG_field,m.eqPositiveG_field,m.postCollisionMinG_field,S.diag,S.error])
    wp.launch(ba.stream_G,shape,[m.g,m.G,NX,NY]);m.g,m.G=m.G,m.g
    wp.launch(m.jfm_finish_phase,shape,[m.g,S.midpoint,m.psi,m.psi0,m.UC,m.Grad_psi,m.fs,m.fl,m.dPsiSource,m.Jat,m.sourceOKG_field,S.diag,S.error])
    wp.launch(increments,shape,[m.psi,m.UC,m.dPsiSource,m.Jat[0],m.Jat[1],m.pendingTempSource,m.pendingUCSource,S.error])
    wp.launch(lg.phase_gradient,shape,[m.g,m.psi,m.tauG_field,m.Grad_psi_new,S.error])
    thermal.step(m.u,m.psi,m.psi0,m.Temp,m.Grad_Temp,S.error);m.pendingTempSource.zero_()
    if SAL:
        wp.launch(jh.hc_collide_local,shape,[m.hc,m.psi,m.u,m.Grad_psi_new,m.tauH_field,m.gammaH_field,m.alphaH_field,m.hc_diagnostics,S.error])
        m.Jat.zero_() # Current JFM H has no AT
        wp.launch(ba.stream_H,shape,[m.hc,m.HC,NX,NY]);m.hc,m.HC=m.HC,m.hc
    thermal.recover(m.Temp,m.Grad_Temp,S.error)
    if SAL:
        wp.launch(jh.af_macro,shape,[m.hc,m.psi,m.UC,m.FU,S.error]);wp.launch(m.hc_gradient,shape,[m.UC,m.Grad_UC])
    wp.launch(ba.health,shape,[m.psi,m.Temp,m.hc,clock,S.error,first])
start=time.time();done=0;history=[snapshot(0)];write('progress.json',history[-1])
while history[-1]['healthy'] and done<steps:
    target=min(steps,done+(32 if a.tag=='preflight' else a.probe))
    while done<target:
        try:advance();done+=1
        except Exception:
            import traceback
            write('EXECUTION_ERROR.json',dict(step=done,attempted_step=host_step,traceback=traceback.format_exc()))
            break
        if S.error.numpy().any():break
    wp.synchronize();history.append(snapshot(done));write('progress.json',history[-1])
    print(json.dumps(sanitize(dict(step=done,healthy=history[-1]['healthy'],wall=time.time()-start))),flush=True)
    if (OUT/'EXECUTION_ERROR.json').exists():history[-1]['healthy']=False;break
completed=bool(done==steps and history[-1]['healthy'])
result=dict(status='completed' if completed else 'failed',completed=completed,full_duration=steps==case['steps'],
    requested_steps=steps,completed_steps=done,final=history[-1],history=history,wall_seconds=time.time()-start,
    manifest=manifest,case=case,first_failure=None if completed else history[-1],automatic_retry=False)
restart(done)
write('result.json',result)
raise SystemExit(0 if completed else 2)
