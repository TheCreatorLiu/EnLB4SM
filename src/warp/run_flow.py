"""Frozen FP64 bulk solvers with audited benchmark exterior/unit adapters."""
from pathlib import Path
import os,sys,json,time,hashlib,argparse,math,re
import numpy as np
ap=argparse.ArgumentParser();ap.add_argument('--tag',choices=['preflight','full'],required=True);ap.add_argument('--steps',type=int);args=ap.parse_args()
D=Path(__file__).resolve().parent;c=json.loads((D/'CASE.json').read_text());OUT=D/args.tag;OUT.mkdir(exist_ok=False)
nx,ny=c['nx'],c['ny'];shape=(nx,ny);steps=args.steps or c['steps'];phase=True;salt_on=True
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert all(sha(D/n)==h for n,h in c['source_hashes'].items())
assert all(sha(D/n)==h for n,h in c['harness_hashes'].items())
os.environ['RELBM_T_STAGE']='B'
os.environ.update(ABLATION_COLLISION='mrt',VALIDATION_COLLISION_SCOPE='all',MR_DT='1',MR_RATIO='1')
sys.argv=['baseline_solver.py','--case','melting','--out',str(OUT/'unused'),'--nx',str(nx),'--ny',str(ny),'--geometry','full','--radius-cells','4','--steps','1']
import baseline_solver as m
import thermal_entropy as te
from at_relaxation_candidate import scale_at_request
from at_periodic_boundary import antitrap_xperiodic_yclosed
import local_gradients as lg
import jfm_h_mean as jh
import jfm_h_mean_observed as jo
import production_export_mean as export_h
import monitor
m.Grad_psi_new=m.wp.zeros_like(m.Grad_psi)
m.W0=c["W0"]/c["dx"];m._fp64_W0=m.wp.constant(m.wp.float64(m.W0))
request=m.wp.zeros_like(m.Jat)
from diagnostics import thermal_diagnostics
import thermal_faces as ta
import flow_faces as ba
import paper_flow as pg
import flow_buoyancy as fb
import g_entropy as ge
wp=m.wp;assert wp.get_device().is_cuda
assert [m.nF,m.nG,m.nT,m.nH]==[1.,1.,1.,1.]
te._fp64_advection=ta.advection;te.stream=ba.stream_t
X=(np.arange(nx)+.5)*c['dx'];z=(np.arange(ny)+.5)*c['dx'];xx,zz=np.meshgrid(X,z,indexing='ij')
temp=.5-zz+.01*np.sin(np.pi*zz)*np.cos(2*np.pi*xx/c['L'])
phi=np.full(shape,-1.,dtype=np.float64);salt=np.ones(shape,dtype=np.float64)
P=.5*zz-.5*zz**2-1/12
if phase:
    phi=np.tanh((zz-.5)/(2*c['epsilon']))
    temp=1-zz+np.where(zz<.5,.1*np.sin(2*np.pi*zz)**2*np.sin(4*np.pi*xx),0.)
    P=np.zeros(shape)
if salt_on:
    salt=1.5-zz
for n in ['space','u','v','Jat','hc','HC','BF','pendingTempSource','pendingUCSource','Grad_UC']:getattr(m,n).zero_()
m.psi.assign(phi);m.psi0.assign(phi);m.fs.assign((1+phi)/2);m.fl.assign((1-phi)/2);m.rho.fill_(1.)
m.UC.assign((salt-1)/(1-float(m.k0)) if salt_on else np.zeros(shape))
S=m.HybridStepper();error=S.error;S.diag.zero_();clock=wp.zeros(1,dtype=wp.int32);first=wp.full(1,steps+1,dtype=wp.int32)
penalty_force=wp.zeros((nx,ny,2),dtype=wp.float64);gamma0=wp.float64(c['penalty_gamma_lattice']);
force_temp=wp.zeros(shape,dtype=wp.float64);salt_field=wp.array(salt,dtype=wp.float64);salt_ledger=wp.zeros(shape,dtype=wp.float64)
initial_grad=wp.zeros((nx,ny,2),dtype=wp.float64)
if phase:
    grad=np.zeros((nx,ny,2),dtype=np.float64);grad[:,:,1]=(1-phi**2)*c['dx']/(2*c['epsilon']);initial_grad.assign(grad)
wp.launch(ge.reset_g_ce,shape,[m.psi,m.g,m.v,m.tauG_field,m.as_field,m.Grad_psi,initial_grad])
wp.launch(lg.phase_gradient,shape,[m.g,m.psi,m.tauG_field,m.Grad_psi_new,error])
thermal=te.Temperature(temp,nx,ny,False,3 if phase else 1,1. if phase else .5)
thermal.recover(m.Temp,m.Grad_Temp,error)
if salt_on:
    rin0=wp.zeros_like(m.hc);rout0=wp.zeros_like(m.hc);q0gpu=wp.zeros_like(m.psi)
    wp.launch(export_h.export_reference,shape,[m.psi,rin0,rout0,q0gpu]);wp.synchronize()
    q0=q0gpu.numpy();r0=rin0.numpy();targetS=((1-phi)/2+c['jfm_delta'])*salt
    f0=(targetS/q0)[:,:,None]*r0;moving_sum=np.zeros_like(q0)
    for direction in range(1,9):moving_sum+=f0[:,:,direction]
    f0[:,:,0]=targetS-moving_sum
    m.hc.assign(f0) # One-time t0 matched initialization; never called in advance.
    wp.launch(jh.af_macro,shape,[m.hc,m.psi,m.UC,m.FU,error])
    wp.launch(m.hc_gradient,shape,[m.UC,m.Grad_UC])
wp.launch(ba.force_temperature,shape,[m.Temp,force_temp,wp.float64(.5 if phase else 0.)])
wp.launch(fb.update_double_buoyancy,shape,[m.psi,force_temp,m.UC,m.BF,m.thermal_buoyancy,m.solutal_buoyancy])
m.pressureF.assign(P*(c['dt']/c['dx'])**2)
wp.launch(pg.initialize_f,shape,[m.pressureF,m.BF,m.f])
wp.launch(pg.macro_penalty,shape,[m.space,m.f,m.psi,m.BF,penalty_force,m.rho,m.u,m.pressureF,gamma0])
wp.synchronize()
initial_T=float(m.Temp.numpy().sum());initial_H=float(m.hc.numpy().sum());initial_F=float(m.f.numpy().sum())
initial_audit=dict(T_recovery_Linf=float(abs(m.Temp.numpy()-temp).max()),
    psi_recovery_Linf=float(abs(m.g.numpy().sum(2)-2-phi).max()),Guo_initial_u_Linf=float(abs(m.u.numpy()).max()),
    initial_pressure_Linf=float(abs(m.pressureF.numpy()-P*(c['dt']/c['dx'])**2).max()),
    initial_H_Linf=float(abs(m.hc.numpy().sum(2)-((1-phi)/2+c['jfm_delta'])*salt).max()) if salt_on else None,
    clocks=[1,1,1,1],phase_advanced=phase,salt_advanced=salt_on)
initial_audit['buoyancy_normalized_Linf']=float(abs(m.BF.numpy()[:,:,1]/(c['dt']**2/c['dx'])-(temp-.5*salt)).max())
initial_audit['F_initial_zero_moment_Linf']=float(abs(m.f.numpy().sum(2)).max())
initial_audit['passed']=bool(initial_audit['F_initial_zero_moment_Linf']<1e-13 and initial_audit['buoyancy_normalized_Linf']<1e-13 and initial_audit['T_recovery_Linf']<1e-13 and initial_audit['psi_recovery_Linf']<1e-13 and initial_audit['Guo_initial_u_Linf']<1e-13 and initial_audit['initial_pressure_Linf']<1e-13 and (not salt_on or initial_audit['initial_H_Linf']<1e-13))

predata=wp.zeros(shape+(8,),dtype=wp.float64)
m.hc_diagnostics=wp.zeros(shape+(18,),dtype=wp.float64)
wp.launch(monitor.preflight,shape,[m.psi,m.Grad_psi_new,m.hc,predata,error]);wp.synchronize()
pd=predata.numpy();st=np.full(shape+(24,),1e30)
st[:,:,0]=f0.min(2);st[:,:,1]=pd[:,:,4];st[:,:,2]=pd[:,:,3];st[:,:,3]=pd[:,:,1];st[:,:,4]=pd[:,:,2];st[:,:,5:10]=1.
st[:,:,10]=m.g.numpy().min(2);st[:,:,11]=thermal.pop.numpy().min(2);st[:,:,12]=pd[:,:,0];st[:,:,13]=pd[:,:,7];st[:,:,14]=pd[:,:,6];st[:,:,15:21]=0.;st[:,:,21]=pd[:,:,2]/pd[:,:,0];st[:,:,22]=0.;st[:,:,23]=pd[:,:,5]
stats=wp.array(st,dtype=wp.float64)
initial_audit.update(H_initialization_calls=1,initialization='MEAN incoming reference matched once',pre_H_error_codes=error.numpy().tolist(),pre_H_minima=pd.min(axis=(0,1)).tolist())
initial_audit['passed']=initial_audit['passed'] and not error.numpy().any()

arrays={scope+'.'+n:str(v.dtype) for scope,objects in [('model',vars(m)),('thermal',vars(thermal)),('stepper',vars(S)),('runner',dict(clock=clock,first=first,penalty_force=penalty_force,force_temp=force_temp,salt_field=salt_field,salt_ledger=salt_ledger,initial_grad=initial_grad,predata=predata,stats=stats))] for n,v in objects.items() if isinstance(v,wp.array)}
assert not any('float32' in v for v in arrays.values())
def clean(v,paths,path=''):
    if isinstance(v,(float,np.floating)) and not math.isfinite(v):paths.append(path);return None
    if isinstance(v,dict):return {k:clean(z,paths,path+'/'+k) for k,z in v.items()}
    if isinstance(v,(list,tuple)):return [clean(z,paths,path+'/'+str(i)) for i,z in enumerate(v)]
    return v.item() if isinstance(v,np.generic) else v
def write(n,v):
    paths=[];z=clean(v,paths)
    if isinstance(z,dict):z['nonfinite_diagnostic_paths']=paths
    p=OUT/(n+'.tmp');p.write_text(json.dumps(z,indent=2,allow_nan=False));p.replace(OUT/n)
manifest=dict(actual_F="manuscript pressure MRT: zero-offset equilibrium, full force, Rj=1.1; same volume penalty and buoyancy",actual_G="g_entropy.collide_g_liquidus",actual_T="thermal_entropy.collide -> inject_combined once -> full-source boundary streaming",actual_H="jfm_h_mean_observed.hc_collide_observed (parity with original MEAN); q=fl+delta, constant DL, AT off, R omitted",case=c,requested_steps=steps,pid=os.getpid(),cwd=str(D),tag=args.tag,GPU=str(wp.get_device()),
    source_hashes={n:sha(D/n) for n in c['source_hashes']},harness_hashes={n:sha(D/n) for n in c['harness_hashes']},
    parameters_sha=sha(D/'PHYSICAL_PARAMETERS.json'),arrays=arrays,precision='FP64',clocks=[1,1,1,1],initialization=initial_audit,
    boundary=c['boundaries'],
    force_datum_adapter='Tforce=T+.5 offsets Tm=.5; repaired salinity force uses -0.5*a, no q multiplier or concentration offset',
    model_differences=c['model_differences'])
write('manifest.json',manifest);write('INITIALIZATION_AUDIT.json',initial_audit)
if initial_audit["passed"]:
    # Single collision on identical independent copies; neither is the run's H.
    pa=wp.array(f0,dtype=wp.float64);pb=wp.array(f0,dtype=wp.float64)
    tau_a=wp.zeros(shape,dtype=wp.float64);tau_b=wp.zeros_like(tau_a);gam_a=wp.zeros_like(tau_a);gam_b=wp.zeros_like(tau_a);alp_a=wp.zeros_like(tau_a);alp_b=wp.zeros_like(tau_a)
    da=wp.zeros(shape+(18,),dtype=wp.float64);db=wp.zeros_like(da);ea=wp.zeros(3,dtype=wp.int32);eb=wp.zeros_like(ea)
    wp.launch(jh.hc_collide_local,shape,[pa,m.psi,m.u,m.Grad_psi_new,tau_a,gam_a,alp_a,da,ea]);wp.launch(jo.hc_collide_observed,shape,[pb,m.psi,m.u,m.Grad_psi_new,tau_b,gam_b,alp_b,db,eb]);wp.synchronize()
    parity=dict(population=float(abs(pa.numpy()-pb.numpy()).max()),tau=float(abs(tau_a.numpy()-tau_b.numpy()).max()),gamma=float(abs(gam_a.numpy()-gam_b.numpy()).max()),alpha=float(abs(alp_a.numpy()-alp_b.numpy()).max()),original_diagnostics=float(abs(da.numpy()[:,:,:8]-db.numpy()[:,:,:8]).max()),errors_equal=bool(np.array_equal(ea.numpy(),eb.numpy())),errors=ea.numpy().tolist(),runtime_H_unchanged=hashlib.sha256(m.hc.numpy().tobytes()).hexdigest()==hashlib.sha256(f0.tobytes()).hexdigest())
    parity['passed']=all(parity[k]==0 for k in ['population','tau','gamma','alpha','original_diagnostics']) and parity['errors_equal'] and not any(parity['errors']) and parity['runtime_H_unchanged'];write('COLLISION_PARITY.json',parity);assert parity['passed']
    del pa,pb,tau_a,tau_b,gam_a,gam_b,alp_a,alp_b,da,db,ea,eb

def restart(done):
    data={n:v.numpy() for n,v in vars(m).items() if isinstance(v,wp.array)}
    for scope,objects in [('thermal',vars(thermal)),('stepper',vars(S))]:data.update({scope+'_'+n:v.numpy() for n,v in objects.items() if isinstance(v,wp.array)})
    data.update(cumulative_stats=stats.numpy(),pre_H_data=predata.numpy(),clock=clock.numpy(),first=first.numpy(),salt_ledger=salt_ledger.numpy(),salt_field=salt_field.numpy(),penalty_force=penalty_force.numpy(),step=done)
    data.update(thermal_storage_schema=np.array("direct-p-v2"), thermal_scheme=np.array(thermal.scheme if thermal else "inactive"), thermal_sigma=np.array(1.,dtype=np.float64))
    np.savez_compressed(OUT/f'restart_{done:09d}.npz',**data)
def observe(done):
    tt=m.Temp.numpy();uv=m.u.numpy();pp=m.psi.numpy();ff=m.f.numpy();hh=m.hc.numpy();tp=thermal.positive_population_numpy();ld=thermal.ledger.numpy();sl=salt_ledger.numpy()
    scalarH=hh.sum(2);vel=uv*c['dx']/c['dt'];speed=np.sqrt((vel**2).sum(2));codes=error.numpy().tolist();fault=int(first.numpy()[0]);fault=fault if fault<=done else None
    finite=bool(all(np.isfinite(v).all() for v in [tt,uv,pp,ff,tp,ld]+([hh,sl] if salt_on else [])))
    TL=float((tt.sum()-initial_T-ld[:,:,:4].sum())/(nx*ny))
    HL=float((hh.sum()-initial_H-sl.sum())/initial_H) if salt_on else None
    FM=float((ff.sum()-initial_F)/(nx*ny*float(m.PRESSURE_RHO0)))
    nu=float(1+np.mean(vel[:,:,1]*tt)/c['kappa'])
    Re=float(np.sqrt(np.mean(speed**2))/c['nu'])
    d=dict(step=done,time=done*c['dt'],finite=finite,error_codes=codes,first_fault=fault,GPU_clock=int(clock.numpy()[0]),
        T_range=[float(tt.min()),float(tt.max())],phase_range=[float(pp.min()),float(pp.max())],
        maximum_Mach=float(np.sqrt((uv**2).sum(2)).max()*np.sqrt(3)),T_ledger_mean=TL,T_positive_min=float(tp.min()),
        T_ledger_channels=ld[:,:,:4].sum(axis=(0,1)).tolist(),T_entropy_increase_max=float(ld[:,:,4].max()),
        H_budget_relative=HL,H_min=float(hh.min()) if salt_on else None,H_boundary_inventory=float(sl.sum()) if salt_on else None,
        F_carrier_mean_drift=FM,F_min=float(ff.min()),Nu_volume_transient=nu,Re_center_transient=Re,
        liquid_height=float(np.mean((1-pp)/2)),T_alpha_min=float(thermal.alpha.numpy().min()),
        G_alpha_min=float(m.alphaG_field.numpy().min()) if phase else None,H_alpha_min=float(m.alphaH_field.numpy().min()) if salt_on else None,
        H_diagnostic_ranges=np.stack([m.hc_diagnostics.numpy().min(axis=(0,1)),m.hc_diagnostics.numpy().max(axis=(0,1))],axis=1).tolist() if salt_on else None)
    if salt_on:
        q=(1-pp)/2+c['jfm_delta']; a=scalarH/q
        gq=-.5*m.Grad_psi_new.numpy()/c['dx']
        udgq=np.sum(vel*gq,axis=2); R=a*udgq
        div=(np.roll(vel[:,:,0],-1,axis=0)-np.roll(vel[:,:,0],1,axis=0))/(2*c['dx'])+np.gradient(vel[:,:,1],c['dx'],axis=1)
        d.update(q_min=float(q.min()),a_range=[float(a.min()),float(a.max())],regularized_inventory=float(scalarH.sum()*c['dx']**2),physical_inventory=float(np.sum(((1-pp)/2)*a)*c['Ceq']*c['dx']**2),omitted_R_rms=float(np.sqrt(np.mean(R**2))),omitted_R_integral=float(R.sum()*c['dx']**2),velocity_divergence_rms=float(np.sqrt(np.mean(div**2))),H_tau_range=[float(m.tauH_field.numpy().min()),float(m.tauH_field.numpy().max())])
    if salt_on:
        d['solute_advective_transport']=float(np.mean(vel[:,:,1]*scalarH))
        d['mushy_velocity_max']=float(speed[(pp>-.98)&(pp<.98)].max()) if np.any((pp>-.98)&(pp<.98)) else 0.
        d['T_collision_count_min']=int(thermal.extrema.numpy()[:,:,6].min())
    if thermal is not None:d["T_transport_diagnostics"]=thermal_diagnostics(thermal,uv,c["dx"],c["dt"])
    d['healthy']=bool(initial_audit['passed'] and finite and not any(codes) and fault is None and d['GPU_clock']==done and abs(TL)<=1e-10 and d['T_positive_min']>0 and d['maximum_Mach']<=.3 and abs(FM)<=1e-8 and max(abs(pp.min()),abs(pp.max()))<=1.1 and (not salt_on or (d['H_min']>=0 and abs(HL)<=1e-8)))
    st=stats.numpy()
    d['candidate_cumulative_minima']={str(k):float(st[:,:,k].min()) for k in [0,1,2,3,4,5,6,7,8,9,10,11,12,21,23]}
    d['candidate_limiter_cell_steps']={str(k):int(st[:,:,k].sum()) for k in range(15,21)}
    d['candidate_cumulative_maxima']={str(k):float(st[:,:,k].max()) for k in [13,14,22]}
    d['H_initialization_calls']=1
    d['healthy']=bool(d['healthy'] and all(float(st[:,:,k].min())>0 for k in [0,1,2,3,4,10,11,12,23]) and np.isfinite(st).all())
    fields=dict(buoyancy_force_lattice=m.BF.numpy(),total_force_lattice=penalty_force.numpy(),X=X,z=z,temperature=tt,velocity_ff=vel,velocity_lattice=uv,psi=pp,thermal_gradient_lattice=m.Grad_Temp.numpy(),phase_gradient_new_lattice=m.Grad_psi_new.numpy(),pressure_ff=m.pressureF.numpy()*(c['dx']/c['dt'])**2,salt_normalized=scalarH,salt_liquid_extension=scalarH/((1-pp)/2+c["jfm_delta"]),regularized_concentration=c["Ceq"]*scalarH,total_concentration=c["Ceq"]*scalarH*((1-pp)/2)/((1-pp)/2+c["jfm_delta"]),time=done*c['dt'],step=done)
    if not d['healthy']:np.savez_compressed(OUT/'failure.npz',**fields);restart(done)
    np.savez_compressed(OUT/f'frame_{done:09d}.npz',**fields)
    return d
host_step=0
def advance():
    global host_step
    host_step+=1;wp.launch(ba.tick,1,[clock])
    wp.launch(ba.force_temperature,shape,[m.Temp,force_temp,wp.float64(.5 if phase else 0.)])
    wp.launch(fb.update_double_buoyancy,shape,[m.psi,force_temp,m.UC,m.BF,m.thermal_buoyancy,m.solutal_buoyancy])
    wp.launch(pg.macro_penalty,shape,[m.space,m.f,m.psi,m.BF,penalty_force,m.rho,m.u,m.pressureF,gamma0]);wp.launch(pg.mrtF_kernel,shape,[m.space,m.rho,m.u,penalty_force,m.f,m.pressureF])
    wp.launch(ba.stream_f,shape,[m.fs,m.f,m.F]);m.f,m.F=m.F,m.f
    if phase:
        wp.launch(m.jfm_hybrid_prepare,shape,[m.g,m.psi,m.UC,m.Temp,m.Grad_psi,m.Grad_UC,m.Grad_Temp,m.v,m.as_field,m.tauG_field,m.tauT_field,m.tauH_field,m.FU,m.exactFUCorrection_field,S.previous,S.midpoint,1 if host_step==1 else 2,1,error])
        wp.launch(ge.collide_g_liquidus,shape,[m.psi,m.UC,m.Temp,m.g,m.G,m.tauG_field,m.gammaG_field,m.alphaG_field,m.sourceOKG_field,m.eqMinG_field,m.eqPositiveG_field,m.postCollisionMinG_field,S.diag,error])
        wp.launch(ba.stream_g,shape,[m.space,m.as_field,m.g,m.G]);m.g,m.G=m.G,m.g
        wp.launch(m.jfm_finish_phase,shape,[m.g,S.midpoint,m.psi,m.psi0,m.UC,m.Grad_psi,m.fs,m.fl,m.dPsiSource,m.Jat,m.sourceOKG_field,S.diag,error])
    wp.launch(lg.phase_gradient,shape,[m.g,m.psi,m.tauG_field,m.Grad_psi_new,error])
    thermal.step(m.u,m.psi,m.psi0,m.Temp,m.Grad_Temp,error,phase=phase,heatcapacity=False)
    if salt_on:
        wp.launch(monitor.preflight,shape,[m.psi,m.Grad_psi_new,m.hc,predata,error])
        if error.numpy().any():raise RuntimeError('Pre-H feasibility failed; H collision not executed')
        wp.launch(ba.salt_macro,shape,[m.hc,salt_field])
        wp.launch(jo.hc_collide_observed,shape,[m.hc,m.psi,m.u,m.Grad_psi_new,m.tauH_field,m.gammaH_field,m.alphaH_field,m.hc_diagnostics,error])
        wp.launch(ba.stream_h,shape,[m.hc,m.HC,salt_field,salt_ledger,error,wp.float64(1.5),wp.float64(.5)]);m.hc,m.HC=m.HC,m.hc
        wp.launch(jh.af_macro,shape,[m.hc,m.psi,m.UC,m.FU,error]);wp.launch(m.hc_gradient,shape,[m.UC,m.Grad_UC])
    wp.launch(monitor.accumulate,shape,[m.hc_diagnostics,predata,m.g,thermal.pop,m.alphaG_field,thermal.alpha,m.sourceOKG_field,m.u,stats])
    wp.launch(ba.health,shape,[clock,error,first,m.psi,m.Temp,m.u,m.f,thermal.pop,m.hc,int(salt_on)])
started=time.monotonic();solve_seconds=0.;diagnostic_seconds=0.;done=0;history=[observe(0)];write('progress.json',history[-1]);graph=None
while history[-1]['healthy'] and done<steps:
    target=min(steps,(done//c["probe"]+1)*c["probe"])
    wp.synchronize();t_kernel=time.perf_counter()
    while done<target:
        try:
            advance();done+=1
            if error.numpy().any():raise RuntimeError('Kernel error after completed step')
        except Exception:
            import traceback
            write('EXECUTION_ERROR.json',dict(completed_steps=done,attempted_step=host_step,error_codes=error.numpy().tolist(),traceback=traceback.format_exc(),partial_step=True))
            history.append(observe(host_step));history[-1]['healthy']=False
            restart(host_step)
            break
    wp.synchronize();solve_seconds+=time.perf_counter()-t_kernel
    t_diag=time.perf_counter();history.append(observe(done)) if not (OUT/'EXECUTION_ERROR.json').exists() else None;diagnostic_seconds+=time.perf_counter()-t_diag;write('progress.json',history[-1])
    print(json.dumps(clean(dict(case=c['id'],wall=time.monotonic()-started,**history[-1]),[])),flush=True)

completed=done==steps and history[-1]['healthy']
if completed:restart(done)
write('result.json',dict(status='completed' if completed else 'failed',completed=completed,completed_steps=done,requested_steps=steps,full_duration=steps==c['steps'],final=history[-1],history=history,wall=time.monotonic()-started,solve_seconds=solve_seconds,diagnostic_seconds=diagnostic_seconds,timing_note="CUDA synchronized stepping excluding frame writes; host-stepped guarded candidate; includes first-use kernel compilation; not directly comparable to prior CUDA-graph timing",automatic_retry=False))
records=[];modules=set()
used=[fb.update_double_buoyancy,pg.macro_penalty,ba.tick,ba.health,ba.stream_f,ba.stream_t,pg.initialize_f,pg.mrtF_kernel,te.collide,te.combined_source,te.inject_combined,te.gradient,monitor.preflight,monitor.accumulate,export_h.export_reference,lg.phase_gradient]
if phase:used += [ba.stream_g,ge.collide_g_liquidus,m.jfm_hybrid_prepare,m.jfm_finish_phase]
if salt_on:used += [ba.stream_h,jh.af_macro,jo.hc_collide_observed,jh.hc_collide_local]
for kernel in used:
    module=kernel.module
    if module.name in modules:continue
    modules.add(module.name)
    sources=[p for p in Path(wp.config.kernel_cache_dir).rglob('*.cu') if module.name.replace('.','_') in p.parent.name]
    for p in sources:
        text=p.read_text();body=text[text.find('extern "C"'):];bad=re.findall(r'\bfloat\s+[A-Za-z_]\w*',body)
        records.append(dict(module=module.name,path=str(p),sha=sha(p),float32_declarations=len(bad)))
aud=dict(records=records,passed=bool(records) and len({r['module'] for r in records})==len(modules) and all(r['float32_declarations']==0 for r in records))
write('GENERATED_CUDA_AUDIT.json',aud)
raise SystemExit(0 if completed and aud['passed'] else 2)
