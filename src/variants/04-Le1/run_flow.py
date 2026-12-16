"""Frozen FP64 bulk solvers with audited benchmark exterior/unit adapters."""
from pathlib import Path
import os,sys,json,time,hashlib,argparse,math,re
import numpy as np
ap=argparse.ArgumentParser();ap.add_argument('--tag',choices=['preflight','full'],required=True);ap.add_argument('--steps',type=int);args=ap.parse_args()
D=Path(__file__).resolve().parent;c=json.loads((D/'CASE.json').read_text());OUT=D/args.tag;OUT.mkdir(exist_ok=False)
nx,ny=c['nx'],c['ny'];shape=(nx,ny);steps=args.steps or c['steps'];phase=c['stage']==3;salt_on=c['stage']==4
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert all(sha(D/n)==h for n,h in c['source_hashes'].items())
assert all(sha(D/n)==h for n,h in c['harness_hashes'].items())
os.environ['RELBM_T_STAGE']='B'
os.environ.update(ABLATION_COLLISION='mrt',VALIDATION_COLLISION_SCOPE='all',MR_DT='1',MR_RATIO='1')
sys.argv=['baseline_solver.py','--case','melting','--out',str(OUT/'unused'),'--nx',str(nx),'--ny',str(ny),'--geometry','full','--radius-cells','4','--steps','1']
import baseline_solver as m
assert abs(float(m.DS)/float(m.DL)-1e-4)<1e-12, "Fixed H input DS/DL must be 1e-4"
import thermal_entropy as te
import local_gradients as lg
import jfm_h_mean as jh
import flow_buoyancy as fb
m.Grad_psi_new=m.wp.zeros_like(m.Grad_psi)
from diagnostics import thermal_diagnostics
import thermal_faces as ta
import flow_faces as ba
import paper_flow as pg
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
    salt=1.5-zz;P*=1-c['bycs']
for n in ['space','u','v','Jat','hc','HC','BF','pendingTempSource','pendingUCSource','Grad_UC']:getattr(m,n).zero_()
m.psi.assign(phi);m.psi0.assign(phi);m.fs.assign((1+phi)/2);m.fl.assign((1-phi)/2);m.rho.fill_(1.)
m.UC.assign((salt-1)/(1-float(m.k0)) if salt_on else np.zeros(shape))
S=m.HybridStepper();error=S.error;
penalty_force=wp.zeros((nx,ny,2),dtype=wp.float64);gamma0=wp.float64(0.)
S.diag.zero_();clock=wp.zeros(1,dtype=wp.int32);first=wp.full(1,steps+1,dtype=wp.int32)
force_temp=wp.zeros(shape,dtype=wp.float64);salt_field=wp.array(salt,dtype=wp.float64);salt_ledger=wp.zeros(shape,dtype=wp.float64)
initial_grad=wp.zeros((nx,ny,2),dtype=wp.float64)
if phase:
    grad=np.zeros((nx,ny,2),dtype=np.float64);grad[:,:,1]=(1-phi**2)*c['dx']/(2*c['epsilon']);initial_grad.assign(grad)
wp.launch(ge.reset_g_ce,shape,[m.psi,m.g,m.v,m.tauG_field,m.as_field,m.Grad_psi,initial_grad])
wp.launch(lg.phase_gradient,shape,[m.g,m.psi,m.tauG_field,m.Grad_psi_new,error])
thermal=te.Temperature(temp,nx,ny,False,3 if phase else 1,1. if phase else .5)
thermal.recover(m.Temp,m.Grad_Temp,error)
if salt_on:
    wp.launch(jh.af_initialize,shape,[m.psi,m.UC,m.hc,error]);wp.launch(jh.af_macro,shape,[m.hc,m.psi,m.UC,m.FU,error])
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
    initial_H_Linf=float(abs(m.hc.numpy().sum(2)-(1+1e-6)*salt).max()) if salt_on else None,
    clocks=[1,1,1,1],phase_advanced=phase,salt_advanced=salt_on)
initial_audit['passed']=bool(initial_audit['T_recovery_Linf']<1e-13 and initial_audit['psi_recovery_Linf']<1e-13 and initial_audit['Guo_initial_u_Linf']<1e-13 and initial_audit['initial_pressure_Linf']<1e-13 and (not salt_on or initial_audit['initial_H_Linf']<1e-13))
arrays={scope+'.'+n:str(v.dtype) for scope,objects in [('model',vars(m)),('thermal',vars(thermal)),('stepper',vars(S)),('runner',dict(clock=clock,first=first,force_temp=force_temp,salt_field=salt_field,salt_ledger=salt_ledger,initial_grad=initial_grad))] for n,v in objects.items() if isinstance(v,wp.array)}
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
manifest=dict(actual_F='paper_flow.mrtF_kernel',actual_G='inactive: prescribed pure liquid',actual_T='thermal_entropy.collide Stage B',actual_H='jfm_h_mean.hc_collide_local',case=c,requested_steps=steps,pid=os.getpid(),cwd=str(D),tag=args.tag,GPU=str(wp.get_device()),
    source_hashes={n:sha(D/n) for n in c['source_hashes']},harness_hashes={n:sha(D/n) for n in c['harness_hashes']},
    parameters_sha=sha(D/'PHYSICAL_PARAMETERS.json'),arrays=arrays,precision='FP64',clocks=[1,1,1,1],initialization=initial_audit,
    boundary='x periodic / y no-slip; T both y Dirichlet; G y Neumann; H both y Dirichlet when enabled',
    force_datum_adapter='phase benchmark: Tforce=T+.5 offsets frozen Tm=.5 so original physical force is +T*fl^3',
    model_differences=c['model_differences'])
write('manifest.json',manifest);write('INITIALIZATION_AUDIT.json',initial_audit)
def restart(done):
    data={n:v.numpy() for n,v in vars(m).items() if isinstance(v,wp.array)}
    for scope,objects in [('thermal',vars(thermal)),('stepper',vars(S))]:data.update({scope+'_'+n:v.numpy() for n,v in objects.items() if isinstance(v,wp.array)})
    data.update(clock=clock.numpy(),first=first.numpy(),salt_ledger=salt_ledger.numpy(),salt_field=salt_field.numpy(),step=done)
    data.update(thermal_storage_schema=np.array("direct-p-v2"), thermal_scheme=np.array(thermal.scheme if thermal else "inactive"), thermal_sigma=np.array(1.,dtype=np.float64))
    np.savez_compressed(OUT/f'restart_{done:09d}.npz',**data)
def observe(done):
    tt=m.Temp.numpy();uv=m.u.numpy();pp=m.psi.numpy();ff=m.f.numpy();hh=m.hc.numpy();tp=thermal.positive_population_numpy();ld=thermal.ledger.numpy();sl=salt_ledger.numpy()
    scalarH=hh.sum(2)/(1+1e-6);vel=uv*c['dx']/c['dt'];speed=np.sqrt((vel**2).sum(2));codes=error.numpy().tolist();fault=int(first.numpy()[0]);fault=fault if fault<=done else None
    finite=bool(all(np.isfinite(v).all() for v in [tt,uv,pp,ff,tp,ld]+([hh,sl] if salt_on else [])))
    TL=float((tt.sum()-initial_T-ld[:,:,:4].sum())/(nx*ny))
    HL=float((hh.sum()-initial_H-sl.sum())/initial_H) if salt_on else None
    FM=float((ff.sum()-initial_F)/(nx*ny))
    nu=float(1+np.mean(vel[:,:,1]*tt)/c['kappa'])
    Re=float(np.sqrt(np.mean(speed**2))/c['nu'])
    d=dict(step=done,time=done*c['dt'],finite=finite,error_codes=codes,first_fault=fault,GPU_clock=int(clock.numpy()[0]),
        T_range=[float(tt.min()),float(tt.max())],phase_range=[float(pp.min()),float(pp.max())],
        maximum_Mach=float(np.sqrt((uv**2).sum(2)).max()*np.sqrt(3)),T_ledger_mean=TL,T_positive_min=float(tp.min()),
        T_ledger_channels=ld[:,:,:4].sum(axis=(0,1)).tolist(),T_entropy_increase_max=float(ld[:,:,4].max()),
        H_budget_relative=HL,H_min=float(hh.min()) if salt_on else None,H_boundary_inventory=float(sl.sum()) if salt_on else None,
        F_mass_relative=FM,F_min=float(ff.min()),Nu_volume_transient=nu,Re_center_transient=Re,
        liquid_height=float(np.mean((1-pp)/2)),T_alpha_min=float(thermal.alpha.numpy().min()),
        G_alpha_min=float(m.alphaG_field.numpy().min()) if phase else None,H_alpha_min=float(m.alphaH_field.numpy().min()) if salt_on else None,
        H_diagnostic_ranges=[[float(v.min()),float(v.max())] for v in m.hc_diagnostics.numpy()] if salt_on else None)
    d['T_entropy_count_min']=int(thermal.extrema.numpy()[:,:,6].min())
    d['T_entropy_count_max']=int(thermal.extrema.numpy()[:,:,6].max())
    d['phase_gradient_max']=float(abs(m.Grad_psi_new.numpy()).max())
    if salt_on:
        d['Sh_volume_transient']=float(1+np.mean(vel[:,:,1]*(scalarH-1))/c['D'])
    if thermal is not None:d["T_transport_diagnostics"]=thermal_diagnostics(thermal,uv,c["dx"],c["dt"])
    d['healthy']=bool(d['T_entropy_count_min']==done and d['T_entropy_count_max']==done and initial_audit['passed'] and finite and not any(codes) and fault is None and d['GPU_clock']==done and abs(TL)<=1e-10 and d['T_positive_min']>0 and d['maximum_Mach']<=.3 and abs(FM)<=1e-8 and max(abs(pp.min()),abs(pp.max()))<=1.1 and (not salt_on or (d['H_min']>=0 and abs(HL)<=1e-8)))
    fields=dict(X=X,z=z,temperature=tt,velocity_ff=vel,velocity_lattice=uv,psi=pp,pressure_ff=m.pressureF.numpy()*(c['dx']/c['dt'])**2,salt_normalized=scalarH if salt_on else np.ones(shape),time=done*c['dt'],step=done)
    if not d['healthy']:np.savez_compressed(OUT/'failure.npz',**fields);restart(done)
    np.savez_compressed(OUT/f'frame_{done:09d}.npz',**fields)
    return d
host_step=0
def advance():
    global host_step
    host_step+=1;wp.launch(ba.tick,1,[clock])
    wp.launch(ba.force_temperature,shape,[m.Temp,force_temp,wp.float64(.5 if phase else 0.)])
    wp.launch(fb.update_double_buoyancy,shape,[m.psi,force_temp,m.UC,m.BF,m.thermal_buoyancy,m.solutal_buoyancy])
    wp.launch(pg.macro_penalty,shape,[m.space,m.f,m.psi,m.BF,penalty_force,m.rho,m.u,m.pressureF,gamma0]);wp.launch(pg.mrtF_kernel,shape,[m.space,m.rho,m.u,m.BF,m.f,m.pressureF])
    wp.launch(ba.stream_f,shape,[m.fs,m.f,m.F]);m.f,m.F=m.F,m.f
    if phase:
        wp.launch(m.jfm_hybrid_prepare,shape,[m.g,m.psi,m.UC,m.Temp,m.Grad_psi,m.Grad_UC,m.Grad_Temp,m.v,m.as_field,m.tauG_field,m.tauT_field,m.tauH_field,m.FU,m.exactFUCorrection_field,S.previous,S.midpoint,1 if host_step==1 else 2,1,error])
        wp.launch(ge.collide_g_liquidus,shape,[m.psi,m.UC,m.Temp,m.g,m.G,m.tauG_field,m.gammaG_field,m.alphaG_field,m.sourceOKG_field,m.eqMinG_field,m.eqPositiveG_field,m.postCollisionMinG_field,S.diag,error])
        wp.launch(ba.stream_g,shape,[m.space,m.as_field,m.g,m.G]);m.g,m.G=m.G,m.g
        wp.launch(m.jfm_finish_phase,shape,[m.g,S.midpoint,m.psi,m.psi0,m.UC,m.Grad_psi,m.fs,m.fl,m.dPsiSource,m.Jat,m.sourceOKG_field,S.diag,error])
    wp.launch(lg.phase_gradient,shape,[m.g,m.psi,m.tauG_field,m.Grad_psi_new,error])
    thermal.step(m.u,m.psi,m.psi0,m.Temp,m.Grad_Temp,error,phase=phase,heatcapacity=False)
    if salt_on:
        wp.launch(ba.salt_macro,shape,[m.hc,salt_field])
        wp.launch(jh.hc_collide_local,shape,[m.hc,m.psi,m.u,m.Grad_psi_new,m.tauH_field,m.gammaH_field,m.alphaH_field,m.hc_diagnostics,error])
        wp.launch(ba.stream_h,shape,[m.hc,m.HC,salt_field,salt_ledger,error,wp.float64(1.5*(1+1e-6)),wp.float64(.5*(1+1e-6))]);m.hc,m.HC=m.HC,m.hc
        wp.launch(jh.af_macro,shape,[m.hc,m.psi,m.UC,m.FU,error]);wp.launch(m.hc_gradient,shape,[m.UC,m.Grad_UC])
    wp.launch(ba.health,shape,[clock,error,first,m.psi,m.Temp,m.u,m.f,thermal.pop,m.hc,int(salt_on)])
started=time.monotonic();done=0;history=[observe(0)];write('progress.json',history[-1])
while history[-1]['healthy'] and done<steps:
    target=min(steps,done+(32 if args.tag=='preflight' else 10000))
    while done<target:
        try:advance();done+=1
        except Exception:
            import traceback
            write('EXECUTION_ERROR.json',dict(step=done,attempted_step=host_step,traceback=traceback.format_exc()))
            break
        if error.numpy().any():break
    wp.synchronize();history.append(observe(done));write('progress.json',history[-1])
    print(json.dumps(clean(dict(step=done,healthy=history[-1]['healthy'],wall=time.monotonic()-started),[])),flush=True)
    if (OUT/'EXECUTION_ERROR.json').exists():history[-1]['healthy']=False;restart(done);break
completed=done==steps and history[-1]['healthy']
if completed:restart(done)
write('result.json',dict(status='completed' if completed else 'failed',completed=completed,completed_steps=done,requested_steps=steps,full_duration=steps==c['steps'],final=history[-1],history=history,wall=time.monotonic()-started,automatic_retry=False))
records=[];modules=set()
used=[fb.update_double_buoyancy,pg.initialize_f,pg.macro_penalty,pg.mrtF_kernel,ba.tick,ba.health,ba.stream_f,ba.stream_t,te.collide,te.combined_source,te.inject_combined,te.gradient,lg.phase_gradient]
if phase:used += [ba.stream_g,ge.collide_g_liquidus,m.jfm_hybrid_prepare,m.jfm_finish_phase]
if salt_on:used += [ba.stream_h,jh.hc_collide_local,jh.af_macro]
for kernel in used:
    module=kernel.module
    if module.name in modules:continue
    modules.add(module.name)
    sources=[p for p in Path(wp.config.kernel_cache_dir).rglob('*.cu') if module.name.replace('.','_') in p.parent.name or module.name.replace('.','_') in p.name]
    for p in sources:
        text=p.read_text();body=text[text.find('extern "C"'):];bad=re.findall(r'\bfloat\s+[A-Za-z_]\w*',body)
        records.append(dict(module=module.name,path=str(p),sha=sha(p),float32_declarations=len(bad)))
aud=dict(records=records,passed=bool(records) and len({r['module'] for r in records})==len(modules) and all(r['float32_declarations']==0 for r in records))
write('GENERATED_CUDA_AUDIT.json',aud)
raise SystemExit(0 if completed and aud['passed'] else 2)
