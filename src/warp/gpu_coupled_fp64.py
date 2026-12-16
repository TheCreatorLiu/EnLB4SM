"""Actual existing entropy G/T/H, one no-flow 1D moving-interface problem.
The baseline default MRT flag is not used to dispatch any G/T/H collision here.
All production kernel files are copied byte-for-byte; only harness interfaces change.
"""
from pathlib import Path
import os,sys,json,shutil,time,hashlib,numpy as np
R=Path(__file__).resolve().parent;index=int(sys.argv[1]);stage=sys.argv[2]
assert stage in ['preflight','full'];c=json.loads((R/'GPU_RUNS.json').read_text())[index]
steps=2048 if stage=='preflight' else c['steps'];O=R/'gpu_fp64_config'/(c['name']+'_'+stage);O.mkdir(parents=True,exist_ok=False)
D=O/'active_source';D.mkdir();sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
expected=json.loads((R/'SOURCE_SHA256.json').read_text())
source_dir='source_base' if c['collision']=='ENTROPY' else 'source_mrt'
for p in (R/source_dir).iterdir():
 assert sha(p)==expected[p.relative_to(R).as_posix()];shutil.copy2(p,D/p.name)
phys=json.loads((D/'PHYSICAL_PARAMETERS.json').read_text());scale=c['dt']/c['dx']**2
phys['model'].update(Le=float(c['Le']),DL=c['D_l']*scale,DS=c['D_s']*scale,alpha=c['D_T_l']*scale,CPL=c['cp_l'],CPS=c['cp_s'],kL=c['k_l']*scale,kS=c['k_s']*scale,dx_m=c['dx'],dt_s=c['dt'],JFM_EPS=c['epsilon']/c['dx'],JFM_DG=c['DG']*scale,mm=c['mm'],MC=-c['mm']*c['Ceq'],Ceq=c['Ceq'],Tm=c['Tm'],JFM_DTREF=c['DTREF'])
(D/'PHYSICAL_PARAMETERS.json').write_text(json.dumps(phys,indent=2))
sys.path.insert(0,str(D));sys.path.insert(0,str(R));os.environ.update(ABLATION_COLLISION='mrt',VALIDATION_COLLISION_SCOPE='all',MR_DT='1',MR_RATIO='1')
sys.argv=['baseline_solver.py','--case','melting','--out',str(O/'unused'),'--nx',str(c['nx']),'--ny',str(c['ny']),'--geometry','full','--radius-cells','4','--steps','1','--flow-off']
import baseline_solver as m
import local_gradients as lg
import jfm_h_mean as jh
import g_entropy as ge
import thermal_entropy as te
if c['collision']=='MRT':
 import mrt_pair
 assert ge._fp64_original_transport_collision is m.original_matrix_mrt_temperature_collision
 assert lg._fp64_hc_entropy is mrt_pair.h_collision
else:
 assert ge._fp64_original_transport_collision is m.original_transport_collision
 assert jh._fp64_hc_entropy is m.hc_entropy
import boundary_adapters as ba
from at_relaxation_candidate import scale_at_request

from long_diagnostics import face_flux,limiter_record,gt_entropy_record
wp=m.wp;assert wp.get_device().is_cuda and m.COLLISION_MRT and m.COLLISION_SCOPE_ALL
assert [m.nF,m.nG,m.nT,m.nH]==[1.,1.,1.,1.]
assert abs(m.DS/m.DL-1e-4)<1e-15 and m.k0==c['k_p']
assert abs(m.JFM_DG-c['DG']*scale)<1e-14 and abs(m.JFM_EPS-c['epsilon']/c['dx'])<1e-14
assert m.CPL==c['cp_l'] and m.CPS==c['cp_s'] and m.Latent==c['latent'] and m.mm==c['mm'] and m.Ceq==c['Ceq']
m.W0=c['W0']/c['dx'];m._fp64_W0=wp.constant(wp.float64(m.W0))
nx,ny=c['nx'],c['ny'];shape=(nx,ny);dx,dt=c['dx'],c['dt']
S=m.HybridStepper();error=S.error
grad_new=wp.zeros(shape+(2,),dtype=wp.float64);m.Grad_psi_new=grad_new;request=wp.zeros_like(m.Jat)
gt_extrema=wp.zeros(shape+(8,),dtype=wp.float64);gt_hits=wp.zeros(shape+(2,),dtype=wp.int64)
ledger=wp.zeros(shape+(5,),dtype=wp.float64);clock=wp.zeros(1,dtype=wp.int32)
flux=wp.zeros(nx+1,dtype=wp.float64);integral=wp.zeros_like(flux)
hits=wp.zeros(shape+(3,),dtype=wp.int64);minima=wp.ones(shape+(3,),dtype=wp.float64)
for n in ['space','u','v','BF','Jat','pendingTempSource','pendingUCSource','dPsiSource','hc','HC','h','H']:
 getattr(m,n).zero_()
x=(np.arange(nx)+.5)*dx;phi=np.broadcast_to(-np.tanh((x[:,None]-c['s0'])/c['width']),shape).copy();temp=np.full(shape,c['initial_temperature'])
m.psi.assign(phi);m.psi0.assign(phi);m.fs.assign((1+phi)/2);m.fl.assign((1-phi)/2);m.UC.zero_();m.Temp.assign(temp)
initial_gradient=np.zeros(shape+(2,),dtype=np.float64);initial_gradient[:,:,0]=-(1-phi**2)*dx/c['width']
wp.launch(ge.reset_g_ce,shape,[m.psi,m.g,m.v,m.tauG_field,m.as_field,m.Grad_psi,wp.array(initial_gradient,dtype=wp.float64)])
os.environ['RELBM_T_STAGE']='B';te.stream=ba.thermal_stream_faces
thermal=te.Temperature(temp,nx,ny,False,1,c['wall_temperature']);thermal.recover(m.Temp,m.Grad_Temp,error)
assert thermal.scheme=='B'
wp.launch(jh.af_initialize,shape,[m.psi,m.UC,m.hc,error]);wp.launch(jh.af_macro,shape,[m.hc,m.psi,m.UC,m.FU,error])
wp.launch(m.hc_gradient,shape,[m.UC,m.Grad_UC]);wp.launch(lg.phase_gradient,shape,[m.g,m.psi,m.tauG_field,grad_new,error])
mass0=float(m.hc.numpy().sum());initial=m.hc.numpy().sum(2).mean(1);T0=temp.mean(1).sum()*dx;p0=phi.mean(1).sum()*dx
history=[];done=0;host=0;start=time.time()
def clean(v):
 if isinstance(v,float) and not np.isfinite(v):return None
 if isinstance(v,dict):return {k:clean(z) for k,z in v.items()}
 if isinstance(v,list):return [clean(z) for z in v]
 return v
def dump(p,v):p.write_text(json.dumps(clean(v),indent=2,allow_nan=False),encoding='utf8')
manifest=dict(case=c,stage=stage,requested_steps=steps,harness_sha256=sha(Path(__file__)),GPU=str(wp.get_device()),
 source_hashes={p.name:sha(p) for p in D.iterdir() if p.is_file()},
 active_kernels=dict(G='g_entropy.collide_g_liquidus -> baseline_solver.original_transport_collision (unconditional entropy)',T_collision='thermal_entropy.collide (direct entropy)',T_source='single complete source after collision before streaming',H='jfm_h_mean.hc_collide_local -> hc_entropy',AT='inactive'),
 G_feedback='C_liquid=Ceq*a from old H',all_three_entropy=c['collision']=='ENTROPY',collision_mode=c['collision'],F_advanced=False,legacy_baseline_MRT_flag_unused_for_scalar_dispatch=bool(m.COLLISION_MRT),
 phase_gradient='old and new phase gradients recovered from respective G population moments',clocks=[m.nF,m.nG,m.nT,m.nH],
 actual=dict(Dl=m.DL,Ds=m.DS,W0=m.W0,DG=m.JFM_DG,epsilon=m.JFM_EPS,CpL=m.CPL,CpS=m.CPS,kL=m.kL,kS=m.kS,latent=m.Latent,mm=m.mm),
 no_temperature_gauge_change=True)
if c['collision']=='MRT':
 manifest['active_kernels'].update(G='liquidus G with original_matrix_mrt_temperature_collision',T_collision='fixed matrix MRT on unchanged direct T equilibrium',H='mrt_pair.h_collision for physical and reference populations')
 manifest['comparison_limits']='Common positive-carrier guards and H capacity/AT budgets retained; not unrestricted signed-population MRT'
dump(O/'manifest.json',manifest)
def advance():
 global host
 host+=1
 wp.launch(m.jfm_hybrid_prepare,shape,[m.g,m.psi,m.UC,m.Temp,m.Grad_psi,m.Grad_UC,m.Grad_Temp,m.v,m.as_field,m.tauG_field,m.tauT_field,m.tauH_field,m.FU,m.exactFUCorrection_field,S.previous,S.midpoint,1 if host==1 else 2,1,error])
 wp.launch(ge.collide_g_liquidus,shape,[m.psi,m.UC,m.Temp,m.g,m.G,m.tauG_field,m.gammaG_field,m.alphaG_field,m.sourceOKG_field,m.eqMinG_field,m.eqPositiveG_field,m.postCollisionMinG_field,S.diag,error])
 wp.launch(ba.stream_G,shape,[m.g,m.G,nx,ny]);m.g,m.G=m.G,m.g
 wp.launch(m.jfm_finish_phase,shape,[m.g,S.midpoint,m.psi,m.psi0,m.UC,m.Grad_psi,m.fs,m.fl,m.dPsiSource,m.Jat,m.sourceOKG_field,S.diag,error])
 wp.launch(m.hybrid_phase_increments,shape,[m.psi,m.UC,m.dPsiSource,m.Jat[0],m.Jat[1],m.pendingTempSource,m.pendingUCSource,error])
 wp.launch(lg.phase_gradient,shape,[m.g,m.psi,m.tauG_field,grad_new,error])
 thermal.step(m.u,m.psi,m.psi0,m.Temp,m.Grad_Temp,error);m.pendingTempSource.zero_()
 wp.launch(gt_entropy_record,shape,[m.gammaG_field,m.alphaG_field,m.tauG_field,thermal.gamma,thermal.alpha,gt_extrema,gt_hits,m.psi,wp.float64(c['cp_l']),wp.float64(c['cp_s']),wp.float64(c['k_l']*scale),wp.float64(c['k_s']*scale)])
 wp.launch(jh.hc_collide_local,shape,[m.hc,m.psi,m.u,grad_new,m.tauH_field,m.gammaH_field,m.alphaH_field,m.hc_diagnostics,error])
 m.Jat.zero_() # AT inactive; no request or AT collision
 wp.launch(face_flux,nx+1,[m.hc,flux,integral,nx,ny,wp.float64(dx),wp.float64(dt)]);wp.launch(limiter_record,shape,[m.hc_diagnostics,hits,minima])
 wp.launch(ba.stream_H,shape,[m.hc,m.HC,nx,ny]);m.hc,m.HC=m.HC,m.hc
 thermal.recover(m.Temp,m.Grad_Temp,error)
 wp.launch(jh.af_macro,shape,[m.hc,m.psi,m.UC,m.FU,error]);wp.launch(m.hc_gradient,shape,[m.UC,m.Grad_UC])
 wp.launch(ba.tick,1,[clock])
def snapshot():
 p=m.psi.numpy();T=m.Temp.numpy();h=m.hc.numpy();salt=h.sum(2);q=(1-p)/2+c['jfm_delta'];a=salt/q;pp=p.mean(1);cross=np.flatnonzero(pp[:-1]*pp[1:]<0)
 front=float(x[cross[0]]-pp[cross[0]]*dx/(pp[cross[0]+1]-pp[cross[0]])) if len(cross)==1 else None
 boundary=float(thermal.ledger.numpy()[:,:,3].mean(1).sum()*dx)
 heat=float(T.mean(1).sum()*dx-T0-thermal.ledger.numpy()[:,:,:4].sum(2).mean(1).sum()*dx)
 mass=float((h.sum()-mass0)/mass0);budget=float(np.max(abs((salt.mean(1)-initial)*dx+np.diff(integral.numpy()))))
 finite=all(np.isfinite(z).all() for z in [p,T,h,m.g.numpy(),thermal.pop.numpy()]);codes=error.numpy().tolist()
 r=dict(step=done,time=done*dt,front=front,displacement=front-c['s0'] if front is not None else None,
 mass_relative=mass,heat_residual=heat,heat_boundary=boundary,heat_cp_source=float(thermal.ledger.numpy()[:,:,2].mean(1).sum()*dx),heat_latent_source=float(thermal.ledger.numpy()[:,:,0].mean(1).sum()*dx),flux_budget_Linf=budget,H_min=float(h.min()),G_min=float(m.g.numpy().min()),T_population_min=float(thermal.pop.numpy().min()),
 phi_min=float(p.min()),phi_max=float(p.max()),T_min=float(T.min()),T_max=float(T.max()),a_max=float(a.max()),error=codes,
 G_entropy_alpha_deviation=float(gt_extrema.numpy()[:,:,0].max()),G_entropy_gamma_deviation=float(gt_extrema.numpy()[:,:,1].max()),
 T_entropy_alpha_deviation=float(gt_extrema.numpy()[:,:,2].max()),T_entropy_gamma_deviation=float(gt_extrema.numpy()[:,:,3].max()),
 GT_entropy_limiter_frequency=(gt_hits.numpy().sum((0,1))/max(1,done*nx*ny)).tolist(),
 G_collision_count=int(gt_extrema.numpy()[:,:,4].min()),T_collision_count=int(thermal.extrema.numpy()[:,:,6].min()),
 T_entropy_increase_max=float(thermal.ledger.numpy()[:,:,4].max()),
 limiter_frequency=(hits.numpy().sum((0,1))/max(1,done*nx*ny)).tolist(),limiter_minimum=minima.numpy().min((0,1)).tolist(),finite=finite)
 r['healthy']=bool(finite and not any(codes) and h.min()>=0 and q.min()>0 and abs(p).max()<=1.001 and abs(mass)<1e-8 and abs(heat)<1e-8 and budget<1e-8 and r['G_min']>0 and r['T_population_min']>0 and r['G_collision_count']==done and r['T_collision_count']==done)
 # Positive carriers, conserved balances and actual per-cell entropy call counts are checked.
 np.savez_compressed(O/f'snapshot_{done:09d}.npz',x=x,x_face=np.arange(nx+1)*dx,psi=p,T=T,S=salt,q=q,a=a,h=h,g=m.g.numpy(),t=thermal.pop.numpy(),flux=flux.numpy(),flux_integral=integral.numpy(),heat_ledger=thermal.ledger.numpy(),cp=c['cp_l']*(1-p)/2+c['cp_s']*(1+p)/2,conductivity=c['k_l']*(1-p)/2+c['k_s']*(1+p)/2,heat_flux=-(c['k_l']*(1-p)/2+c['k_s']*(1+p)/2)*m.Grad_Temp.numpy()[:,:,0]/dx,temperature_gradient=m.Grad_Temp.numpy()/dx,alpha_G=m.alphaG_field.numpy(),gamma_G=m.gammaG_field.numpy(),alpha_T=thermal.alpha.numpy(),gamma_T=thermal.gamma.numpy(),GT_extrema=gt_extrema.numpy(),T_diagnostics=thermal.diagnostics.numpy(),T_extrema=thermal.extrema.numpy(),gradient_new=grad_new.numpy(),gradient_old=m.Grad_psi.numpy(),Jat=m.Jat.numpy(),tau_H=m.tauH_field.numpy(),diagnostics=m.hc_diagnostics.numpy(),time=done*dt)
 history.append(r);dump(O/'progress.json',r);return r
row=snapshot()
while done<steps and row['healthy']:
 target=min(steps,done+(32 if stage=='preflight' else c['probe']))
 while done<target:
  advance();done+=1
  if error.numpy().any():break
 wp.synchronize();row=snapshot();print(json.dumps(dict(step=done,time=done*dt,healthy=row['healthy'],front=row['front'],wall_seconds=time.time()-start)),flush=True)
complete=done==steps and row['healthy'];dump(O/'result.json',dict(complete=complete,completed_steps=done,history=history,final=row,wall_seconds=time.time()-start,status='COMPLETED_PENDING_REFERENCE' if complete else 'FAILED'))
np.savez_compressed(O/('restart_final.npz' if complete else 'restart_failure.npz'),**{k:z.numpy() for k,z in vars(m).items() if isinstance(z,wp.array)},**{'thermal_'+k:z.numpy() for k,z in vars(thermal).items() if isinstance(z,wp.array)},previous=S.previous.numpy(),midpoint=S.midpoint.numpy(),clock=clock.numpy(),error=error.numpy(),case_json=json.dumps(c))
raise SystemExit(0 if complete else 2)
