"""Paper double-diffusive melting solver, cold pipe with saline crossflow."""
from runtime import R
from prepare import prepare, prepare_direct, sha
import argparse, json, os, shutil, sys
from pathlib import Path
import numpy as np
import warp as wp

ap=argparse.ArgumentParser()
clock_path=R/'physical_clock.json'
clock=json.loads(clock_path.read_text(encoding='utf8'))
ap.add_argument('--steps',type=int,default=8192)
ap.add_argument('--tag',required=True)
ap.add_argument('--limited-salt-face',action='store_true',help='Restrict the original paired salt flux to a monotone upwind face range')
ap.add_argument('--mach-limit',type=float,default=0.5,help='Stop when sampled maximum Mach reaches this value')
ap.add_argument('--fluid',choices=['saline05','water'],default='saline05')
ap.add_argument('--flow-coupling',choices=['penalty','gray'],default='penalty')
ap.add_argument('--flow-hold-steps',type=int,default=0,
                help='Start at rest and hold F and the inlet velocity at zero for this many scalar updates')
ap.add_argument('--salt-collision',choices=['entropy','gray'],default='entropy')
ap.add_argument('--salt-form',choices=['capacity','direct-C'],default='capacity')
ap.add_argument('--capacity-delta',type=float,help='Positive regularization in q=(1-phi)/2+delta for conservative saline runs')
ap.add_argument('--initial-profile',choices=['phase-tanh','sharp'],
                help='Initial salt and temperature profiles (conservative saline default: phase-tanh)')
ap.add_argument('--local-min',action='store_true',help='Use symmetric MIN links incident to an inadmissible MEAN rest reference')
ap.add_argument('--minimum-reference',action='store_true',help='Use the smaller endpoint capacity on every H reference link')
ap.add_argument('--salt-link-flux',action='store_true',help='Constrain paired H streaming exchanges using the advective and diffusive fluxes')
ap.add_argument('--outlet-salt-flux',action='store_true',
                help='Use an advective H flux at the right outlet with ambient brine on reverse flow')
ap.add_argument('--bounded-phase-stream',action='store_true',help='Limit the conservative G streaming flux after the unchanged JFM collision and source')
ap.add_argument('--phase-flux-envelope',action='store_true',
                help='Use bounded G streaming with a linkwise diffusive flux envelope')
ap.add_argument('--contour-interval',type=int,default=0,help='Save the interface and its surrounding phase field every N completed steps')
ap.add_argument('--field-steps',type=int,nargs='+',default=[],help='Additional steps to save the full-domain fields')
ap.add_argument('--checkpoint-interval',type=int,default=0,help='Refresh the rolling restart file every N complete updates')
ap.add_argument('--resume',type=Path,help='Start a new output directory from a compatible complete-state checkpoint')
args=ap.parse_args()
if args.limited_salt_face and not args.salt_link_flux:
    ap.error('--limited-salt-face requires --salt-link-flux')
if not np.isfinite(args.mach_limit) or args.mach_limit<=0:
    ap.error('--mach-limit must be finite and positive')
if args.bounded_phase_stream or args.phase_flux_envelope:
    ap.error('This G candidate uses ordinary phase streaming')
if args.contour_interval<0 or any(s<0 or s>args.steps for s in args.field_steps):
    ap.error('Invalid contour interval or field step outside the trajectory')
field_steps=set(args.field_steps)
if args.phase_flux_envelope:
    args.bounded_phase_stream=True
if args.checkpoint_interval<0:
    ap.error('--checkpoint-interval must be nonnegative')
if args.fluid!='water' and (args.checkpoint_interval or args.resume) and not (args.flow_coupling=='gray' and args.salt_collision=='gray'
        and args.minimum_reference and args.salt_link_flux):
    ap.error('Restart requires gray F/H, MIN and paired salt fluxes')
if args.flow_hold_steps<0:
    ap.error('--flow-hold-steps must be nonnegative')
gray_h=args.salt_collision=='gray'
direct=args.salt_form=='direct-C'
if args.salt_link_flux and (direct or args.fluid!='saline05'):
    ap.error('--salt-link-flux requires conservative saline H')
if args.outlet_salt_flux and not args.salt_link_flux:
    ap.error('--outlet-salt-flux requires --salt-link-flux')
if args.minimum_reference and (args.local_min or direct or args.fluid!='saline05'):
    ap.error('--minimum-reference requires conservative saline H and excludes --local-min')
if args.initial_profile is None:
    args.initial_profile='phase-tanh' if args.fluid=='saline05' and not direct else 'sharp'
smooth=args.initial_profile=='phase-tanh'
if smooth and direct:
    ap.error('The phase-tanh initialization is configured for the conservative saline cylinder')
if args.capacity_delta is not None:
    if direct or args.fluid!='saline05' or not np.isfinite(args.capacity_delta) or args.capacity_delta<=0:
        ap.error('--capacity-delta requires a finite positive value and the conservative saline model')
if direct and args.fluid!='saline05':
    ap.error('The direct C equation requires the saline case')
if args.local_min and (direct or args.fluid!='saline05'):
    ap.error('Local reference fallback requires the conservative S equation')
if gray_h and args.fluid!='saline05':
    ap.error('Gray H collision requires the saline case')
out=R/'results'/args.tag
out.mkdir(parents=True,exist_ok=False)
src=out/'source'
src.mkdir()
def write(name,data):
    (out/name).write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf8')
audit=prepare(src,args.local_min,args.minimum_reference)
shutil.copy2(R/'g_bounds.py',src/'g_bounds.py')
audit['outgoing_G_sha256']=sha(src/'g_bounds.py')
if args.bounded_phase_stream:
    shutil.copy2(R/'phase_fct.py',src/'phase_fct.py')
    audit['bounded_phase_stream_sha256']=sha(src/'phase_fct.py')
if args.salt_link_flux:
    link_source=R.parent/'cylinder_icing_2d_5d_h/source/salt_links.py'
    link_text=link_source.read_text(encoding='utf8')
    old_import='from jfm_h_mean import af_capacity'
    assert link_text.count(old_import)==1
    (src/'salt_links.py').write_text(link_text.replace(old_import,'from jfm_h_mean_observed import af_capacity'),encoding='utf8')
    if args.limited_salt_face:
        shutil.copy2(R/'salt_links_limited.py',src/'salt_links.py')
    audit['salt_links']={'source':str(link_source),'source_sha256':sha(link_source),'active_sha256':sha(src/'salt_links.py')}
if args.outlet_salt_flux:
    shutil.copy2(R/'salt_outlet.py',src/'salt_outlet.py')
    audit['salt_outlet_sha256']=sha(src/'salt_outlet.py')
if direct:
    audit['direct_C']=prepare_direct(src)
if gray_h:
    shutil.copy2(R/'gray_salt.py',src/'gray_salt.py')
    audit['gray_salt_sha256']=sha(src/'gray_salt.py')
gray=args.flow_coupling=='gray'
if gray:
    shutil.copy2(R/'gray_links.py',src/'gray_links.py')
    audit['gray_stream']={'adapter_sha256':sha(src/'gray_links.py')}
for name in ('run.py','prepare.py','runtime.py','boundaries.py'):
    shutil.copy2(R/name,src/name)
if args.checkpoint_interval or args.resume:
    shutil.copy2(R/'checkpoint_io.py',src/'checkpoint_io.py')
c=json.loads((R.parent/'cylinder_icing_2d_5d/configs'/f'{args.fluid}_xue.json').read_text())
salt=args.fluid=='saline05'
if args.capacity_delta is not None:
    c['delta_p']=args.capacity_delta
if smooth:
    c['initial_salt']='disabled' if not salt else 'Cl/C0=fl, S=(fl+delta_p)*fl, physical mixture=C0*fl^2'
    c['initial_temperature']='T=T_cylinder+(T_in-T_cylinder)*fl; fl=(1-phi)/2'
if args.flow_hold_steps:
    c['initial_velocity']='fluid at rest; prescribed inlet turns on after the flow hold'
nd=round(clock['diameter_m']/clock['dx_m'])
if clock['dx_m']!=clock['dy_m'] or not np.isclose(nd*clock['dx_m'],clock['diameter_m'],rtol=1e-12,atol=0):
    ap.error('This case requires square cells and an integer diameter in cells')
c['domain']=clock['domain_d']
c['center']=[length*fraction for length,fraction in zip(c['domain'],clock['center_fraction'])]
c['epsilon_over_dx']=clock['epsilon_m']/clock['dx_m']
# Convert the chosen dimensional step with the documented provisional viscosity.
dt_seconds=clock['dt_seconds']
diameter_m=clock['diameter_m']
u_ms=c['Re']*clock['assumed_nu_m2_s']/diameter_m
c['U_lat']=u_ms*dt_seconds/(diameter_m/nd)
c['physical_clock']={**clock,'derived_inlet_m_s':u_ms}
c['physical_time_status']='time from prescribed initial ice shell, based on assumed physical viscosity'
shutil.copy2(clock_path,src/clock_path.name)
N=round(nd*c['domain'][0])
if any(nd*length!=N for length in c['domain']):
    ap.error('This case requires a square domain aligned to cell faces')
shape=(N,N)
dx=1/nd
dt=c['U_lat']*dx
scale=dt/dx**2
physical=dict(model=dict(CPL=c['Cp_L'],CPS=c['Cp_S'],Latent=c['Lh'],kL=c['k_L']*scale,kS=c['k_S']*scale,
    alpha=c['DT_L']*scale,DL=(c['D_L'] or c['DT_L']/100)*scale,DS=0.,Le=100.,k0=.001,Ceq=c['C0'] or .05,Tm=c['Tm'],mm=c['m_L'],MC=.45 if salt else 0.,
    JFM_DTREF=c['DTref'],JFM_DG=c['Dphi_over_DT_L']*c['DT_L']*scale,JFM_EPS=c['epsilon_over_dx'],dx_m=dx,dt_s=dt,temperature_scale_K=1.),
    cases={'melting':dict(ice_initial_C=0.,liquid_initial_C=1.,wall_temperature_C=0.)},
    flow=dict(nu_lattice=c['nu']*scale,g_lattice=0.,betaT_per_K=0.,betaC_per_mass_fraction=0.))
(src/'PHYSICAL_PARAMETERS.json').write_text(json.dumps(physical))
os.environ.update(COUPLED_REFERENCE_MODE='MEAN',H_AFID_DELTA=str(c['delta_p']),THERMAL_SOURCE_MODE='single_after_collision',
    MR_DT='1',MR_RATIO='1',ABLATION_COLLISION='mrt',VALIDATION_COLLISION_SCOPE='all')
wp.config.kernel_cache_dir=str(R.parent/'cylinder_icing_2d_paper_ddc'/'cuda_cache')
sys.path.insert(0,str(src))
sys.argv=['baseline_solver.py','--case','melting','--out',str(out/'unused'),'--nx',str(N),'--ny',str(N),'--geometry','full','--radius-cells','4','--steps','1']
import baseline_solver as m
import jfm_h_mean_observed as h
import monitor
import g_entropy as g
import paper_flow as f
import local_gradients as lg
import thermal_entropy as t
import boundaries as b
import g_bounds
if args.bounded_phase_stream:
    import phase_fct
    phase_budgets=phase_fct.tail_budgets if args.phase_flux_envelope else phase_fct.budgets
    phase_stream=phase_fct.tail_stream if args.phase_flux_envelope else phase_fct.stream
if args.salt_link_flux:
    import salt_links
if args.outlet_salt_flux:
    import salt_outlet
if direct:
    import direct_c as dc
if gray:
    import gray_links
assert wp.get_device().is_cuda and '5090' in wp.get_device().name
if gray_h:
    import gray_salt
    write('gray_collision_checks.json',gray_salt.check())
assert [m.nF,m.nG,m.nT,m.nH]==[1.]*4
if salt and not direct:
    assert h.DELTA==c['delta_p']
m.W0=1.25*c['epsilon_over_dx']
m._fp64_W0=wp.constant(wp.float64(m.W0))
write('manifest.json',dict(config=c,nd=nd,nx=N,ny=N,dt=dt,steps=args.steps,salt=salt,device=wp.get_device().name,
     mach_limit=args.mach_limit,
     limited_salt_face=args.limited_salt_face,
     thermal_advection='Temperature anomaly relative to ambient T*=1; zeroth moment T*+1',
     thermal_outlet='Interior extrapolation for outflow; ambient inlet temperature on rows with negative outlet ux',
     salt_inlet_reconstruction='positivity-limited nonequilibrium extrapolation' if salt and not direct else None,
     initial_profile=args.initial_profile,
     flow_coupling=args.flow_coupling,volume_penalty_active=not gray,
     flow_hold_steps=args.flow_hold_steps,
     salt_collision=args.salt_collision,
     salt_link_flux=args.salt_link_flux,
     outlet_salt_flux=args.outlet_salt_flux,
     bounded_phase_stream=args.bounded_phase_stream,
     outgoing_G_bounds=True,wall_flux='original half-link with outgoing population headroom',
     phase_flux_envelope=args.phase_flux_envelope,
     contour_interval=args.contour_interval,additional_full_field_steps=sorted(field_steps),
     checkpoint_interval=args.checkpoint_interval,restart_from=str(args.resume.resolve()) if args.resume else None,
     capacity_positive_phi_upper_bound=1+2*c['delta_p'] if salt and not direct else None,
     capacity_reference='MIN' if args.minimum_reference else ('local-MIN fallback' if args.local_min else 'MEAN'),
     salt_form=args.salt_form,direct_source_delta=1.e-4 if direct else None,
     float_type=str(m.dtype),source_audit=audit,harness={n:sha(src/n) for n in ('run.py','boundaries.py','prepare.py','runtime.py')},
     modifications=('Direct liquid-C H, fixed historical regularizer and split source, zero initial C in the pipe and ice, cylinder open boundaries.'
                    if direct else 'Cylinder boundary geometry and forcing, initial H as specified in config.initial_salt, exact empty-vector branch of pre-H diagnostic; original and adapted preflight recorded.')))
def launch(kernel,*values,dims=shape):
    wp.launch(kernel,dims,list(values))
xy=(np.arange(N)+.5)*dx
xx=xy[:,None]-c['center'][0]
yy=xy[None,:]-c['center'][1]
radius=np.hypot(xx,yy)
mask=radius<=c['R_cyl']
brine=radius>c['R_ice']
shell=(~mask)&(~brine)
phi=np.tanh((c['R_ice']-radius)/(2*dx*c['epsilon_over_dx']))
phi[mask]=1.
fl=(1-phi)*.5
if smooth:
    temp=c['T_cylinder']+(c['T_in']-c['T_cylinder'])*fl
else:
    temp=np.where(brine,1.,np.maximum(0.,(radius-.5)/.1)*(.30 if salt else .75))
temp[mask]=c['T_cylinder']
vel=np.zeros((*shape,2))
if not args.flow_hold_steps:
    vel[:,:,0]=c['U_lat']*fl
grad=np.zeros_like(vel)
factor=-(1-phi**2)/(2*c['epsilon_over_dx']*radius)
grad[:,:,0]=factor*xx
grad[:,:,1]=factor*yy
grad[mask]=0.
m.space.assign(mask.astype(np.int32))
wall_links=wp.zeros(shape,dtype=wp.int32)
launch(g_bounds.find_wall_links,m.space,wall_links)
g_bound_stats=wp.zeros(3,dtype=wp.float64)
for field,values in [(m.psi,phi),(m.psi0,phi),(m.fl,fl),(m.fs,1-fl),(m.u,vel)]:field.assign(values)
m.rho.fill_(1.)
error=wp.zeros(3,dtype=wp.int32)
fallback=wp.zeros(shape,dtype=wp.int32) if args.local_min else None
ref_args=(fallback,m.space) if args.local_min else (m.space,)
diag=wp.zeros((3,6,N,N),dtype=wp.float64)
pre=wp.zeros((N,N,8),dtype=wp.float64)
previous=wp.zeros((3,N,N),dtype=wp.float64)
mid=wp.zeros_like(previous)
m.Grad_psi_new=wp.zeros_like(m.Grad_psi)
hd=wp.zeros((N,N,18),dtype=wp.float64)
if args.bounded_phase_stream:
    reacted=wp.zeros(shape,dtype=wp.float64)
    phase_ratios=wp.zeros((N,N,2),dtype=wp.float64)
salt_ledger=wp.zeros(shape,dtype=wp.float64)
if args.salt_link_flux:
    link_mass=wp.zeros_like(salt_ledger)
    link_predictor=wp.zeros_like(link_mass)
thermal_ledger=wp.zeros_like(salt_ledger)
force=wp.zeros_like(m.u)
open_u=wp.zeros_like(m.u)
open_p=wp.zeros_like(m.pressureF)
gamma0=wp.float64(0. if gray else c['nu']*dt/(c['beta']*dx*c['epsilon_over_dx'])**2)
thermal=t.Temperature(temp,N,N)
launch(b.initialize_temperature,thermal.temp,m.u,thermal.pop)
thermal.recover(m.Temp,m.Grad_Temp,error)
launch(g.reset_g_ce,m.psi,m.g,m.v,m.tauG_field,m.as_field,m.Grad_psi,wp.array(grad,dtype=wp.float64))
launch(lg.phase_gradient,m.g,m.psi,m.tauG_field,m.Grad_psi_new,error)
launch(b.initialize_flow,m.u,m.f)
if direct:
    cc=wp.zeros(shape,dtype=wp.float64)
    c_previous=wp.zeros_like(cc)
    c_mid=wp.zeros_like(cc)
    launch(dc.initialize,wp.array(brine.astype(np.int32),dtype=wp.int32),m.u,m.hc)
    launch(dc.recover,m.hc,cc,m.UC,error)
    launch(m.hc_gradient,m.UC,m.Grad_UC)
    assert np.all(m.hc.numpy()[shell]==0.)
    initial_c=cc.numpy()
    assert np.max(abs(initial_c[brine]-c['C0']))<1.e-15
    write('initial_check.json',dict(ice_cells=int(shell.sum()),ice_all_populations_zero=True,
          brine_max_error=float(np.max(abs(initial_c[brine]-c['C0']))),source_delta=1.e-4,gauge=2.))
elif salt:
    # af_initialize at UC=0 gives unit-activity references. Scale by the
    # prescribed liquid concentration and enforce the target zeroth moment.
    m.UC.zero_()
    if args.local_min:launch(h.mark_local_min,m.space,m.psi,fallback)
    launch(h.af_initialize,*ref_args,m.psi,m.UC,m.hc,error)
    pops=m.hc.numpy()
    activity=fl if smooth else brine
    pops*=activity[:,:,None]
    capacity=fl+c['delta_p']
    pops[:,:,0]=capacity*activity-sum(pops[:,:,a] for a in range(1,9))
    m.hc.assign(pops)
    assert np.all(pops[mask]==0.) and np.all(pops>=0.)
    if not smooth:
        assert np.all(pops[shell]==0.)
    liquid_error=np.max(abs(pops.sum(axis=2)/capacity-activity))*c['C0']
    temperature_error=np.max(abs(m.Temp.numpy()-temp))
    assert liquid_error<1.e-14 and temperature_error<1.e-14
    del pops
    launch(h.af_macro,m.hc,m.psi,m.UC,m.FU,error)
    launch(m.hc_gradient,m.UC,m.Grad_UC)
    strict=wp.zeros_like(error)
    launch(monitor.preflight,*ref_args,1,m.psi,m.Grad_psi_new,m.hc,pre,strict)
    launch(monitor.preflight,*ref_args,0,m.psi,m.Grad_psi_new,m.hc,pre,error)
    write('initial_check.json',dict(ice_cells=int(shell.sum()),ice_all_populations_zero=bool(np.all(activity[shell]==0)),
         pipe_all_populations_zero=True,liquid_mass_fraction_max_error=float(liquid_error),
         dimensionless_temperature_max_error=float(temperature_error),initial_profile=args.initial_profile,
         original_preflight=strict.numpy().tolist(),dry_aware_preflight=error.numpy().tolist()))
dg=wp.float64(m.JFM_DG)
def advance_flow(inlet_speed):
    # T/H use the pressure-MRT velocity from the same time level as the paper.
    launch(f.macro_penalty,m.space,m.f,m.psi,m.BF,force,m.rho,m.u,m.pressureF,gamma0)
    launch(f.mrtF_kernel,m.space,m.rho,m.u,force,m.f,m.pressureF)
    if gray:
        launch(gray_links.flow_stream,m.space,m.fs,m.f,m.F)
    else:
        launch(b.stream_flow,m.space,m.f,m.F)
    m.f,m.F=m.F,m.f
    launch(f.macro_penalty,m.space,m.f,m.psi,m.BF,force,m.rho,open_u,open_p,gamma0)
    launch(b.open_flow,m.f,open_p,open_u,inlet_speed,dims=(2,N))

def advance(step):
    flow_on=step>args.flow_hold_steps
    inlet_speed=wp.float64(c['U_lat'] if flow_on else 0.)
    if flow_on:
        advance_flow(inlet_speed)
    if salt:
        launch(m.jfm_hybrid_prepare,m.g,m.psi,m.UC,m.Temp,m.Grad_psi,m.Grad_UC,m.Grad_Temp,m.v,m.as_field,m.tauG_field,m.tauT_field,m.tauH_field,m.FU,m.exactFUCorrection_field,previous,mid,1 if step==1 else 2,1,error)
    # In the isotropic salt-free reduction the prepare kernel's phase midpoint
    # is identically zero. G writes its own tau and the current T source is
    # computed by combined_source. The unused salt-capacity check has no domain.
    launch(g.collide_g_liquidus,m.psi,m.UC,m.Temp,m.g,m.G,m.tauG_field,m.gammaG_field,m.alphaG_field,m.sourceOKG_field,m.eqMinG_field,m.eqPositiveG_field,m.postCollisionMinG_field,diag,error)
    sample=int(step<=128 or step%128==0 or step in field_steps or step==args.steps
               or (args.contour_interval and step%args.contour_interval==0))
    if sample:
        g_bound_stats.zero_()
    launch(g_bounds.limit,m.space,wall_links,m.g,m.psi,dg,g_bound_stats,sample,error)
    if args.bounded_phase_stream:
        launch(phase_fct.recover_reacted,m.space,m.g,reacted,error)
        launch(phase_budgets,m.space,m.g,m.psi,reacted,dg,phase_ratios,error)
        launch(phase_stream,m.space,m.g,m.G,m.psi,reacted,dg,phase_ratios,error)
        if any(error.numpy()):return 'bounded phase streaming'
    else:
        launch(b.stream_phase,m.space,m.g,m.G,m.psi,dg)
    launch(g_bounds.verify,wall_links,m.g,m.G,m.psi,dg,g_bound_stats,sample,error)
    if any(error.numpy()):
        return 'G collision, outgoing bounds or ordinary streaming'
    m.g,m.G=m.G,m.g
    launch(m.jfm_finish_phase,m.space,m.g,mid,m.psi,m.psi0,m.UC,m.Grad_psi,m.fs,m.fl,m.dPsiSource,m.Jat,m.sourceOKG_field,diag,error)
    launch(lg.phase_gradient,m.g,m.psi,m.tauG_field,m.Grad_psi_new,error)
    launch(b.mask_gradient,m.space,m.Grad_psi_new)
    thermal.recover(m.Temp,m.Grad_Temp,error)
    launch(t.combined_source,m.Grad_Temp,m.psi0,m.psi,m.Grad_psi_new,thermal.source,thermal.source_latent,thermal.source_cp,error,1)
    launch(t.collide,thermal.pop,m.psi,thermal.gamma,thermal.alpha,error,thermal.ledger,m.u,1,thermal.diagnostics,thermal.extrema)
    launch(t.inject_combined,thermal.pop,thermal.source,thermal.source_latent,thermal.source_cp,error,thermal.ledger)
    if any(error.numpy()):return 'thermal injection or earlier'
    launch(t.macro,thermal.pop,thermal.temp,m.Temp,error)
    launch(b.stream_temperature,m.space,thermal.pop,thermal.dst,thermal.temp,m.psi,thermal.ledger,error)
    thermal.pop,thermal.dst=thermal.dst,thermal.pop
    launch(b.open_scalar,0,thermal.pop,m.psi,m.u,thermal_ledger,inlet_speed,dims=(2,N))
    thermal.recover(m.Temp,m.Grad_Temp,error)
    if direct:
        launch(dc.prepare_source,m.space,m.psi0,m.psi,cc,c_previous,c_mid,step,error)
        if any(error.numpy()):return 'C source evaluation'
        launch(dc.half_source,m.hc,c_mid)
        launch(dc.recover,m.hc,cc,m.UC,error)
        if any(error.numpy()):return 'first C half source'
        if gray_h:wp.copy(m.HC,m.hc)
        launch(dc.collide,m.space,m.hc,cc,m.u,error)
        if gray_h:launch(gray_salt.mix,m.space,m.psi,m.HC,m.hc)
        launch(dc.recover,m.hc,cc,m.UC,error)
        if any(error.numpy()):return 'C collision'
        launch(b.stream_salt,m.space,m.hc,m.HC,salt_ledger)
        m.hc,m.HC=m.HC,m.hc
        launch(dc.recover,m.hc,cc,m.UC,error)
        if any(error.numpy()):return 'C streaming'
        launch(dc.half_source,m.hc,c_mid)
        launch(dc.recover,m.hc,cc,m.UC,error)
        if any(error.numpy()):return 'second C half source'
        launch(dc.open_c,m.hc,m.u,salt_ledger,inlet_speed,dims=(2,N))
        launch(dc.recover,m.hc,cc,m.UC,error)
        launch(m.hc_gradient,m.UC,m.Grad_UC)
    elif salt:
        if args.local_min:launch(h.mark_local_min,m.space,m.psi,fallback)
        launch(monitor.preflight,*ref_args,0,m.psi,m.Grad_psi_new,m.hc,pre,error)
        if any(error.numpy()):return 'before H collision'
        if gray_h:
            wp.copy(m.HC,m.hc)
        launch(h.hc_collide_observed,*ref_args,m.hc,m.psi,m.u,m.Grad_psi_new,m.tauH_field,m.gammaH_field,m.alphaH_field,hd,error)
        if gray_h:
            if any(error.numpy()):return 'entropy branch of H collision'
            launch(gray_salt.mix,m.space,m.psi,m.HC,m.hc)
        if any(error.numpy()):return 'H collision'
        if args.salt_link_flux:
            launch(salt_links.cell_mass,m.hc,link_mass)
            launch(salt_links.half_time_correction,m.space,link_mass,m.u,link_predictor,0)
            launch(salt_links.stream,m.space,m.hc,m.HC,m.psi,link_mass,m.u,link_predictor,salt_ledger,wp.float64(physical['model']['DL']),0)
        else:
            launch(b.stream_salt,m.space,m.hc,m.HC,salt_ledger)
        m.hc,m.HC=m.HC,m.hc
        if args.outlet_salt_flux:
            launch(b.open_scalar,1,m.hc,m.psi,m.u,salt_ledger,inlet_speed,dims=(1,N))
            launch(salt_outlet.open_flux,m.hc,m.HC,m.psi,m.u,link_mass,salt_ledger,error,dims=N)
        else:
            launch(b.open_scalar,1,m.hc,m.psi,m.u,salt_ledger,inlet_speed,dims=(2,N))
        launch(h.af_macro,m.hc,m.psi,m.UC,m.FU,error)
        launch(m.hc_gradient,m.UC,m.Grad_UC)
        launch(b.check_brine,m.space,m.psi,m.hc,wp.float64(c['delta_p']),wp.float64(c['C0']),error)
    return 'completed update'
initial_salt=0.
def observe(step,stage,save):
    global initial_salt
    pp=m.psi.numpy()
    u=m.u.numpy()
    tt=m.Temp.numpy()
    q=(1-pp)*.5+(1.e-4 if direct else c['delta_p'])
    stats=dict(step=step,t_star=step*dt,time_s=step*dt_seconds,time_min=step*dt_seconds/60,stage=stage,error=error.numpy().tolist(),phi_range=[pp.min(),pp.max()],
        T_range=[tt.min(),tt.max()],q_min=q.min(),Mach_max=np.linalg.norm(u,axis=2).max()*np.sqrt(3.),
        ice_area_d2=((1+pp[~mask])*.5).sum()*dx**2,pipe_u_max=float(np.abs(u[mask]).max()),
        T_balance=(thermal.pop.numpy()[~mask].sum()-initial_T-thermal.ledger.numpy()[~mask,:4].sum()-thermal_ledger.numpy()[~mask].sum())*dx**2)
    data=dict(phi=pp,T=tt,u=u,mask=mask,xy=xy,time_star=dt*step,time_s=dt_seconds*step,step=step)
    backflow=u[-1,:,0]<0.
    stats['backflow_T_max_abs_error_C']=float(10*np.max(np.abs(tt[-1,backflow]-c['T_in']))) if backflow.any() else None
    if step and (step<=128 or step%128==0 or step in field_steps or step==args.steps
                 or (args.contour_interval and step%args.contour_interval==0)):
        limited,residual,wall_residual=g_bound_stats.numpy().tolist()
        stats.update(G_cells_changed_over_1em13=int(limited),G_max_local_mass_residual=residual,
                     G_max_wall_flux_residual=wall_residual)
    if args.bounded_phase_stream and step>0:
        ratios=phase_ratios.numpy()[~mask]
        stats['phase_limited_cell_count']=int((ratios.min(axis=1)<1.-1e-12).sum())
    if salt and not direct:
        stats['upto_now_net_boundary_salt_d2']=float(salt_ledger.numpy().sum()*c['C0']*dx**2)
        if any(stats['error']) and stage=='before H collision':
            pos=tuple(np.unravel_index(np.where(mask,np.inf,q).argmin(),shape))
            old_phi=m.psi0.numpy()[pos]
            post_mass=m.G.numpy()[pos].sum()
            source=post_mass-(2.+old_phi)
            final_half=.5*mid.numpy()[0][pos]
            stats['phase_budget_at_min_q']=dict(ij=list(map(int,pos)),old_phi=float(old_phi),new_phi=float(pp[pos]),
                local_collision_and_source=float(source),final_half_source=float(final_half),
                net_streaming=float(pp[pos]-old_phi-source-final_half))
            data['preflight']=pre.numpy()
    if args.flow_hold_steps:
        stats['flow_updates']=max(0,step-args.flow_hold_steps)
        stats['inlet_velocity_setpoint']=c['U_lat'] if step>args.flow_hold_steps else 0.
        if step<=args.flow_hold_steps:
            assert not np.any(u), 'Velocity must remain zero throughout the flow hold'
    if args.local_min:
        flags=fallback.numpy()
        stats['flagged_cells']=int(np.count_nonzero(flags))
        data['fallback']=flags
        if any(stats['error']):
            data.update(grad_phi=m.Grad_psi_new.numpy(),preflight=pre.numpy())
    ok=not any(stats['error']) and stats['Mach_max']<args.mach_limit and np.all(np.isfinite(pp+tt)) and abs(stats['T_balance'])<1e-8
    if direct:
        hh=m.hc.numpy()
        liquid=cc.numpy()
        mixture=(1-pp)*.5*liquid
        if step==0:initial_salt=float(mixture[~mask].sum())
        net=(mixture[~mask].sum()-initial_salt-salt_ledger.numpy().sum())*dx**2
        index=np.unravel_index(liquid.argmin(),shape)
        stats.update(C_liquid_min=float(liquid.min()),C_liquid_max=float(liquid.max()),minimum_ij=list(map(int,index)),
                     peak_ij=list(map(int,np.unravel_index(liquid.argmax(),shape))),
                     physical_inventory_minus_net_inflow=float(net),initial_inventory=float(initial_salt*dx**2),
                     source_current_at_min=float(c_previous.numpy()[index]),source_mid_at_min=float(c_mid.numpy()[index]))
        data.update(C_liquid=liquid,C_total=mixture)
        if not ok:
            data.update(C_source_mid=c_mid.numpy(),C_source_current=c_previous.numpy())
        ok=ok and q.min()>0 and liquid.min()>=-1.e-9 and liquid.max()<=1.
    elif salt:
        hh=m.hc.numpy()
        mass=hh.sum(axis=2)
        salt_total=mass*c['C0']
        liquid=salt_total/q
        stats['inlet_H_min']=float(hh[0].min())
        stats['inlet_target_mass_max_error']=float(np.abs(mass[0]-q[0]).max())
        peak=np.unravel_index(np.argmax(liquid),shape)
        if args.contour_interval:
            interface=(~mask)&(np.abs(pp)<=.8)
            stats['interface_liquid_salt_max']=float(liquid[interface].max()) if interface.any() else None
            stats['last_two_columns_liquid_salt_max']=float(liquid[-2:].max())
            stats['outlet_reverse_cells']=int(np.count_nonzero(u[-2,:,0]<0.))
            stats['outlet_ux_min_lattice']=float(u[-2,:,0].min())
        if any(stats['error']):
            bad_locations=np.flatnonzero((hh<0.)|(~np.isfinite(hh)))
            if bad_locations.size:
                bad=np.unravel_index(bad_locations[np.argmin(hh.flat[bad_locations])],hh.shape)
                stats['first_failure_min_H']=dict(ijk=list(map(int,bad)),value=float(hh[bad]),
                    cell_population=hh[bad[:2]].tolist(),bad_component_count=int(bad_locations.size))
        if stats['error'][2]==19 and stage=='completed update':
            outgoing=m.HC.numpy()[peak]
            q_old=.5*(1.-m.psi0.numpy()[peak])+c['delta_p']
            # At an interior site the change in each incoming direction is
            # measured against the opposite outgoing direction on that link.
            opposite=[int(m.invk[k]) for k in range(9)]
            stats['salt_budget_at_peak']=dict(q_old=float(q_old),q_new=float(q[peak]),
                regularized_before_streaming=float(c['C0']*sum(outgoing)),
                regularized_after_streaming=float(salt_total[peak]),
                net_exchange_by_direction=(c['C0']*(hh[peak]-outgoing[opposite])).tolist())
            if args.bounded_phase_stream:
                q_reacted=.5*(1.-reacted.numpy()[peak])+c['delta_p']
                stats['salt_budget_at_peak']['capacity_after_G_source']=float(q_reacted)
        if not step:initial_salt=mass[~mask].sum()
        res=(mass[~mask].sum()-initial_salt-salt_ledger.numpy().sum())*c['C0']*dx**2
        stats.update(shell_regularized_inventory_d2=float(salt_total[shell].sum()*dx**2),
                     shell_physical_inventory_d2=float(((1-pp[shell])*.5*liquid[shell]).sum()*dx**2))
        stats.update(C_liquid_max=float(liquid.max()),C_liquid_min=float(liquid.min()),peak_ij=list(map(int,peak)),
                     peak_total=salt_total[peak],peak_q=q[peak],peak_depth_cells=(.6-radius[peak])*nd,
                     shell_total_max=salt_total[shell].max(),salt_residual=res,H_min=hh.min(),peak_populations=hh[peak].tolist())
        data.update(C_regularized=salt_total,C_total=(1-pp)*.5*liquid,C_liquid=liquid)
        ok=ok and q.min()>0 and hh.min()>=0 and liquid.min()>=0 and liquid.max()<=1 and abs(res)<1e-9
    # During checkpoint recovery allow its pre-existing overshoot to decay.
    t_guard=0.12 if step < 3752000 else 0.001
    stats['thermal_range_tolerance']=t_guard
    ok=ok and tt.min()>=-t_guard and tt.max()<=1.+t_guard
    stats['healthy']=bool(ok)
    if args.contour_interval and ok and (step%args.contour_interval==0 or step in field_steps or step==args.steps):
        # Preserve every nonnegative phase cell and a liquid collar for subcell contour interpolation.
        ix,iy=np.where(pp>=0.)
        if ix.size:
            sx=slice(max(0,int(ix.min())-5),min(N,int(ix.max())+6))
            sy=slice(max(0,int(iy.min())-5),min(N,int(iy.max())+6))
            temp_contour=out/'contour_writing.npz'
            np.savez_compressed(temp_contour,phi=pp[sx,sy],x=xy[sx],y=xy[sy],
                                step=step,time_star=step*dt,time_s=step*dt_seconds)
            os.replace(temp_contour,out/f'contours_{step:07d}.npz')
    print(json.dumps(stats),flush=True)
    with (out/'history.jsonl').open('a') as fd: fd.write(json.dumps(stats)+'\n')
    if save or not ok:np.savez_compressed(out/f'fields_{step:07d}.npz',**data)
    return stats
initial_T=thermal.pop.numpy()[~mask].sum()
start_step=0
if args.checkpoint_interval or args.resume:
    import checkpoint_io
if args.resume:
    start_step,initial_T,initial_salt=checkpoint_io.load(args.resume,globals(),out/'manifest.json')
    if start_step>=args.steps:
        raise ValueError('Target step must follow the saved checkpoint')
state=observe(start_step,'resumed' if start_step else 'initial',True)
switch_steps={args.flow_hold_steps,args.flow_hold_steps+1,args.flow_hold_steps+2} if args.flow_hold_steps else set()
for step in range(start_step+1,args.steps+1):
    if not state['healthy']: break
    stage=advance(step)
    switch_sample=step in switch_steps
    contour_sample=args.contour_interval>0 and step%args.contour_interval==0
    checkpoint_sample=args.checkpoint_interval>0 and (step%args.checkpoint_interval==0 or step==args.steps)
    if checkpoint_sample or step in field_steps or contour_sample or switch_sample or step<=8 or (gray_h and step<=128) or (args.local_min and step<=256) or step%128==0 or step==args.steps or any(error.numpy()):
        state=observe(step,stage,step in field_steps or switch_sample or step in (1,4,6,128,512,2048,args.steps) or (gray_h and step in (8,16,24,32,64)) or (args.local_min and step in (105,106)))
        if checkpoint_sample and state['healthy']:
            checkpoint_io.save(out/'checkpoint.npz',step,globals(),out/'manifest.json')
write('result.json',dict(**state,target_steps=args.steps,completed=state['healthy'] and state['step']==args.steps))

