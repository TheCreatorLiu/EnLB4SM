"""Independent conservative FVM for the actual three-entropy G/T/H PDEs.
No LBM imports, clipping or retries.
The existing entropy G drive uses liquid C=Ceq*S/q, matching its executed kernel.
"""
from pathlib import Path
import json,sys,os,time,hashlib,socket
import numpy as np
from scipy.linalg import solve_banded
R=Path(__file__).resolve().parent
def clean(v):
 if isinstance(v,float) and not np.isfinite(v):return None
 if isinstance(v,dict):return {k:clean(z) for k,z in v.items()}
 if isinstance(v,list):return [clean(z) for z in v]
 return v
def dump(p,v):p.write_text(json.dumps(clean(v),indent=2,allow_nan=False),encoding='utf8')
def matrix(n,D,dt,dx,hot=False):
 z=D*dt/dx**2;A=np.zeros((3,n));A[1]=1+2*z;A[0,1:]=-z;A[2,:-1]=-z
 A[1,0]=1+(3 if hot else 1)*z;A[1,-1]=1+z;return A
def run(c,spec,O):
 n=spec['N'];dx=1/n;steps=round(c['final_time']/spec['dt']);dt=c['final_time']/steps;x=(np.arange(n)+.5)*dx
 p=-np.tanh((x-c['s0'])/c['width']);T=np.full(n,c['initial_temperature']);q=lambda v:(1-v)/2+c['jfm_delta']
 S=q(p)*c['a0'];initial=S.copy();mass0=S.sum()*dx;T0=T.sum()*dx;p0=p.sum()*dx;boundary=0.;integral=np.zeros(n+1);J=np.zeros(n+1)
 heat_accum=0.;heat_flux=np.zeros(n+1);AG=matrix(n,c['DG'],dt,dx);history=[];snapshots=[];start=time.time();good=True
 for j in range(steps+1):
  a=S/q(p);cross=np.flatnonzero(p[:-1]*p[1:]<0);front=float(x[cross[0]]-p[cross[0]]*dx/(p[cross[0]+1]-p[cross[0]])) if len(cross)==1 else None
  mass=float((S.sum()*dx-mass0)/mass0);heat=float(heat_accum-boundary)
  budget=float(np.max(abs((S-initial)*dx+np.diff(integral))))
  good=bool(all(np.isfinite(z).all() for z in [p,T,S]) and S.min()>=0 and q(p).min()>0 and abs(p).max()<=1.001 and abs(mass)<1e-8 and abs(heat)<1e-8 and budget<1e-8)
  if j%max(1,steps//100)==0 or j==steps or not good:
   v=dict(step=j,time=j*dt,front=front,displacement=front-c['s0'] if front is not None else None,mass_relative=mass,heat_residual=heat,heat_boundary=boundary,flux_budget_Linf=budget,psi_min=float(p.min()),psi_max=float(p.max()),S_min=float(S.min()),T_min=float(T.min()),T_max=float(T.max()),a_max=float(a.max()),healthy=good)
   history.append(v);dump(O/'progress.json',v)
   np.savez_compressed(O/f'snapshot_{j:09d}.npz',x=x,x_face=np.arange(n+1)*dx,psi=p,T=T,S=S,q=q(p),a=a,flux=J,flux_integral=integral,heat_flux=heat_flux,cp=c['cp_l']*(1-p)/2+c['cp_s']*(1+p)/2,conductivity=c['k_l']*(1-p)/2+c['k_s']*(1+p)/2,time=j*dt)
  if not good or j==steps:break
  old=p.copy();theta=(T-c['Tm']-c['mm']*c['Ceq']*(S/q(old)))/c['DTREF']
  reaction=c['DG']/(2*c['epsilon']**2)*(old-old**3-theta*(1-old**2))
  p=solve_banded((1,1),AG,old+dt*reaction,check_finite=False)
  delta=p-old;cp=c['cp_l']*(1-p)/2+c['cp_s']*(1+p)/2
  k=c['k_l']*(1-p)/2+c['k_s']*(1+p)/2;kface=.5*(k[:-1]+k[1:]);f=dt/dx**2
  AT=np.zeros((3,n));AT[1]=cp;AT[1,:-1]+=f*kface;AT[1,1:]+=f*kface
  AT[0,1:]=-f*kface;AT[2,:-1]=-f*kface;AT[1,0]+=2*f*k[0]
  Told=T.copy();rhs=cp*Told+c['latent']/2*delta;rhs[0]+=2*f*k[0]*c['wall_temperature']
  T=solve_banded((1,1),AT,rhs,check_finite=False)
  heat_flux=np.zeros(n+1);heat_flux[1:-1]=-kface*np.diff(T)/dx;heat_flux[0]=2*k[0]*(c['wall_temperature']-T[0])/dx
  heat_accum+=float(np.sum(cp*(T-Told)-c['latent']/2*delta)*dx)
  boundary+=heat_flux[0]*dt
  pf=(p[:-1]+p[1:])/2;oldpf=(old[:-1]+old[1:])/2;qn=q(p)
  B=c['D_l']*((1-pf)/2+c['jfm_delta'])
  normal=np.sign(np.diff(old)/dx)
  C=np.zeros_like(pf) # No anti-trapping in current JFM equation
  left=(B/dx+np.maximum(C,0))/qn[:-1];right=(-B/dx+np.minimum(C,0))/qn[1:]
  A=np.zeros((3,n));A[1]=1;f=dt/dx;A[1,:-1]+=f*left;A[1,1:]-=f*right;A[0,1:]=f*right;A[2,:-1]=-f*left
  S=solve_banded((1,1),A,S,check_finite=False);a=S/qn
  J=np.zeros(n+1);J[1:-1]=-B*np.diff(a)/dx+np.maximum(C,0)*a[:-1]+np.minimum(C,0)*a[1:];integral+=J*dt
 complete=good and j==steps
 np.savez_compressed(O/('fields.npz' if complete else 'failure.npz'),x=x,x_face=np.arange(n+1)*dx,psi=p,T=T,S=S,q=q(p),a=S/q(p),flux=J,flux_integral=integral,heat_flux=heat_flux,cp=c['cp_l']*(1-p)/2+c['cp_s']*(1+p)/2,conductivity=c['k_l']*(1-p)/2+c['k_s']*(1+p)/2,time=j*dt)
 dump(O/'result.json',dict(complete=complete,status='COMPLETED_REQUIRES_CONVERGENCE' if complete else 'FAILED',N=n,dt=dt,steps=steps,completed_steps=j,history=history,wall_seconds=time.time()-start,normal='continuum; no lattice cutoff',job=os.environ.get('SLURM_JOB_ID', 'local'),node=socket.gethostname()))
 return complete
if __name__=='__main__':
 spec=json.loads((R/'REFERENCE_RUNS.json').read_text())[int(sys.argv[1])]
 assert not spec['reuse'],'This material-property case requires fresh reference data'
 c=json.loads((R/'CASES.json').read_text())[str(spec['Le'])]
 O=R/'reference'/spec['name'];O.mkdir(parents=True,exist_ok=False)
 dump(O/'manifest.json',dict(case=c,spec=spec,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),independent_of_LBM=True,node=socket.gethostname(),Slurm_job=os.environ.get('SLURM_JOB_ID', 'local'),array_index=os.environ.get('SLURM_ARRAY_TASK_ID'),python=sys.version,NumPy=np.__version__))
 raise SystemExit(0 if run(c,spec,O) else 2)
