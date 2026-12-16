import argparse
import csv
import json
import time
from pathlib import Path
import cupy as cp
import numpy as np
from meridian import Meridian, initial, settings, TABLE, FLOW_CUTOFF_MODES


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,required=True)
    stop=parser.add_mutually_exclusive_group()
    stop.add_argument('--steps',type=int)
    stop.add_argument('--end-s',type=float)
    parser.add_argument('--cells',type=int,choices=(120,240),default=120,
                        help='cells across the initial 120 mm ice diameter')
    parser.add_argument('--dt-ms',type=float,choices=(1.,.5,.25),default=1.)
    parser.add_argument('--init-mode',choices=('legacy','sensible','contact'),default='legacy')
    parser.add_argument('--phase-width-mm',type=float,help='physical epsilon of the phase equation and its initial tanh profile (mm)')
    parser.add_argument('--conductive-source',choices=('moments','faces'),default='moments',
                        help='capacity correction from local moments or matched conductive face fluxes')
    parser.add_argument('--flow-cutoff',choices=FLOW_CUTOFF_MODES,default='baseline',
                        help='use f_l=0.9 to gate the selected forces; applies only to momentum')
    parser.add_argument('--buoyancy-weight',choices=('cubic','linear'),default='cubic',
                        help='weight the thermosolutal acceleration by f_l^3 (baseline) or f_l')
    parser.add_argument('--checkpoint-every',type=int,default=0)
    parser.add_argument('--resume',type=Path)
    parser.add_argument('--wt',type=float,choices=tuple(TABLE),default=10.)
    args=parser.parse_args()
    dt=args.dt_ms*.001
    if args.steps is None:
        end=100. if args.end_s is None else args.end_s
        if not np.isfinite(end) or end<=0:
            parser.error('end time must be positive and finite')
        args.steps=round(end/dt)
        if not np.isclose(args.steps*dt,end,rtol=0,atol=1.e-10):
            parser.error('end time must lie on a time step')
    frame_steps=round(10./dt)
    if args.steps<=0 or args.steps%100 or args.checkpoint_every<0 or args.checkpoint_every%100:
        parser.error('steps and checkpoint intervals must be multiples of 100')
    if cp.cuda.runtime.memGetInfo()[0]<1500*2**20:
        raise RuntimeError('Insufficient free GPU memory for separate meridian job')
    c=settings(args.wt,cells=args.cells,dt_s=dt,init_mode=args.init_mode,flow_cutoff=args.flow_cutoff,
               buoyancy_weight=args.buoyancy_weight,phase_width_mm=args.phase_width_mm,
               conductive_source=args.conductive_source)
    args.out.mkdir(exist_ok=False,parents=True)
    (args.out/'config.json').write_text(json.dumps(dict(c,meridian='no swirl, stationary impermeable radial wall at 150 mm'),indent=2))
    step=Meridian(c,cp)
    s=initial(c,cp)
    first=0
    radial_weight=cp.arange(c['shape'][0])[:,None,None]+.5
    initial_mass=float((s['h'].sum(axis=-1)*radial_weight).sum()) if 'h' in s else 0.
    ledger=cp.zeros_like(step.salt_net)
    if args.resume:
        with np.load(args.resume,allow_pickle=False) as ck:
            first=int(ck['step'])
            if first%100 or first>=args.steps or first<0 or str(ck['config'])!=json.dumps(c,sort_keys=True):
                raise ValueError('Checkpoint incompatible with the requested continuation')
            for name,values in s.items():
                values.set(ck[name])
            ledger.set(ck['salt_net'])
            initial_mass=float(ck['initial_mass'])
    b={name:cp.empty_like(value) for name,value in s.items()}
    rings=2.*np.pi*(np.arange(c['shape'][0])+.5)*c['dx_m']**3*1.e6
    stream=cp.cuda.Stream(non_blocking=True)
    cp.cuda.Device().synchronize()
    with stream:
        # Warm caches before graph capture, discard the scratch trajectory.
        step(s,b)
        stream.synchronize()
        if int(step.err.get()[0]):raise RuntimeError('initial collision failed')
        stream.begin_capture()
        step(s,b)
        step(b,s)
        graph=stream.end_capture()
    step.salt_net[:]=ledger
    cp.cuda.Device().synchronize()
    start=time.monotonic()
    with (args.out/'history.csv').open('w',newline='') as file:
        writer=csv.writer(file)
        writer.writerow(['step','time_s','geometric_mL','phase_mL','Ma','Tmin_C','Tmax_C','err','wall_s','salt_balance_rel','phi_min','phi_max','H_min','max_salt_reversal_pp','max_face_div','radial_face_rms_change_lu','max_radial_face_change_lu','wall_normal_face_speed_lu'])
        for n in range(first,args.steps+1,100):
            if n!=first:
                for j in range(50):graph.launch(stream)
            stream.synchronize()
            phi=cp.sum(s['g'],axis=-1)-2.
            temp=36.*(cp.sum(s['t'],axis=-1)-1.)-16.
            count=cp.count_nonzero(phi>=0.,axis=(1,2)).get()
            phase=(.5*(1.+phi)).sum(axis=(1,2)).get()
            ma=float(cp.sqrt(3.*(step.u**2).sum(axis=-1).max()))
            tmin,tmax=float(temp.min()),float(temp.max())
            err=int(step.err.get()[0])
            hmass=s['h'].sum(axis=-1) if 'h' in s else cp.zeros_like(phi)
            salt_rel=float(((radial_weight*hmass).sum()-step.salt_net.sum()-initial_mass)/initial_mass) if 'h' in s else 0.
            pmin,pmax=map(float,(phi.min(),phi.max()))
            hmin=float(s['h'].min()) if 'h' in s else 0.
            fl=.5*(1.-phi[:,0,:])
            salt=args.wt*hmass[:,0,:]/(fl+c['delta'])
            reversal=0.
            for k in ((0,1) if 'h' in s else ()):
                a=cp.moveaxis(salt,k,0)
                wet=cp.moveaxis(fl>=.5,k,0)
                d=cp.diff(a,axis=0)
                active=(d[:-1]*d[1:]<0)&wet[:-2]&wet[1:-1]&wet[2:]
                reversal=max(reversal,float(cp.where(active,cp.minimum(abs(d[:-1]),abs(d[1:])),0.).max()))
            div=float(cp.abs(step.face_check[...,1]).max())
            correction=step.face_check[...,0]
            rms=float(cp.sqrt(cp.mean(correction**2)))
            max_change=float(cp.abs(correction).max())
            wall_speed=float(cp.abs(correction[-1]+step.u[-1,:,:,0]).max())
            writer.writerow([n,n*c['dt_s'],rings@count,rings@phase,ma,tmin,tmax,err,time.monotonic()-start,salt_rel,pmin,pmax,hmin,reversal,div,rms,max_change,wall_speed])
            file.flush()
            if n%1000==0:print(n,round(rings@count,3),ma,tmin,tmax,flush=True)
            if (err or not np.isfinite([ma,tmin,tmax,salt_rel,pmin,pmax,hmin]).all() or ma>=.30
                    or tmax>20.5 or tmin< -16.5 or abs(salt_rel)>1.e-10 or hmin<0.
                    or pmin< -1.-1.e-11 or pmax>1.+1.e-11 or reversal>5. or div>1.e-12 or wall_speed>1.e-14):
                idx=np.unravel_index(int(cp.argmax((step.u**2).sum(axis=-1))),phi.shape)
                np.savez_compressed(args.out/'alarm.npz',phi=phi.get(),t=temp.get(),u=step.u.get(),**({'h':s['h'].get()} if 'h' in s else {}))
                raise RuntimeError(f'Alarm step={n} kernel={err} Ma={ma} peak={idx} T=[{tmin},{tmax}]')
            if n==args.steps or n%frame_steps==0:
                np.savez_compressed(args.out/f'fields_{n:06d}.npz',phi=phi.get()[:,0,:],T_C=temp.get()[:,0,:],
                     velocity=step.u.get()[:,0,:,:],salt=salt.get()/100.)
            if args.checkpoint_every and (n%args.checkpoint_every==0 or n==args.steps):
                tmp=args.out/'checkpoint.pending.npz'
                np.savez(tmp,step=n,config=json.dumps(c,sort_keys=True),initial_mass=initial_mass,
                         salt_net=step.salt_net.get(),**{k:v.get() for k,v in s.items()})
                tmp.replace(args.out/'checkpoint.npz')
    (args.out/'completed.json').write_text(json.dumps({'validated_steps':args.steps,'wall_s':time.monotonic()-start}))


if __name__=='__main__':
    main()
