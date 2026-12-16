"""Observation and fail-before-collision preflight; no population writes."""
import os, importlib
import warp as wp
import baseline_solver as m
import jfm_h_mean_observed as h

@wp.kernel
def preflight(mask:wp.array2d(dtype=wp.int32), strict:int, phi:wp.array2d(dtype=wp.float64),grad:wp.array3d(dtype=wp.float64),pop:wp.array3d(dtype=wp.float64),out:wp.array3d(dtype=wp.float64),error:wp.array(dtype=wp.int32)):
    i,j=wp.tid()
    if mask[i,j]==1: return
    q=h.af_capacity(phi[i,j])
    if q<=wp.float64(0.):
        wp.atomic_max(error,2,90)
        return
    rin=h.af_reference(mask,phi,i,j,1)
    rout=h.af_reference(mask,phi,i,j,0)
    mass=wp.float64(0.)
    rmin=q
    for k in range(9):
        mass+=pop[i,j,k]
        rmin=wp.min(rmin,wp.min(rin[k],rout[k]))
    if strict==0 and mass==wp.float64(0.):
        empty=int(1)
        for k in range(9):
            if pop[i,j,k]!=wp.float64(0.): empty=0
        if empty==1: return
    if mass<=wp.float64(0.):
        wp.atomic_max(error,2,91)
        return
    vx=-wp.float64(.5)*m._fp64_DL*grad[i,j,0]/q
    vy=-wp.float64(.5)*m._fp64_DL*grad[i,j,1]/q
    total=wp.float64(0.)
    minimum=wp.float64(1.)
    for k in range(1,9):
        eu=m.ed[k,0]*vx+m.ed[k,1]*vy
        value=m.w[k]*(wp.float64(1.)+wp.float64(3.)*eu+wp.float64(4.5)*eu*eu-wp.float64(1.5)*(vx*vx+vy*vy))
        total+=value
        minimum=wp.min(minimum,value)
    minimum=wp.min(minimum,wp.float64(1.)-total)
    out[i,j,0]=q
    out[i,j,1]=rmin
    out[i,j,2]=wp.min(rin[0],rout[0])
    out[i,j,3]=minimum*q
    out[i,j,4]=minimum*mass
    out[i,j,5]=minimum-wp.float64(1e-15)
    out[i,j,6]=wp.sqrt(wp.float64(3.)*(vx*vx+vy*vy))
    out[i,j,7]=wp.sqrt(grad[i,j,0]*grad[i,j,0]+grad[i,j,1]*grad[i,j,1])
    if rmin<=q*wp.float64(1e-15):wp.atomic_max(error,2,92)
    if minimum<=wp.float64(1e-15):wp.atomic_max(error,2,93)

@wp.kernel
def accumulate(diag:wp.array3d(dtype=wp.float64),pre:wp.array3d(dtype=wp.float64),gp:wp.array3d(dtype=wp.float64),tp:wp.array3d(dtype=wp.float64),ag:wp.array2d(dtype=wp.float64),at:wp.array2d(dtype=wp.float64),gok:wp.array2d(dtype=wp.float64),u:wp.array3d(dtype=wp.float64),stats:wp.array3d(dtype=wp.float64)):
    i,j=wp.tid()
    stats[i,j,0]=wp.min(stats[i,j,0],diag[i,j,0])
    stats[i,j,1]=wp.min(stats[i,j,1],diag[i,j,11])
    stats[i,j,2]=wp.min(stats[i,j,2],diag[i,j,10])
    stats[i,j,3]=wp.min(stats[i,j,3],pre[i,j,1])
    stats[i,j,4]=wp.min(stats[i,j,4],pre[i,j,2])
    stats[i,j,5]=wp.min(stats[i,j,5],diag[i,j,1])
    stats[i,j,6]=wp.min(stats[i,j,6],diag[i,j,8])
    stats[i,j,7]=wp.min(stats[i,j,7],diag[i,j,6])
    stats[i,j,8]=wp.min(stats[i,j,8],ag[i,j])
    stats[i,j,9]=wp.min(stats[i,j,9],at[i,j])
    for k in range(9):
        stats[i,j,10]=wp.min(stats[i,j,10],gp[i,j,k])
        stats[i,j,11]=wp.min(stats[i,j,11],tp[i,j,k])
    stats[i,j,12]=wp.min(stats[i,j,12],pre[i,j,0])
    stats[i,j,13]=wp.max(stats[i,j,13],pre[i,j,7])
    stats[i,j,14]=wp.max(stats[i,j,14],pre[i,j,6])
    if diag[i,j,1]<wp.float64(1.):stats[i,j,15]+=wp.float64(1.)
    if diag[i,j,8]<wp.float64(1.):stats[i,j,16]+=wp.float64(1.)
    if diag[i,j,6]<wp.float64(1.):stats[i,j,17]+=wp.float64(1.)
    if ag[i,j]<wp.float64(1.):stats[i,j,18]+=wp.float64(1.)
    if at[i,j]<wp.float64(1.):stats[i,j,19]+=wp.float64(1.)
    if gok[i,j]<wp.float64(1.):stats[i,j,20]+=wp.float64(1.)
    stats[i,j,21]=wp.min(stats[i,j,21],pre[i,j,2]/pre[i,j,0])
    stats[i,j,22]=wp.max(stats[i,j,22],wp.sqrt(u[i,j,0]*u[i,j,0]+u[i,j,1]*u[i,j,1]))
    stats[i,j,23]=wp.min(stats[i,j,23],pre[i,j,5])
