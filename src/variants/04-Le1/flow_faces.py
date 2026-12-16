"""Benchmark exterior routes, initialization, GPU clock and health records only."""
import warp as wp
import baseline_solver as m
import thermal_entropy as te

@wp.kernel
def stream_f(fs:wp.array2d(dtype=wp.float64),src:wp.array3d(dtype=wp.float64),dst:wp.array3d(dtype=wp.float64)):
    i,j=wp.tid()
    for q in range(9):
        ip=(i+m.ei[q,0]+m.NX)%m.NX;jp=j+m.ei[q,1]
        if jp<0 or jp>=m.NY:
            dst[i,j,m.invk[q]]=src[i,j,q]
        else:
            dst[ip,jp,q]=src[i,j,q]

@wp.kernel
def stream_g(space:wp.array2d(dtype=wp.int32),aa:wp.array2d(dtype=wp.float64),src:wp.array3d(dtype=wp.float64),dst:wp.array3d(dtype=wp.float64)):
    i,j=wp.tid()
    for q in range(9):
        ip=(i+m.ei[q,0]+m.NX)%m.NX;jp=j+m.ei[q,1]
        direction=m.reflected_direction(q,False,jp<0 or jp>=m.NY)
        jp=wp.clamp(jp,0,m.NY-1);a=aa[i,j]
        dst[ip,jp,direction]=(src[i,j,q]-(wp.float64(1.)-a*a)*dst[ip,jp,direction])/(a*a)

@wp.kernel
def stream_t(src:wp.array3d(dtype=wp.float64),dst:wp.array3d(dtype=wp.float64),nx:int,ny:int,periodic:int,wall_side:int,wall_temp:wp.float64,ledger:wp.array3d(dtype=wp.float64),error:wp.array(dtype=wp.int32),temperature:wp.array2d(dtype=wp.float64),phi:wp.array2d(dtype=wp.float64)):
    i,j=wp.tid()
    for q in range(9):
        ip=(i+m.ei[q,0]+nx)%nx;jp=j+m.ei[q,1]
        ry=jp<0 or jp>=ny;direction=m.reflected_direction(q,False,ry)
        value=src[i,j,q]
        if ry:
            target=wall_temp
            if jp>=ny:
                target=wp.float64(-.5)
                if wall_side==3:target=wp.float64(0.)
            old=value
            value+=wp.float64(12.)*te.weight(q)*te.conductivity(phi[i,j])/te.cp(phi[i,j])*(target-temperature[i,j])
            ledger[i,j,3]+=value-old
        jp=wp.clamp(jp,0,ny-1)
        dst[ip,jp,direction]=value
        if not wp.isfinite(value) or value<=wp.float64(0.):
            wp.atomic_max(error,1,35)

@wp.kernel
def stream_h(src:wp.array3d(dtype=wp.float64),dst:wp.array3d(dtype=wp.float64),salt:wp.array2d(dtype=wp.float64),ledger:wp.array2d(dtype=wp.float64),error:wp.array(dtype=wp.int32),bottom:wp.float64,top:wp.float64):
    i,j=wp.tid()
    for q in range(9):
        ip=(i+m.ei[q,0]+m.NX)%m.NX;jp=j+m.ei[q,1]
        ry=jp<0 or jp>=m.NY;direction=m.reflected_direction(q,False,ry)
        value=src[i,j,q]
        if ry:
            target=bottom
            if jp>=m.NY:target=top
            old=value
            value+=wp.float64(12.)*m.HW[q]*wp.float64(m.DL)*(target-salt[i,j])
            ledger[i,j]+=value-old
        jp=wp.clamp(jp,0,m.NY-1);dst[ip,jp,direction]=value
        if not wp.isfinite(value) or value<wp.float64(0.):wp.atomic_max(error,2,18)

@wp.kernel
def salt_macro(pop:wp.array3d(dtype=wp.float64),salt:wp.array2d(dtype=wp.float64)):
    i,j=wp.tid();v=wp.float64(0.)
    for q in range(9):v+=pop[i,j,q]
    salt[i,j]=v

@wp.kernel
def initialize_f(p:wp.array2d(dtype=wp.float64),force:wp.array3d(dtype=wp.float64),pop:wp.array3d(dtype=wp.float64)):
    i,j=wp.tid()
    for q in range(9):
        pop[i,j,q]=m.pressure_flow_equilibrium(q,p[i,j],wp.float64(0.),wp.float64(0.))-wp.float64(1.5)*m.w[q]*(m.ed[q,0]*force[i,j,0]+m.ed[q,1]*force[i,j,1])

@wp.kernel
def force_temperature(t:wp.array2d(dtype=wp.float64),out:wp.array2d(dtype=wp.float64),datum:wp.float64):
    i,j=wp.tid();out[i,j]=t[i,j]+datum

@wp.kernel
def tick(clock:wp.array(dtype=wp.int32)):
    clock[0]+=1

@wp.kernel
def health(clock:wp.array(dtype=wp.int32),error:wp.array(dtype=wp.int32),first:wp.array(dtype=wp.int32),phi:wp.array2d(dtype=wp.float64),temp:wp.array2d(dtype=wp.float64),velocity:wp.array3d(dtype=wp.float64),popf:wp.array3d(dtype=wp.float64),popt:wp.array3d(dtype=wp.float64),poph:wp.array3d(dtype=wp.float64),salt_on:int):
    i,j=wp.tid();bad=not wp.isfinite(phi[i,j]+temp[i,j]+velocity[i,j,0]+velocity[i,j,1])
    bad=bad or wp.abs(phi[i,j])>wp.float64(1.1)
    for q in range(9):
        bad=bad or not wp.isfinite(popf[i,j,q]+popt[i,j,q])
        if salt_on==1:bad=bad or not wp.isfinite(poph[i,j,q]) or poph[i,j,q]<wp.float64(0.)
    if bad or error[0]!=0 or error[1]!=0 or error[2]!=0:wp.atomic_min(first,0,clock[0])
