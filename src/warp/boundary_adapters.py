"""Only official exterior face routing; bulk G/T/H kernels are inherited intact."""
import warp as wp
import baseline_solver as m
import thermal_entropy as te

RIGHT_T = wp.constant(wp.float64(m.PHYSICAL['validation_only']['far_field_temperature_C']))

@wp.kernel
def thermal_stream_faces(src:wp.array3d(dtype=wp.float64),dst:wp.array3d(dtype=wp.float64),
    nx:int,ny:int,periodic:int,wall_side:int,wall_temp:wp.float64,
    ledger:wp.array3d(dtype=wp.float64),error:wp.array(dtype=wp.int32),
    temperature:wp.array2d(dtype=wp.float64),phi:wp.array2d(dtype=wp.float64)):
    i,j=wp.tid()
    for q in range(9):
        ix=i+m.ei[q,0];jy=(j+m.ei[q,1]+ny)%ny
        rx=ix<0 or ix>=nx
        direction=m.reflected_direction(q,rx,False)
        value=src[i,j,q]
        fixed=False;target=wall_temp
        if ix<0 and (wall_side==1 or wall_side==3):fixed=True
        if ix>=nx and (wall_side==2 or wall_side==3):fixed=True;target=RIGHT_T
        if fixed:
            old=value
            diffusivity=te.conductivity(phi[i,j])/te.cp(phi[i,j])
            value+=wp.float64(12.)*te.weight(q)*diffusivity*(target-temperature[i,j])
            ledger[i,j,3]+=value-old
        ix=wp.clamp(ix,0,nx-1)
        dst[ix,jy,direction]=value
        if value<=wp.float64(0.) or not wp.isfinite(value):
            wp.atomic_max(error,1,35)

@wp.kernel
def stream_G(src:wp.array3d(dtype=wp.float64),dst:wp.array3d(dtype=wp.float64),nx:int,ny:int):
    i,j=wp.tid()
    for q in range(9):
        ix=i+m.ei[q,0];jy=(j+m.ei[q,1]+ny)%ny
        direction=m.reflected_direction(q,ix<0 or ix>=nx,False)
        ix=wp.clamp(ix,0,nx-1)
        dst[ix,jy,direction]=src[i,j,q]

@wp.kernel
def stream_H(src:wp.array3d(dtype=wp.float64),dst:wp.array3d(dtype=wp.float64),nx:int,ny:int):
    i,j=wp.tid()
    for q in range(9):
        ix=i+m.ei[q,0];jy=(j+m.ei[q,1]+ny)%ny
        direction=m.reflected_direction(q,ix<0 or ix>=nx,False)
        ix=wp.clamp(ix,0,nx-1)
        dst[ix,jy,direction]=src[i,j,q]

@wp.kernel
def tick(clock:wp.array(dtype=wp.int32)):
    clock[0]+=1

@wp.kernel
def health(phi:wp.array2d(dtype=wp.float64),temp:wp.array2d(dtype=wp.float64),hc:wp.array3d(dtype=wp.float64),
    clock:wp.array(dtype=wp.int32),error:wp.array(dtype=wp.int32),first:wp.array(dtype=wp.int32)):
    i,j=wp.tid()
    bad=not wp.isfinite(phi[i,j]+temp[i,j]) or wp.abs(phi[i,j])>wp.float64(1.1)
    for q in range(9):
        if not wp.isfinite(hc[i,j,q]) or hc[i,j,q]<wp.float64(0.):bad=True
    if bad or error[0]!=0 or error[1]!=0 or error[2]!=0:wp.atomic_min(first,0,clock[0])
