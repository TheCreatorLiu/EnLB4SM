"""Read-only diagnostic kernels; no input population or physical field is changed."""
import warp as wp

@wp.kernel
def face_flux(src:wp.array3d(dtype=wp.float64),instant:wp.array(dtype=wp.float64),
              integral:wp.array(dtype=wp.float64),nx:int,ny:int,dx:wp.float64,dt:wp.float64):
    face=wp.tid()
    value=wp.float64(0.)
    if face>0 and face<nx:
        for j in range(ny):
            value+=src[face-1,j,1]+src[face-1,j,5]+src[face-1,j,8]
            value-=src[face,j,3]+src[face,j,6]+src[face,j,7]
        value=value/wp.float64(ny)*dx/dt
    instant[face]=value
    integral[face]+=value*dt

@wp.kernel
def limiter_record(diag:wp.array3d(dtype=wp.float64),hits:wp.array3d(dtype=wp.int64),
                   minima:wp.array3d(dtype=wp.float64)):
    i,j=wp.tid()
    for k in range(3):
        slot=1
        if k==1:slot=6
        elif k==2:slot=5
        v=diag[i,j,slot]
        if v<wp.float64(1.)-wp.float64(1.e-12):hits[i,j,k]+=wp.int64(1)
        minima[i,j,k]=wp.min(minima[i,j,k],v)

@wp.kernel
def gt_entropy_record(gg:wp.array2d(dtype=wp.float64),ag:wp.array2d(dtype=wp.float64),tg:wp.array2d(dtype=wp.float64),
                      gt:wp.array2d(dtype=wp.float64),at:wp.array2d(dtype=wp.float64),ext:wp.array3d(dtype=wp.float64),
                      hits:wp.array3d(dtype=wp.int64),phi:wp.array2d(dtype=wp.float64),cl:wp.float64,cs:wp.float64,kl:wp.float64,ks:wp.float64):
    i,j=wp.tid()
    fs=(wp.float64(1.)+phi[i,j])*wp.float64(.5)
    thermal_tau=wp.float64(.5)+wp.float64(3.)*(kl*(wp.float64(1.)-fs)+ks*fs)/(cl*(wp.float64(1.)-fs)+cs*fs)
    ext[i,j,0]=wp.max(ext[i,j,0],wp.abs(ag[i,j]-wp.float64(1.)))
    ext[i,j,1]=wp.max(ext[i,j,1],wp.abs(gg[i,j]-wp.float64(2.)*tg[i,j]))
    ext[i,j,2]=wp.max(ext[i,j,2],wp.abs(at[i,j]-wp.float64(1.)))
    ext[i,j,3]=wp.max(ext[i,j,3],wp.abs(gt[i,j]-wp.float64(2.)*thermal_tau))
    ext[i,j,4]+=wp.float64(1.)
    if ag[i,j]<wp.float64(1.)-wp.float64(1.e-12):hits[i,j,0]+=wp.int64(1)
    if at[i,j]<wp.float64(1.)-wp.float64(1.e-12):hits[i,j,1]+=wp.int64(1)
