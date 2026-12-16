"""Cell-centred AFiD volume drag with Guo half-force implicit recovery; FP64."""
import warp as wp
import baseline_solver as m

@wp.kernel
def macro_penalty(space:wp.array2d(dtype=wp.int32),f:wp.array3d(dtype=wp.float64),psi:wp.array2d(dtype=wp.float64),raw:wp.array3d(dtype=wp.float64),total:wp.array3d(dtype=wp.float64),rho:wp.array2d(dtype=wp.float64),u:wp.array3d(dtype=wp.float64),pressure:wp.array2d(dtype=wp.float64),gamma0:wp.float64):
    i,j=wp.tid()
    if space[i,j]==0:
        jx=wp.float64(0.);jy=wp.float64(0.)
        for q in range(9):
            jx+=f[i,j,q]*m._fp64_ed[q,0];jy+=f[i,j,q]*m._fp64_ed[q,1]
        solid=wp.float64(.5)*(wp.float64(1.)+psi[i,j])
        gamma=gamma0*solid
        r=m._fp64_PRESSURE_RHO0;denom=wp.float64(1.)+wp.float64(.5)*gamma
        ux=(jx+wp.float64(.5)*m._fp64_dtF*raw[i,j,0])/r/denom
        uy=(jy+wp.float64(.5)*m._fp64_dtF*raw[i,j,1])/r/denom
        rho[i,j]=r;u[i,j,0]=m._fp64_cF*ux;u[i,j,1]=m._fp64_cF*uy
        total[i,j,0]=raw[i,j,0]-r*gamma/m._fp64_dtF*ux
        total[i,j,1]=raw[i,j,1]-r*gamma/m._fp64_dtF*uy
        moving=wp.float64(0.)
        for q in range(1,9):moving+=f[i,j,q]-m._fp64_w[q]*r
        pressure[i,j]=wp.float64(.6)*(moving-wp.float64(2.)/wp.float64(3.)*r*(ux*ux+uy*uy))
