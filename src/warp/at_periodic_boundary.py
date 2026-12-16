"""H interface adaptation: x specular faces, y periodic as in archived benchmark.
Interior formula, lambda, mass/rest budget are identical to V2.
No diffusivity, entropy, reference correction, clipping, or G/T/F modifications.
"""
import warp as wp
import baseline_solver as m
@wp.kernel
def antitrap_xperiodic_yclosed(pop:wp.array3d(dtype=wp.float64),jat:wp.array3d(dtype=wp.float64),diag:wp.array3d(dtype=wp.float64),error:wp.array(dtype=wp.int32)):
    i,j=wp.tid();transfer=m.HV9();requested=wp.float64(0.)
    for a in range(1,9):
        ix=(i+m.ei[a,0]+m.NX)%m.NX;jy=j+m.ei[a,1];rx=False;ry=jy<0 or jy>=m.NY
        ix=wp.clamp(ix,0,m.NX-1);jy=wp.clamp(jy,0,m.NY-1)
        sx=wp.float64(1.);sy=wp.float64(1.)
        if rx:sx=wp.float64(-1.)
        if ry:sy=wp.float64(-1.)
        value=wp.float64(3.)*m.HW[a]*(wp.float64(1.)-m._fp64_k0)*((jat[0,i,j]+sx*jat[0,ix,jy])*wp.float64(m.ei[a,0])+(jat[1,i,j]+sy*jat[1,ix,jy])*wp.float64(m.ei[a,1]))
        if value>wp.float64(0.):transfer[a]=value;requested+=value
    factor=wp.float64(1.)
    if requested>wp.float64(0.):factor=wp.min(wp.float64(1.),pop[i,j,0]*(wp.float64(1.)-wp.float64(9.5367431640625e-7))/requested)
    before=wp.float64(0.)
    for a in range(9):before+=pop[i,j,a]
    rest=wp.float64(0.)
    for a in range(1,9):pop[i,j,a]+=factor*transfer[a];rest+=pop[i,j,a]
    pop[i,j,0]=before-rest
    if pop[i,j,0]<wp.float64(0.) or not wp.isfinite(factor):wp.atomic_max(error,2,17)
    diag[i,j,3]=requested;diag[i,j,4]=factor*requested;diag[i,j,5]=factor
