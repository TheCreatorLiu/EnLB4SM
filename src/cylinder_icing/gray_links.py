"""Archived F-link reflection, with transverse periodicity and a fixed pipe."""
import warp as wp
import baseline_solver as m

@wp.kernel
def flow_stream(mask: wp.array2d(dtype=wp.int32), fs: wp.array2d(dtype=wp.float64),
                src: wp.array3d(dtype=wp.float64), dst: wp.array3d(dtype=wp.float64)):
    i, j = wp.tid()
    for k in range(9):
        value = src[i,j,k]
        if mask[i,j] == 0:
            ix = wp.clamp(i-m.ei[k,0], 0, m.NX-1)
            jy = (j-m.ei[k,1]+m.NY) % m.NY
            weight = wp.float64(.5)*(fs[i,j]+fs[ix,jy])
            if mask[ix,jy] == 1:
                weight = wp.float64(1.)
            value = weight*src[i,j,m.invk[k]] + (wp.float64(1.)-weight)*src[ix,jy,k]
        dst[i,j,k] = value
