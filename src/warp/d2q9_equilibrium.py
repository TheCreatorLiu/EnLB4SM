"""FP64 D2Q9 mass/flux/additional-second-moment interface (not a PDE)."""
import warp as wp
import baseline_solver as m

@wp.func
def equilibrium(q: int, mass: wp.float64, jx: wp.float64, jy: wp.float64,
                pxx: wp.float64, pxy: wp.float64, pyy: wp.float64):
    ex = wp.float64(m.ed[q, 0])
    ey = wp.float64(m.ed[q, 1])
    return wp.float64(m.w[q]) * (mass + wp.float64(3.0)*(ex*jx+ey*jy)
        + wp.float64(4.5)*(ex*ex*pxx+wp.float64(2.0)*ex*ey*pxy+ey*ey*pyy)
        - wp.float64(1.5)*(pxx+pyy))

@wp.kernel
def moment_samples(moments: wp.array2d(dtype=wp.float64), pops: wp.array2d(dtype=wp.float64)):
    i = wp.tid()
    rest = wp.float64(0.0)
    for q in range(1, 9):
        pops[i, q] = equilibrium(q, moments[i, 0], moments[i, 1], moments[i, 2],
                                moments[i, 3], moments[i, 4], moments[i, 5])
        rest += pops[i, q]
    pops[i, 0] = moments[i, 0] - rest
