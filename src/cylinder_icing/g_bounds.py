"""Preserve the reacted G moment while bounding populations before ordinary streaming."""
import warp as wp
import baseline_solver as m


@wp.kernel
def find_wall_links(mask: wp.array2d(dtype=wp.int32), links: wp.array2d(dtype=wp.int32)):
    i, j = wp.tid()
    bits = int(0)
    if mask[i,j] == 0:
        for k in range(1,9):
            x = wp.clamp(i+m.ei[k,0], 0, m.NX-1)
            y = (j+m.ei[k,1]+m.NY)%m.NY
            if mask[x,y] == 1:
                bits = bits | (1 << k)
    links[i,j] = bits


@wp.kernel
def limit(mask: wp.array2d(dtype=wp.int32), links: wp.array2d(dtype=wp.int32),
          pop: wp.array3d(dtype=wp.float64), phi: wp.array2d(dtype=wp.float64),
          dg: wp.float64, stats: wp.array(dtype=wp.float64), sample: int,
          error: wp.array(dtype=wp.int32)):
    i,j = wp.tid()
    if mask[i,j] == 1:
        return
    total = wp.float64(0.)
    for k in range(9):
        total += pop[i,j,k]
    tol = wp.float64(1.e-13)
    if total < wp.float64(1.)-tol or total > wp.float64(3.)+tol or not wp.isfinite(total):
        wp.atomic_max(error,0,131)
        return
    factor = wp.float64(1.)
    wall = links[i,j]
    for k in range(9):
        w = m.w[k]
        lo = w
        hi = wp.float64(3.)*w
        if (wall & (1 << k)) != 0:
            # The unchanged half-link wall adds this flux on reflection.
            jump = wp.float64(12.)*w*dg*(wp.float64(1.)-phi[i,j])
            hi -= wp.max(jump,wp.float64(0.))
            lo -= wp.min(jump,wp.float64(0.))
        ref = w*total
        diff = pop[i,j,k]-ref
        if pop[i,j,k] > hi and diff > wp.float64(0.):
            factor = wp.min(factor,(hi-ref)/diff)
        if pop[i,j,k] < lo and diff < wp.float64(0.):
            factor = wp.min(factor,(lo-ref)/diff)
    factor = wp.max(wp.float64(0.),factor)
    after = wp.float64(0.)
    change = wp.float64(0.)
    for k in range(9):
        old = pop[i,j,k]
        val = old
        if factor < wp.float64(1.):
            ref = m.w[k]*total
            val = ref + factor*(old-ref)
            pop[i,j,k] = val
        after += val
        change = wp.max(change,wp.abs(val-old))
    residual = wp.abs(after-total)
    if residual > tol or not wp.isfinite(after):
        wp.atomic_max(error,0,132)
    if sample == 1:
        if change > wp.float64(1.e-13):
            wp.atomic_add(stats,0,wp.float64(1.))
        if residual > wp.float64(0.):
            wp.atomic_max(stats,1,residual)


@wp.kernel
def verify(links: wp.array2d(dtype=wp.int32), src: wp.array3d(dtype=wp.float64),
           dst: wp.array3d(dtype=wp.float64), phi: wp.array2d(dtype=wp.float64),
           dg: wp.float64, stats: wp.array(dtype=wp.float64), sample: int,
           error: wp.array(dtype=wp.int32)):
    i,j = wp.tid()
    for a in range(9):
        val = dst[i,j,a]
        w = m.w[a]
        if val < w-wp.float64(1.e-13) or val > wp.float64(3.)*w+wp.float64(1.e-13) or not wp.isfinite(val):
            wp.atomic_max(error,0,133)
        if (links[i,j] & (1 << m.invk[a])) != 0:
            flux = wp.float64(12.)*w*dg*(wp.float64(1.)-phi[i,j])
            residual = wp.abs((val-src[i,j,m.invk[a]])-flux)
            if residual > wp.float64(1.e-13):
                wp.atomic_max(error,0,134)
            if sample == 1 and residual > wp.float64(0.):
                wp.atomic_max(stats,2,residual)
