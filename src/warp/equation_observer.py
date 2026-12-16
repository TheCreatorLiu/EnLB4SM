"""Read-only equilibrium positivity, exact existing equilibrium functions, u=0."""
import warp as wp
import g_entropy as ge
import thermal_entropy as te
@wp.kernel
def initial_equilibrium_minima(g:wp.array3d(dtype=wp.float64),t:wp.array3d(dtype=wp.float64),out:wp.array3d(dtype=wp.float64)):
    i,j=wp.tid();mg=wp.float64(0.);mt=wp.float64(0.)
    for k in range(9):mg+=g[i,j,k];mt+=t[i,j,k]
    rg=wp.float64(0.);rt=wp.float64(0.);ming=wp.float64(1e30);mint=wp.float64(1e30)
    for k in range(1,9):
        eg=ge._fp64_d2q9_equilibrium(k,mg,wp.float64(0.),wp.float64(0.),wp.float64(0.),wp.float64(0.),wp.float64(0.))
        et=te._fp64_d2q9_equilibrium(k,mt,wp.float64(0.),wp.float64(0.),wp.float64(0.),wp.float64(0.),wp.float64(0.))
        rg+=eg;rt+=et;ming=wp.min(ming,eg);mint=wp.min(mint,et)
    out[i,j,0]=wp.min(ming,mg-rg);out[i,j,1]=wp.min(mint,mt-rt)
