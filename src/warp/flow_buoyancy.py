"""Native-AFiD buoyancy variable adapter. Pressure MRT and volume drag unchanged."""
import warp as wp
import baseline_solver as m

@wp.kernel
def update_double_buoyancy(phi: wp.array2d(dtype=wp.float64), temp: wp.array2d(dtype=wp.float64), uc: wp.array2d(dtype=wp.float64), force: wp.array3d(dtype=wp.float64), bt: wp.array2d(dtype=wp.float64), bc: wp.array2d(dtype=wp.float64)):
    i,j=wp.tid()
    # temp is the existing T+.5 adapter, Tm=.5: the thermal term is exactly +T.
    a=wp.float64(1.)+(wp.float64(1.)-m._fp64_k0)*uc[i,j]
    bt[i,j]=m._fp64_AY*(-m._fp64_BETA_T*m._fp64_T_SCALE*(temp[i,j]-m._fp64_Tm))
    # Native AFiD uses the liquid extension a, including in diffuse/solid cells.
    # No q_old multiplier and no concentration-datum offset.
    bc[i,j]=m._fp64_AY*m._fp64_BETA_C*m._fp64_Ceq*a
    force[i,j,0]=wp.float64(0.)
    force[i,j,1]=bt[i,j]+bc[i,j]
