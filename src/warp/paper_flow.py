"""Pressure MRT exactly following the frozen manuscript Appendix A.
Only hydrodynamics: no changes to archived G/T/H modules.
Force arrays hold acceleration; rho0=1 and lattice dt=dx=1 in this benchmark.
"""
import warp as wp
import baseline_solver as m
assert float(m.dtF)==1.0 and float(m.cF)==1.0 and float(m.PRESSURE_RHO0)==1.0

@wp.func
def kinetic_equilibrium(a:int,ux:wp.float64,uy:wp.float64):
    eu=m._fp64_ed[a,0]*ux+m._fp64_ed[a,1]*uy
    return m._fp64_w[a]*(wp.float64(3.)*eu+wp.float64(4.5)*eu*eu-wp.float64(1.5)*(ux*ux+uy*uy))

@wp.func
def pressure_flow_equilibrium(a:int,p:wp.float64,ux:wp.float64,uy:wp.float64):
    value=wp.float64(3.)*p*m._fp64_w[a]+m._fp64_PRESSURE_RHO0*kinetic_equilibrium(a,ux,uy)
    if a==0:value-=wp.float64(3.)*p
    return value

@wp.func
def discrete_force(a:int,ux:wp.float64,uy:wp.float64,Fx:wp.float64,Fy:wp.float64):
    ef=(m._fp64_ed[a,0]-ux)*Fx+(m._fp64_ed[a,1]-uy)*Fy
    return wp.float64(3.)*m._fp64_PRESSURE_RHO0*ef*(m._fp64_w[a]+kinetic_equilibrium(a,ux,uy))

@wp.func
def pressure_mrt_collision(pop:m.vec9f,p:wp.float64,ux:wp.float64,uy:wp.float64,Fx:wp.float64,Fy:wp.float64):
    eq=m._fp64_vec9f();force=m._fp64_vec9f()
    for a in range(m._fp64_Q):
        eq[a]=pressure_flow_equilibrium(a,p,ux,uy)
        force[a]=discrete_force(a,ux,uy,Fx,Fy)
    tau=wp.float64(.5)+wp.float64(3.)*m._fp64_niuL
    rates=m._fp64_vec9f(wp.float64(1.),wp.float64(1.),wp.float64(1.),wp.float64(1.1),wp.float64(1.2),wp.float64(1.1),wp.float64(1.2),wp.float64(1.)/tau,wp.float64(1.)/tau)
    inc=m._fp64_vec9f()
    for k in range(m._fp64_Q):
        moment=wp.float64(0.);meq=wp.float64(0.);mf=wp.float64(0.)
        for a in range(m._fp64_Q):
            moment+=m._fp64_M[k,a]*pop[a]
            meq+=m._fp64_M[k,a]*eq[a]
            mf+=m._fp64_M[k,a]*force[a]
        inc[k]=-rates[k]*(moment-meq)+m._fp64_dtF*(wp.float64(1.)-wp.float64(.5)*rates[k])*mf
    result=m._fp64_vec9f()
    for a in range(m._fp64_Q):
        value=pop[a]
        for k in range(m._fp64_Q):value+=m._fp64_invM[a,k]/wp.float64(36.)*inc[k]
        result[a]=value
    return result

@wp.kernel
def mrtF_kernel(space:wp.array2d(dtype=wp.int32),rho:wp.array2d(dtype=wp.float64),u:wp.array3d(dtype=wp.float64),BF:wp.array3d(dtype=wp.float64),f:wp.array3d(dtype=wp.float64),pressure:wp.array2d(dtype=wp.float64)):
    i,j=wp.tid()
    if space[i,j]==0:
        pop=m._fp64_vec9f()
        for a in range(m._fp64_Q):pop[a]=f[i,j,a]
        result=pressure_mrt_collision(pop,pressure[i,j],u[i,j,0],u[i,j,1],BF[i,j,0],BF[i,j,1])
        for a in range(m._fp64_Q):f[i,j,a]=result[a]

@wp.kernel
def macro_penalty(space:wp.array2d(dtype=wp.int32),f:wp.array3d(dtype=wp.float64),psi:wp.array2d(dtype=wp.float64),raw:wp.array3d(dtype=wp.float64),total:wp.array3d(dtype=wp.float64),rho:wp.array2d(dtype=wp.float64),u:wp.array3d(dtype=wp.float64),pressure:wp.array2d(dtype=wp.float64),gamma0:wp.float64):
    i,j=wp.tid()
    if space[i,j]==0:
        jx=wp.float64(0.);jy=wp.float64(0.);moving=wp.float64(0.)
        for a in range(m._fp64_Q):
            jx+=f[i,j,a]*m._fp64_ed[a,0];jy+=f[i,j,a]*m._fp64_ed[a,1]
            if a>0:moving+=f[i,j,a]
        r=m._fp64_PRESSURE_RHO0
        gamma_dt=gamma0*wp.float64(.5)*(wp.float64(1.)+psi[i,j])
        denom=wp.float64(1.)+wp.float64(.5)*gamma_dt
        ux=(jx/r+wp.float64(.5)*m._fp64_dtF*raw[i,j,0])/denom
        uy=(jy/r+wp.float64(.5)*m._fp64_dtF*raw[i,j,1])/denom
        rho[i,j]=r;u[i,j,0]=ux;u[i,j,1]=uy
        total[i,j,0]=raw[i,j,0]-gamma_dt/m._fp64_dtF*ux
        total[i,j,1]=raw[i,j,1]-gamma_dt/m._fp64_dtF*uy
        pressure[i,j]=wp.float64(3.)/wp.float64(5.)*(moving-wp.float64(2.)/wp.float64(3.)*r*(ux*ux+uy*uy))

@wp.kernel
def initialize_f(p:wp.array2d(dtype=wp.float64),force:wp.array3d(dtype=wp.float64),pop:wp.array3d(dtype=wp.float64)):
    i,j=wp.tid()
    for a in range(m._fp64_Q):
        pop[i,j,a]=pressure_flow_equilibrium(a,p[i,j],wp.float64(0.),wp.float64(0.))-wp.float64(.5)*m._fp64_dtF*discrete_force(a,wp.float64(0.),wp.float64(0.),force[i,j,0],force[i,j,1])
