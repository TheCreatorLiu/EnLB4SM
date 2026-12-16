"""Cylinder mask and open x / periodic y boundary adapters, FP64.

F uses the pressure equilibrium defined by the retained paper_flow module.
The fixed cylinder is excluded from all inventories. H links bounce back;
no salt is removed or reset in physical cells. G cylinder nodes never evolve.
"""
import warp as wp
import baseline_solver as m
import paper_flow as f
import thermal_entropy as t
from d2q9_equilibrium import equilibrium
from jfm_h_mean_observed import af_capacity

@wp.kernel
def initialize_flow(velocity:wp.array3d(dtype=wp.float64),pop:wp.array3d(dtype=wp.float64)):
    i,j=wp.tid()
    for a in range(9):pop[i,j,a]=f.pressure_flow_equilibrium(a,wp.float64(0.),velocity[i,j,0],velocity[i,j,1])

@wp.kernel
def initialize_temperature(temp:wp.array2d(dtype=wp.float64),vel:wp.array3d(dtype=wp.float64),pop:wp.array3d(dtype=wp.float64)):
    i,j=wp.tid();T=temp[i,j];ux=vel[i,j,0];uy=vel[i,j,1]
    rest=wp.float64(0.)
    for a in range(1,9):
        anomaly=T-wp.float64(1.)
        value=equilibrium(a,T+wp.float64(1.),anomaly*ux,anomaly*uy,anomaly*ux*ux,anomaly*ux*uy,anomaly*uy*uy)
        pop[i,j,a]=value;rest+=value
    pop[i,j,0]=T+wp.float64(1.)-rest

@wp.kernel
def stream_flow(mask:wp.array2d(dtype=wp.int32),src:wp.array3d(dtype=wp.float64),dst:wp.array3d(dtype=wp.float64)):
    i,j=wp.tid()
    for a in range(9):
        value=wp.float64(0.)
        if mask[i,j]==0:
            ix=wp.clamp(i-m.ei[a,0],0,m.NX-1);jy=(j-m.ei[a,1]+m.NY)%m.NY
            value=src[ix,jy,a]
            if mask[ix,jy]==1:value=src[i,j,m.invk[a]]
        dst[i,j,a]=value

@wp.kernel
def open_flow(pop:wp.array3d(dtype=wp.float64),pressure:wp.array2d(dtype=wp.float64),vel:wp.array3d(dtype=wp.float64),uin:wp.float64):
    side,j=wp.tid();i=int(0);ii=int(1)
    if side==1:i=m.NX-1;ii=m.NX-2
    p=pressure[ii,j];ux=uin;uy=wp.float64(0.)
    if side==1:p=wp.float64(0.);ux=vel[ii,j,0];uy=vel[ii,j,1]
    for a in range(9):
        pop[i,j,a]=f.pressure_flow_equilibrium(a,p,ux,uy)+pop[ii,j,a]-f.pressure_flow_equilibrium(a,pressure[ii,j],vel[ii,j,0],vel[ii,j,1])

@wp.kernel
def stream_phase(mask:wp.array2d(dtype=wp.int32),src:wp.array3d(dtype=wp.float64),dst:wp.array3d(dtype=wp.float64),phi:wp.array2d(dtype=wp.float64),diffusivity:wp.float64):
    i,j=wp.tid()
    for a in range(9):
        ix=wp.clamp(i-m.ei[a,0],0,m.NX-1);jy=(j-m.ei[a,1]+m.NY)%m.NY
        value=src[ix,jy,a]
        if mask[i,j]==1:
            value=wp.float64(3.)*m.w[a]
        elif mask[ix,jy]==1:
            # Half-link Dirichlet diffusive flux to the wall (phi_wall=1).
            # D2Q9 lattice Laplacian gives 6*w*D on a full link.
            reflected=src[i,j,m.invk[a]]
            value=reflected+wp.float64(12.)*m.w[a]*diffusivity*(wp.float64(1.)-phi[i,j])
        if i==0:value=m.w[a] # liquid phase plus gauge = 1
        if i==m.NX-1:value=src[m.NX-2,j,a]
        dst[i,j,a]=value

@wp.kernel
def check_brine(mask:wp.array2d(dtype=wp.int32),phi:wp.array2d(dtype=wp.float64),hc:wp.array3d(dtype=wp.float64),delta:wp.float64,c0:wp.float64,error:wp.array(dtype=wp.int32)):
    i,j=wp.tid()
    if mask[i,j]==0:
        q=(wp.float64(1.)-phi[i,j])*wp.float64(0.5)+delta
        mass=wp.float64(0.)
        for a in range(9):
            mass+=hc[i,j,a]
        if q<=wp.float64(0.) or not wp.isfinite(q+mass):
            wp.atomic_max(error,2,18)
        elif c0*mass>q or mass<wp.float64(0.):
            wp.atomic_max(error,2,19)

@wp.func
def phase_link_reference(mask:wp.array2d(dtype=wp.int32),phi:wp.array2d(dtype=wp.float64),i:int,j:int,direction:int,D:wp.float64):
    # Incoming and outgoing references have the same cell mass. Their difference
    # across an interior link gives the physical 6*w*D*(phi_i-phi_j) net flux.
    ref=m.vec9f()
    p=phi[i,j]
    coefficient=wp.float64(.5)-wp.float64(direction)*wp.float64(3.)*D
    moving=wp.float64(0.)
    for k in range(1,9):
        ix=wp.clamp(i+direction*m.ei[k,0],0,m.NX-1)
        jy=(j+direction*m.ei[k,1]+m.NY)%m.NY
        other=phi[ix,jy]
        if mask[ix,jy]==1:
            other=wp.float64(2.)-p
        ref[k]=m.w[k]*(wp.float64(2.)+p+coefficient*(other-p))
        moving+=ref[k]
    ref[0]=wp.float64(2.)+p-moving
    return ref

@wp.kernel
def balance_phase_links(mask:wp.array2d(dtype=wp.int32),phi:wp.array2d(dtype=wp.float64),pop:wp.array3d(dtype=wp.float64),D:wp.float64,initialize:int,error:wp.array(dtype=wp.int32)):
    i,j=wp.tid()
    if mask[i,j]==0:
        incoming=phase_link_reference(mask,phi,i,j,-1,D)
        if initialize==1:
            for k in range(9):
                pop[i,j,k]=incoming[k]
        else:
            outgoing=phase_link_reference(mask,phi,i,j,1,D)
            eq=m.vec9f()
            mass=wp.float64(2.)+phi[i,j]
            moving=wp.float64(0.)
            for k in range(1,9):
                eq[k]=m.w[k]*mass
                moving+=eq[k]
            eq[0]=mass-moving
            reference_post,gamma,alpha,ghost,valid=m.original_transport_collision(incoming,eq,wp.float64(.5)+wp.float64(3.)*D)
            correction_sum=wp.float64(0.)
            for k in range(1,9):
                correction=outgoing[k]-reference_post[k]
                pop[i,j,k]+=correction
                correction_sum+=correction
                if not wp.isfinite(pop[i,j,k]) or pop[i,j,k]<=wp.float64(0.):
                    wp.atomic_max(error,0,81)
            pop[i,j,0]-=correction_sum
            if valid==0 or not wp.isfinite(pop[i,j,0]) or pop[i,j,0]<=wp.float64(0.):
                wp.atomic_max(error,0,81)

@wp.kernel
def phase_recover(mask:wp.array2d(dtype=wp.int32),pop:wp.array3d(dtype=wp.float64),phi:wp.array2d(dtype=wp.float64),old:wp.array2d(dtype=wp.float64),solid:wp.array2d(dtype=wp.float64),liquid:wp.array2d(dtype=wp.float64)):
    i,j=wp.tid();old[i,j]=phi[i,j]
    if mask[i,j]==0:
        mass=wp.float64(0.)
        for a in range(9):mass+=pop[i,j,a]
        phi[i,j]=mass-wp.float64(2.)
    solid[i,j]=wp.float64(.5)*(wp.float64(1.)+phi[i,j])
    liquid[i,j]=wp.float64(.5)*(wp.float64(1.)-phi[i,j])

@wp.kernel
def stream_temperature(mask:wp.array2d(dtype=wp.int32),src:wp.array3d(dtype=wp.float64),dst:wp.array3d(dtype=wp.float64),temp:wp.array2d(dtype=wp.float64),phi:wp.array2d(dtype=wp.float64),ledger:wp.array3d(dtype=wp.float64),error:wp.array(dtype=wp.int32)):
    i,j=wp.tid()
    for a in range(9):
        value=t.weight(a)
        if mask[i,j]==0:
            ix0=i-m.ei[a,0];ix=wp.clamp(ix0,0,m.NX-1);jy=(j-m.ei[a,1]+m.NY)%m.NY
            value=src[ix,jy,a]
            if ix0<0 or ix0>=m.NX:
                ledger[i,j,3]+=value-src[i,j,m.invk[a]]
            elif mask[ix,jy]==1:
                # Retain the existing full-source thermal wall formula.
                base=src[i,j,m.invk[a]]
                value=base-wp.float64(12.)*t.weight(a)*t.conductivity(phi[i,j])/t.cp(phi[i,j])*temp[i,j]
                ledger[i,j,3]+=value-base
        dst[i,j,a]=value
        if value<=wp.float64(0.) or not wp.isfinite(value):wp.atomic_max(error,1,35)

@wp.kernel
def stream_salt(mask:wp.array2d(dtype=wp.int32),src:wp.array3d(dtype=wp.float64),dst:wp.array3d(dtype=wp.float64),ledger:wp.array2d(dtype=wp.float64)):
    i,j=wp.tid()
    for a in range(9):
        value=src[i,j,a]
        if mask[i,j]==0:
            ix0=i-m.ei[a,0];ix=wp.clamp(ix0,0,m.NX-1);jy=(j-m.ei[a,1]+m.NY)%m.NY
            value=src[ix,jy,a]
            if mask[ix,jy]==1:value=src[i,j,m.invk[a]]
            if ix0<0 or ix0>=m.NX:ledger[i,j]+=value-src[i,j,m.invk[a]]
        dst[i,j,a]=value

@wp.kernel
def open_scalar(kind:int,pop:wp.array3d(dtype=wp.float64),phi:wp.array2d(dtype=wp.float64),vel:wp.array3d(dtype=wp.float64),ledger:wp.array2d(dtype=wp.float64),uin:wp.float64):
    side,j=wp.tid();i=int(0);ii=int(1)
    if side==1:i=m.NX-1;ii=m.NX-2
    mi=wp.float64(0.)
    for a in range(9):mi+=pop[ii,j,a]
    target=mi;carrier=mi;ux=vel[ii,j,0];uy=vel[ii,j,1]
    if kind==0:carrier=mi-wp.float64(2.)
    if side==0:
        target=wp.float64(2.);carrier=wp.float64(0.);ux=uin;uy=wp.float64(0.)
        if kind==1:target=af_capacity(phi[i,j]);carrier=target
    elif kind==0 and vel[i,j,0]<wp.float64(0.):
        # Backflow comes from the same ambient brine reservoir as the inlet:
        # T*=1, thermal population mass T*+SHIFT=2. Keep the face velocity.
        target=wp.float64(2.)
        carrier=wp.float64(0.)
        ux=vel[i,j,0]
        uy=vel[i,j,1]
    rest=wp.float64(0.);before=wp.float64(0.)
    # Equilibrium at the interior first moment; nonequilibrium extrapolation.
    ci=mi
    if kind==0:ci=mi-wp.float64(2.)
    for a in range(9):before+=pop[i,j,a]
    for a in range(1,9):
        targeteq=equilibrium(a,target,carrier*ux,carrier*uy,carrier*ux*ux,carrier*ux*uy,carrier*uy*uy)
        insideeq=equilibrium(a,mi,ci*vel[ii,j,0],ci*vel[ii,j,1],ci*vel[ii,j,0]*vel[ii,j,0],ci*vel[ii,j,0]*vel[ii,j,1],ci*vel[ii,j,1]*vel[ii,j,1])
        value=targeteq+pop[ii,j,a]-insideeq
        pop[i,j,a]=value;rest+=value
    pop[i,j,0]=target-rest
    if kind==1 and side==0:
        # The extrapolated vector already sums to target. Blend only if a
        # component reaches zero, using the fixed inlet equilibrium as anchor.
        needs_limit=False
        for a in range(9):
            if pop[i,j,a]<=wp.float64(0.):
                needs_limit=True
        if needs_limit:
            anchor=m.vec9f()
            moving=wp.float64(0.)
            for a in range(1,9):
                anchor[a]=equilibrium(a,target,target*uin,wp.float64(0.),target*uin*uin,wp.float64(0.),wp.float64(0.))
                moving+=anchor[a]
            anchor[0]=target-moving
            fraction=wp.float64(1.)
            for a in range(9):
                if pop[i,j,a]<=wp.float64(0.):
                    fraction=wp.min(fraction,anchor[a]/(anchor[a]-pop[i,j,a]))
            # Stay just inside the admissible interval in FP64, including
            # when direction zero is subsequently recovered by subtraction.
            fraction*=wp.float64(0.9999999999999858)
            moving=wp.float64(0.)
            for a in range(1,9):
                pop[i,j,a]=anchor[a]+fraction*(pop[i,j,a]-anchor[a])
                moving+=pop[i,j,a]
            pop[i,j,0]=target-moving
    ledger[i,j]+=target-before

@wp.kernel
def mask_gradient(mask:wp.array2d(dtype=wp.int32),grad:wp.array3d(dtype=wp.float64)):
    i,j=wp.tid()
    if mask[i,j]==1:grad[i,j,0]=wp.float64(0.);grad[i,j,1]=wp.float64(0.)

@wp.kernel
def wall_momentum(mask:wp.array2d(dtype=wp.int32),pop:wp.array3d(dtype=wp.float64),force:wp.array3d(dtype=wp.float64)):
    i,j=wp.tid();fx=wp.float64(0.);fy=wp.float64(0.)
    if mask[i,j]==0:
        for a in range(1,9):
            ix=i+m.ei[a,0];jy=(j+m.ei[a,1]+m.NY)%m.NY
            if ix>=0 and ix<m.NX:
                if mask[ix,jy]==1:
                    fx+=wp.float64(2.)*pop[i,j,a]*m.ed[a,0]
                    fy+=wp.float64(2.)*pop[i,j,a]*m.ed[a,1]
    force[i,j,0]=fx;force[i,j,1]=fy
