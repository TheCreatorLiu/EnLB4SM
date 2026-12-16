// Numerical reference: ../flow3d.py, ../phase_heat3d.py. Spatial axes are x,y,z.
__device__ __forceinline__ int wrap(int i,int n) { return i<0 ? i+n : (i>=n ? i-n : i); }
__device__ __forceinline__ int cell(int x,int y,int z) { return (x*NY+y)*NZ+z; }
__device__ __forceinline__ int pull(int x,int y,int z,int i) {
    return cell(wrap(x-e[i][0],NX),wrap(y-e[i][1],NY),wrap(z-e[i][2],NZ));
}
__device__ __forceinline__ double w7(int q) {return q==0 ? .25 : .125;}
__device__ __forceinline__ double w19(int q) {return q==0 ? 1./3. : (q<=6 ? 1./18. : 1./36.);}
__device__ __forceinline__ double sum7(const double *a) {
    double s=0.;
    #pragma unroll
    for (int i=0;i<7;++i) s+=a[i];
    return s;
}
__device__ __forceinline__ double moving7(const double *a) {
    double s=0.;
    #pragma unroll
    for (int i=1;i<7;++i) s+=a[i];
    return s;
}
__device__ __forceinline__ double feq(int i,const double *u,double uu,double pressure) {
    const double eu=e[i][0]*u[0]+e[i][1]*u[1]+e[i][2]*u[2];
    return w19(i)*(3.*eu+4.5*eu*eu-1.5*uu+3.*pressure) - (i==0 ? 3.*pressure : 0.);
}
__device__ __forceinline__ void fmacro(const double *f,double *u,double &uu,double &p) {
    u[0]=u[1]=u[2]=0.;
    double m=0.;
    #pragma unroll
    for (int i=1;i<19;++i) {
        m+=f[i];
        #pragma unroll
        for (int d=0;d<3;++d) u[d]+=e[i][d]*f[i];
    }
    uu=u[0]*u[0]+u[1]*u[1]+u[2]*u[2];
    p=.5*(m-.5*uu);
}
__device__ __forceinline__ void thermal_eq(double t,const double *u,double *eq) {
    const double mass=t+1., anomaly=t-1.;
    #pragma unroll
    for (int d=0;d<3;++d) {
        const double pair=.25*mass+anomaly*u[d]*u[d], flux=anomaly*u[d];
        eq[2*d+1]=.5*(pair+flux);
        eq[2*d+2]=.5*(pair-flux);
    }
    eq[0]=mass-moving7(eq);
}
// Return the seven post-collision populations including the one local source.
template<bool heat> __device__ __forceinline__ void scalar_collision(
    const double *a,const double *eq,double mass,double source,double tau,
    double phi,double *post,int *err) {
    double diff[7],ds[7],dh[7],omega[7];
    const double floor=heat ? 1.e-30 : 1.e-12, input_floor=heat ? 0. : floor;
    #pragma unroll
    for(int i=0;i<7;++i) {
        if(!(a[i]>input_floor && eq[i]>input_floor && isfinite(a[i]) && isfinite(eq[i])))
            atomicCAS(err,0,heat ? 33 : 30);
        diff[i]=a[i]-eq[i];
    }
    ds[0]=0.;
    #pragma unroll
    for (int i=1;i<7;i+=2) {
        ds[i]=.5*(diff[i]-diff[i+1]);
        ds[i+1]=-ds[i];
    }
    #pragma unroll
    for(int i=1;i<7;++i) dh[i]=diff[i]-ds[i];
    dh[0]=-moving7(dh);
    double hh=0.,sh=0.,size=0.;
    #pragma unroll
    for(int i=0;i<7;++i) {
        sh+=dh[i]*ds[i]/eq[i];
        hh+=dh[i]*dh[i]/eq[i];
        size+=fabs(dh[i]);
    }
    const bool active=heat ? hh>1.e-26 : hh>1.e-12 && size>1.e-7*mass;
    const double inv=1./tau;
    double rate=1.;
    if(active) {
        double corr=0.;
        if(heat) {
            const double ref=log(eq[0]/w7(0));
            #pragma unroll
            for(int i=1;i<7;++i) corr+=dh[i]*(log(eq[i]/w7(i))-ref);
        }
        rate=1.+(corr-(inv-1.)*sh)/hh;
        if(heat && phi<-.999) rate=fmax(1.65, fmin(1.9,rate));
    }
    #pragma unroll
    for(int i=1;i<7;++i) omega[i]=-inv*ds[i]-rate*dh[i];
    omega[0]=-moving7(omega);
    double alpha=1.;
    #pragma unroll
    for(int i=0;i<7;++i) if(omega[i]<0.) alpha=fmin(alpha,(a[i]-floor)/(-omega[i]));
    alpha=fmax(0.,alpha);
    if(alpha<1.) alpha*=heat ? 1.-0x1p-20 : .999999;
    #pragma unroll
    for(int i=1;i<7;++i) post[i]=a[i]+alpha*omega[i]+source*w7(i);
    post[0]=mass+source-moving7(post);
    #pragma unroll
    for(int i=0;i<7;++i) if(!(post[i]>input_floor && isfinite(post[i]))) atomicCAS(err,0,heat ? 34 : 32);
}

extern "C" __global__ void collide_fg(const double *fall,const double *gall,const double *tall,
    const double *hall,double *fpall,double *gpall,double *uall,double *phiold,double *temp,int *err) {
    const int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=NN) return;
    const double *f=fall+k*19,*g=gall+k*7;
    double *fp=fpall+k*19,*gp=gpall+k*7;
    double u[3],uu,p,drive[19];
    fmacro(f,u,uu,p);
    #pragma unroll
    for(int d=0;d<3;++d) uall[3*k+d]=u[d];
    #pragma unroll
    for(int i=0;i<19;++i) drive[i]=feq(i,u,uu,p)-f[i];
    /*MRT_ROWS*/
    const double gm=sum7(g), phi=gm-2., t=sum7(tall+7*k)-1.;
    phiold[k]=phi;
    temp[k]=t;
    const double cl=C0==0. ? 0. : C0*sum7(hall+7*k)/(.5*(1.-phi)+DELTA);
    const double theta=(t-TM-SLOPE*cl)/DTREF;
    const double source=(DG/(2.*EPS*EPS))*(1.-phi*phi)*(phi-theta), reacted=gm+source;
    if(!(reacted>=1.-1.e-13 && reacted<=3.+1.e-13)) atomicCAS(err,0,31);
    double eq[7],post[7];
    #pragma unroll
    for(int i=0;i<7;++i) eq[i]=gm*w7(i);
    scalar_collision<false>(g,eq,gm,source,.5+4.*DG,phi,post,err);
    double alpha=1.;
    #pragma unroll
    for(int i=0;i<7;++i) {
        const double w=w7(i), ref=reacted*w;
        if(post[i]>3.*w) alpha=fmin(alpha,(3.*w-ref)/(post[i]-ref));
        if(post[i]<w) alpha=fmin(alpha,(w-ref)/(post[i]-ref));
    }
    alpha=fmax(0.,alpha);
    #pragma unroll
    for(int i=0;i<7;++i) gp[i]=reacted*w7(i)+alpha*(post[i]-reacted*w7(i));
}

extern "C" __global__ void stream_fg(const double *fp,const double *gp,const double *phiold,
    double *fnext,double *gnext,double *phinew,double *grad) {
    const int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=NN) return;
    const int x=k/(NY*NZ),y=(k/NZ)%NY,z=k%NZ;
    const bool face=x==0 || x==NX-1;
    const int ix=x==0 ? 1 : (x==NX-1 ? NX-2 : x), inside=cell(ix,y,z);
    double f[19],g[7];
    f[0]=fp[19*inside];
    #pragma unroll
    for(int i=1;i<19;++i) {
        const int near=pull(ix,y,z,i);
        const double w=.25*(2.+phiold[inside]+phiold[near]);
        const double incoming=fp[19*near+i];
        f[i]=incoming+w*(fp[19*inside+opp[i]]-incoming);
    }
    if(face) {
        double ui[3],uu,p;
        fmacro(f,ui,uu,p);
        double ub[3]={UIN,0.,0.};
        #pragma unroll
        for(int i=0;i<19;++i) f[i]=f[i]-feq(i,ui,uu,p)+
            (x==0 ? feq(i,ub,UIN*UIN,p) : feq(i,ui,uu,0.));
    }
    #pragma unroll
    for(int i=0;i<19;++i) fnext[19*k+i]=f[i];
    #pragma unroll
    for(int i=0;i<7;++i) {
        g[i]=x==0 ? w7(i) : (x==NX-1 ? gp[7*inside+i] : gp[7*pull(x,y,z,i)+i]);
        gnext[7*k+i]=g[i];
    }
    phinew[k]=sum7(g)-2.;
    #pragma unroll
    for(int d=0;d<3;++d) grad[3*k+d]=(g[2*d+2]-g[2*d+1])/(.25*(.5+4.*DG));
}

extern "C" __global__ void collide_t(const double *tall,const double *temp,const double *uall,
    const double *phiold,const double *phinew,const double *grad,double *tpall,int *err) {
    const int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=NN) return;
    const double *a=tall+7*k, *u=uall+3*k;
    const double t=temp[k],phi=phinew[k],fs=.5*(1.+phi);
    const double capacity=1.+(CPS-1.)*fs,conductivity=KL+(KS-KL)*fs;
    const double tau=.5+4.*conductivity/capacity;
    double eq[7];
    thermal_eq(t,u,eq);
    double source=.5*LATENT*(phi-phiold[k])/capacity;
    if(CPS!=1.) {
        double dot=0.;
        #pragma unroll
        for(int d=0;d<3;++d) {
            const double j=a[2*d+1]-a[2*d+2]-(t-1.)*u[d];
            dot-=grad[3*k+d]*j/(.25*tau);
        }
        source+=.5*(CPS-1.)*conductivity/(capacity*capacity)*dot;
    }
    scalar_collision<true>(a,eq,t+1.,source,tau,phi,tpall+7*k,err);
}

extern "C" __global__ void stream_t(const double *tp,const double *u,double *tnext,int *err) {
    const int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=NN) return;
    const int x=k/(NY*NZ),y=(k/NZ)%NY,z=k%NZ;
    const int ix=x==0 ? 1 : (x==NX-1 ? NX-2 : x),inside=cell(ix,y,z);
    double a[7];
    #pragma unroll
    for(int i=0;i<7;++i) a[i]=tp[7*pull(ix,y,z,i)+i];
    if(x==0 || x==NX-1) {
        const double ti=sum7(a)-1.;
        const double value=x==0 || u[3*k]<0. ? 1.:ti;
        double ieq[7],teq[7];
        thermal_eq(ti,u+3*inside,ieq);
        thermal_eq(value,u+3*inside,teq);
        #pragma unroll
        for(int i=1;i<7;++i) a[i]=teq[i]+(a[i]-ieq[i]);
        a[0]=value+1.-moving7(a);
        #pragma unroll
        for(int i=0;i<7;++i) if(!(a[i]>0. && isfinite(a[i]))) atomicCAS(err,0,35);
    }
    #pragma unroll
    for(int i=0;i<7;++i) tnext[7*k+i]=a[i];
}
