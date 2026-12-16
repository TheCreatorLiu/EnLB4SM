// FP64 translation of the open-x, gray D3Q7 branch in salt3d.py.
// The internal face is owned by the cell on its negative-coordinate side.
__device__ inline double clamp(double v,double a,double b){return fmin(b,fmax(a,v));}
__device__ inline int nb(int i,int axis,int dir){
    const int extent=axis==0?NX:(axis==1?NY:NZ);
    const int stride=axis==0?NY*NZ:(axis==1?NZ:1);
    const int j=(i/stride)%extent;
    if(j+dir<0 || j+dir>=extent) return axis==0?i:i-dir*(extent-1)*stride;
    return i+dir*stride;
}
__device__ inline double weight(int j){return j?0.125:0.25;}
__device__ inline int opposite(int j){return j==0?0:((j%2)?j+1:j-1);}
__device__ inline void equilibrium(double mass,const double *v,double *eq){
    double sum=0.;
    for(int k=0;k<3;k++){
        double second=.25+v[k]*v[k];
        eq[1+2*k]=.5*mass*(second+v[k]);
        eq[2+2*k]=.5*mass*(second-v[k]);sum+=eq[1+2*k]+eq[2+2*k];
    }
    eq[0]=mass-sum;
}
__device__ inline void positive(const double *h,double *change,double mass,double *out){
    double sum=0.; for(int j=1;j<7;j++) sum+=change[j];
    change[0]=-sum;
    double alpha=1.;
    for(int j=0;j<7;j++) if(change[j]<0.) alpha=fmin(alpha,(h[j]-1.e-15*mass)/(-change[j]));
    alpha=fmax(0.,alpha); if(alpha<1.) alpha*=1.-1./1048576.;
    sum=0.; for(int j=1;j<7;j++){out[j]=h[j]+alpha*change[j];sum+=out[j];}
    out[0]=mass-sum;
}
__device__ inline void entropy(const double *h,const double *v,double mass,double beta,double *out,int *err){
    double eq[7],ds[7],dh[7],change[7]; equilibrium(mass,v,eq);
    ds[0]=0.;double sum=0.;
    for(int j=1;j<7;j+=2){
        ds[j]=.5*((h[j]-eq[j])-(h[j+1]-eq[j+1]));ds[j+1]=-ds[j];
        dh[j]=h[j]-eq[j]-ds[j];dh[j+1]=h[j+1]-eq[j+1]-ds[j+1];sum+=dh[j]+dh[j+1];
    }
    dh[0]=-sum;
    double hh=0.,sh=0.,absdh=0.,corr=0.;
    for(int j=0;j<7;j++){
        if(!isfinite(eq[j]) || (mass>0. && eq[j]<=0.)){atomicCAS(err,0,201);return;}
        double inv=mass>0.?1./eq[j]:1./weight(j);
        hh+=dh[j]*dh[j]*inv; sh+=dh[j]*ds[j]*inv; absdh+=fabs(dh[j]);
    }
    double rate=1.;
    if(hh>mass*1.e-28 && absdh>mass*1.e-7){
        double base=log(eq[0]/weight(0));
        for(int j=1;j<7;j++) corr+=dh[j]*(log(eq[j]/weight(j))-base);
        rate+=(corr-(2.*beta-1.)*sh)/hh;
    }
    for(int j=0;j<7;j++) change[j]=-2.*beta*ds[j]-rate*dh[j];
    positive(h,change,mass,out);
}
extern "C" __global__ void inventory(const double *h,const double *phi,double *m,double *q,double delta,int *err){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=NX*NY*NZ)return;
    double s=0.;for(int j=0;j<7;j++){double v=h[7*i+j];if(!isfinite(v)||v<0.)atomicCAS(err,0,202);s+=v;}
    m[i]=s;q[i]=.5*(1.-phi[i])+delta;
    if(!isfinite(q[i]) || q[i]<=0.)atomicCAS(err,0,203);
}
extern "C" __global__ void saltcoll(const double *h,const double *phi,const double *grad,const double *u,
    const double *m,const double *q,double *pred,double *post,double dl,int *err){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=NX*NY*NZ)return;
    double ref[7],drift[3],v[3],base[7]={},rpost[7]={},change[7],out[7],sum=0.,predict=0.;
    for(int k=0;k<3;k++){
        int left=nb(i,k,-1),right=nb(i,k,1);
        ref[1+2*k]=.125*fmin(q[i],q[left]);ref[2+2*k]=.125*fmin(q[i],q[right]);
        sum+=ref[1+2*k]+ref[2+2*k];
        drift[k]=-.5*dl*grad[3*i+k]/q[i];v[k]=u[3*i+k]+drift[k];
        predict-=.25*(m[right]*u[3*right+k]-m[left]*u[3*left+k]);
    }
    ref[0]=q[i]-sum;pred[i]=predict;
    double beta=.5/(.5+4.*dl),a=m[i]/q[i];
    entropy(h+7*i,v,m[i],beta,base,err);entropy(ref,drift,q[i],beta,rpost,err);
    for(int j=0;j<7;j++) change[j]=base[j]-h[7*i+j]+a*(ref[opposite(j)]-rpost[j]);
    positive(h+7*i,change,m[i],out);
    double fs=clamp(.5*(1.+phi[i]),0.,1.);
    for(int j=0;j<7;j++)post[7*i+j]=(1.-fs)*out[j]+fs*h[7*i+opposite(j)];
}
__device__ inline double slope(const double *m,int i,int k){
    double l=m[i]-m[nb(i,k,-1)],r=m[nb(i,k,1)]-m[i];
    return l*r>0.?copysign(fmin(.5*fabs(l+r),2.*fmin(fabs(l),fabs(r))),l):0.;
}
extern "C" __global__ void saltfaces(const double *post,const double *u,const double *q,const double *m,
                                     const double *pred,double *dest,double dl){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=NX*NY*NZ)return;
    dest[7*i]=post[7*i];
    for(int k=0;k<3;k++){
        int j=1+2*k;
        if(k==0 && i<NY*NZ)dest[7*i+j]=post[7*i+j+1];
        if(k==0 && i>=(NX-1)*NY*NZ){dest[7*i+j+1]=post[7*i+j];continue;}
        int r=nb(i,k,1);
        double a=m[i]/q[i],b=m[r]/q[r],speed=.5*(u[3*i+k]+u[3*r+k]);
        double diffusion=dl*2.*q[i]*q[r]/(q[i]+q[r])*(a-b);
        double center=.5*speed*(m[i]+m[r]+pred[i]+pred[r]);
        double jump=(a-b)/(a+b>0.?a+b:1.),spread=jump*jump;
        double ladv=speed*m[i],radv=speed*m[r];
        double lower=diffusion+center+spread*(fmin(ladv,radv)-center);
        double upper=diffusion+center+spread*(fmax(ladv,radv)-center);
        double fwd=post[7*i+j],back=post[7*r+j+1];
        double req=clamp(fwd-back,lower,upper);
        double donor=diffusion+(speed>=0.?ladv:radv);
        double face=donor+.5*speed*(speed>=0.?slope(m,i,k):-slope(m,r,k));
        req=clamp(req,fmin(donor,face),fmax(donor,face));
        double flux=clamp(req,-back,fwd);
        dest[7*i+j+1]=fwd-flux;dest[7*r+j]=back+flux;
    }
}
extern "C" __global__ void saltbounds(double *dest,const double *u,const double *q,
                                      const double *m,double *net,int *err){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=NY*NZ)return;
    int inner=i+NY*NZ,last=i+(NX-1)*NY*NZ;
    double old=0.,mi=0.,mo=0.;
    for(int j=0;j<7;j++){old+=dest[7*i+j];mi+=dest[7*inner+j];mo+=dest[7*last+j];}
    double speed=u[3*last],flux=speed*(speed>=0.?m[last]:q[last]);
    net[i]+=q[i]-old-flux;
    double ein[7],ei[7],change[7],eo[7];
    equilibrium(q[i],u+3*i,ein);equilibrium(mi,u+3*inner,ei);
    for(int j=0;j<7;j++)change[j]=dest[7*inner+j]-ei[j];
    positive(ein,change,q[i],dest+7*i);equilibrium(mo-flux,u+3*last,eo);
    for(int j=0;j<7;j++){dest[7*last+j]=eo[j];if(!isfinite(eo[j])||eo[j]<0.||!isfinite(dest[7*i+j])||dest[7*i+j]<0.)atomicCAS(err,0,204);}
}
