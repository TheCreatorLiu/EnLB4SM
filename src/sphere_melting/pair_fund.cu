// On an open face the funding demand equals the reservoir's prescribed
// outward H transport. Mirror, rigid and artificial slab edges demand zero.
__device__ double external_salt_request(int site,int axis,int sign,int origin,int global_nx,
        const double *u,const double *mass,const double *q) {
    if(axis>=SALT_OPEN_AXES) return 0.;
    int c=(axis==0?origin+site/(NY*NZ):(axis==1?(site/NZ)%NY:site%NZ));
    int extent=(axis==0?global_nx:(axis==1?NY:NZ));
    bool open=sign>0 ? c==extent-1 : c==0 && !(axis==0 && MX) && !(axis==1 && MY);
    double un=sign*u[3*site+axis];
    return open && un>0. ? un*(mass[site]-q[site]) : 0.;
}

extern "C" __global__ void fund_salt_pairs(double *post,const double *request,
        const double *u,const double *mass,const double *q,int origin,int global_nx) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=NN) return;
    double *h=post+7*i;
    double need[3], total=0.;
    for(int k=0;k<3;k++){
        int l=nb(i,k,-1), r=nb(i,k,1), j=1+2*k;
        double positive=r!=i ? request[3*i+k] : external_salt_request(i,k,1,origin,global_nx,u,mass,q);
        double negative=l!=i ? -request[3*l+k] : external_salt_request(i,k,-1,origin,global_nx,u,mass,q);
        need[k]=fmax(0.,fmax(positive-h[j],negative-h[j+1]));
        total+=2.*need[k];
    }
    if(total==0. || h[0]<=0.) return;
    double rest=h[0], scale=fmin(1.,rest/total);
    for(int k=0;k<3;k++){
        // Bound the last payment by the actual remainder in floating point.
        double paid=fmin(scale*need[k],.5*rest);
        h[1+2*k]+=paid;
        h[2+2*k]+=paid;
        rest-=2.*paid;
    }
    h[0]=rest;
}

extern "C" __global__ void saltfaces(const double *post,const double *request,double *dest) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=NN) return;
    dest[7*i]=post[7*i];
    for(int k=0;k<3;k++){
        int j=1+2*k, r=nb(i,k,1);
        if(nb(i,k,-1)==i) dest[7*i+j]=post[7*i+j+1];
        double fwd=post[7*i+j];
        if(r==i){dest[7*i+j+1]=fwd;continue;}
        double back=post[7*r+j+1], flux=clamp(request[3*i+k],-back,fwd);
        dest[7*i+j+1]=fwd-flux;
        dest[7*r+j]=back+flux;
    }
}
