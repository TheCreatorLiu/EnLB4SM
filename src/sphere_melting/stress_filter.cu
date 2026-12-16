// Shear-stress-only filter, storing xx,yy,xy,xz,yz; zz = -xx-yy.
extern "C" __global__ void old_stress(const double *f,const double *u,double *sigma,double factor) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=NN)return;
    double s[5]={};
    for(int j=1;j<19;++j){
        const int x=e[j][0],y=e[j][1],z=e[j][2];
        const double tr=(x*x+y*y+z*z)/3.,v=f[19*i+j];
        s[0]+=(x*x-tr)*v;s[1]+=(y*y-tr)*v;s[2]+=x*y*v;s[3]+=x*z*v;s[4]+=y*z*v;
    }
    double x=u[3*i],y=u[3*i+1],z=u[3*i+2],r=(x*x+y*y+z*z)/3.;
    s[0]-=x*x-r;s[1]-=y*y-r;s[2]-=x*y;s[3]-=x*z;s[4]-=y*z;
    // Filter only post-collision non-equilibrium shear; the direct Guo source is unfiltered.
    for(int c=0;c<5;++c)sigma[5*i+c]=factor*s[c];
}

__device__ double normalized_negative_lap(const double *v,int i,int x,int y,int z,int c) {
    int coords[3]={x,y,z},dims[3]={NX,NY,NZ},strides[3]={NY*NZ,NZ,1};
    double center=v[5*i+c],sum=0.;
    for(int a=0;a<3;++a){
        bool odd=(a==0 && MX && (c==2 || c==3)) || (a==1 && MY && (c==2 || c==4));
        double left=coords[a]>0?v[5*(i-strides[a])+c]:(odd?-center:center);
        double right=coords[a]+1<dims[a]?v[5*(i+strides[a])+c]:center;
        sum+=(center-left)+(center-right);
    }
    return sum/12.;
}

extern "C" __global__ void stress_lap(const double *v,double *out){
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=NN)return;
    for(int c=0;c<5;++c)out[5*i+c]=normalized_negative_lap(v,i,i/(NY*NZ),(i/NZ)%NY,i%NZ,c);
}

extern "C" __global__ void correct_stress(const double *lap,double *f){
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=NN)return;
    double s[5];
    for(int c=0;c<5;++c)s[c]=-normalized_negative_lap(lap,i,i/(NY*NZ),(i/NZ)%NY,i%NZ,c);
    for(int j=1;j<19;++j){
        const int x=e[j][0],y=e[j][1],z=e[j][2];
        double contraction=(x*x-z*z)*s[0]+(y*y-z*z)*s[1]+2.*(x*y*s[2]+x*z*s[3]+y*z*s[4]);
        f[19*i+j]+=4.5*w19(j)*contraction;
    }
}
