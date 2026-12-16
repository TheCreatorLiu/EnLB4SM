// Limit only the antidiffusive part of the kinetic face flux. Both cells use
// one signed transfer; the collision and its full heat source are untouched.
__device__ inline int thermal_neighbor(int i,int axis,int sign){
    int n=axis==0?NX:(axis==1?NY:NZ), stride=axis==0?NY*NZ:(axis==1?NZ:1);
    int c=(i/stride)%n;
    return (c+sign<0 || c+sign>=n)?i:i+sign*stride;
}
__device__ inline double thermal_diffusivity(double phi){
    double solid=.5*(1.+phi);
    return (KL+(KS-KL)*solid)/(1.+(CPS-1.)*solid);
}
__device__ inline double physical_heat_flux(int i,int r,int k,const double *t,
    const double *phi,const double *u){
    double dl=thermal_diffusivity(phi[i]),dr=thermal_diffusivity(phi[r]);
    double v=.5*(u[3*i+k]+u[3*r+k]);
    return v*((v>=0.?t[i]:t[r])-1.)+(2.*dl*dr/(dl+dr))*(t[i]-t[r]);
}
// Integrate the cell-average interpolant over the swept fraction of the
// donor cell. Add successive divided differences only on complete stencils.
extern "C" __global__ void reconstruct_heat_faces(const double *t,const double *u,double *correction){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=NN)return;
    for(int k=0;k<3;k++){
        int r=thermal_neighbor(i,k,1);
        double v=.5*(u[3*i+k]+u[3*r+k]);
        if(r==i || v==0.){correction[3*i+k]=0.;continue;}
        int dir=v>0.?1:-1, donor=v>0.?i:r, down=v>0.?r:i;
        int back=thermal_neighbor(donor,k,-dir);
        double dm=t[donor]-t[back],dp=t[down]-t[donor],c=fabs(v);
        double increment=(1.-c)*(.25*(dp+dm)+(1.-2.*c)*(dp-dm)/12.);
        int down2=thermal_neighbor(down,k,dir);
        if(back!=donor && down2!=down){
            double dd0=dp-dm, dd1=(t[down2]-t[down])-dp;
            double third=dd1-dd0;
            double weight=(2.-c)*(1.-c)*(1.+c)/24.;
            increment-=weight*third;
            int back2=thermal_neighbor(back,k,-dir);
            if(back2!=back){
                double left3=dd0-(dm-(t[back]-t[back2]));
                double fourth=third-left3;
                weight*=(2.+c)/5.;
                increment+=weight*fourth;
                int down3=thermal_neighbor(down2,k,dir);
                if(down3!=down2){
                    double right3=(t[down3]-2.*t[down2]+t[down])-dd1;
                    increment+=weight*(3.-c)/6.*(right3-third-fourth);
                }
            }
        }
        for(int transverse=0;transverse<3;transverse++){
            if(transverse==k)continue;
            int minus=thermal_neighbor(donor,transverse,-1),plus=thermal_neighbor(donor,transverse,1);
            increment-=.25*u[3*donor+transverse]*(t[plus]-t[minus]);
        }
        correction[3*i+k]=v*increment;
    }
}
__device__ inline double exterior_heat_flux(int i,int axis,int sign,int origin,int global_nx,
    const double *t,const double *u){
    if(axis>=HEAT_OPEN_AXES)return 0.;
    int coord=axis==0?origin+i/(NY*NZ):(axis==1?(i/NZ)%NY:i%NZ);
    int extent=axis==0?global_nx:(axis==1?NY:NZ);
    bool open=sign>0?coord==extent-1:coord==0 && !(axis==0 && MX) && !(axis==1 && MY);
    double un=sign*u[3*i+axis];
    return open && un>0.?un*(t[i]-1.):0.;
}
extern "C" __global__ void fund_heat_pairs(double *tp,const double *t,const double *phi,
    const double *u,int origin,int global_nx){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=NN)return;
    double *h=tp+7*i;
    const double guard=1.-1.e-12;
    double need[3],total=0.;
    for(int k=0;k<3;k++){
        int l=thermal_neighbor(i,k,-1),r=thermal_neighbor(i,k,1),j=1+2*k;
        double plus=r!=i?physical_heat_flux(i,r,k,t,phi,u):exterior_heat_flux(i,k,1,origin,global_nx,t,u);
        double minus=l!=i?-physical_heat_flux(l,i,k,t,phi,u):exterior_heat_flux(i,k,-1,origin,global_nx,t,u);
        need[k]=fmax(0.,fmax(plus/guard-h[j],minus/guard-h[j+1]));
        total+=2.*need[k];
    }
    if(total==0.)return;
    double rest=h[0],scale=fmin(1.,guard*rest/total);
    for(int k=0;k<3;k++){
        double half=.5*rest;
        double paid=fmin(scale*need[k],fmin(guard*half,nextafter(half,0.)));
        h[1+2*k]+=paid;
        h[2+2*k]+=paid;
        rest-=2.*paid;
    }
    h[0]=rest;
}
__device__ inline void thermal_face(int i,int r,int k,const double *tp,const double *t,
    const double *phi,const double *u,const double *kinetic,double &low,double &anti){
    int j=1+2*k;
    double f=tp[7*i+j],b=tp[7*r+j+1];
    double physical=physical_heat_flux(i,r,k,t,phi,u);
    low=fmin(f*(1.-1.e-12),fmax(-b*(1.-1.e-12),physical));
    double high=physical+kinetic[3*i+k];
    anti=fmin(f*(1.-1.e-12),fmax(-b*(1.-1.e-12),high))-low;
}
extern "C" __global__ void thermal_budget(const double *tp,const double *t,const double *phi,
    const double *u,const double *kinetic,double *ratio){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=NN)return;
    double hi=t[i],lo=t[i],loss=0.,gain=0.,net=0.;
    for(int k=0;k<3;k++) for(int side=-1;side<=1;side+=2){
        int n=thermal_neighbor(i,k,side);
        if(n==i)continue;
        double base,extra;
        thermal_face(side>0?i:n,side>0?n:i,k,tp,t,phi,u,kinetic,base,extra);
        net-=side*base;
        double add=-side*extra;
        gain+=fmax(0.,add);
        loss+=fmax(0.,-add);
        hi=fmax(hi,t[n]);
        lo=fmin(lo,t[n]);
    }
    // The same collision/source mass is in both bounds and low-order state.
    // For an open face, add its prescribed boundary transport to both as well.
    // A translated smooth extremum of cell averages can gain up to
    // |v|(1-|v|)|T''|/2 relative to the two adjacent averages. Estimate
    // curvature only if all three neighbouring second differences agree.
    double upper=0.,lower=0.;
    for(int k=0;k<3;k++){
        int l=thermal_neighbor(i,k,-1),r=thermal_neighbor(i,k,1);
        double dl=t[i]-t[l],dr=t[r]-t[i];
        if(dl*dr>0. || dl==dr)continue;
        int ll=thermal_neighbor(l,k,-1),rr=thermal_neighbor(r,k,1);
        if(ll==l || rr==r)continue;
        double mid=dr-dl,left=dl-(t[l]-t[ll]),right=(t[rr]-t[r])-dr;
        if(left*mid<=0. || right*mid<=0.)continue;
        double curv=fmin(fabs(mid),fmin(fabs(left),fabs(right)));
        double speed=fmin(1.,fabs(u[3*i+k]));
        double allowance=.5*speed*(1.-speed)*curv;
        if(mid<0.)upper+=allowance;else lower+=allowance;
    }
    hi=fmax(hi,fmin(0x1.0000000000000p+0,t[i]+upper));
    lo=fmin(lo,t[i]-lower);
    double projected=t[i]+net;
    ratio[2*i]=gain>0.?fmax(0.,fmin(1.,(hi-projected)/gain)):1.;
    ratio[2*i+1]=loss>0.?fmax(0.,fmin(1.,(projected-lo)/loss)):1.;
}
extern "C" __global__ void thermal_limited_stream(const double *tp,const double *t,
    const double *phi,const double *u,const double *kinetic,const double *ratio,double *dest){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=NN)return;
    dest[7*i]=tp[7*i];
    for(int k=0;k<3;k++){
        int j=1+2*k, r=thermal_neighbor(i,k,1);
        if(k==2){
            // Halfway adiabatic reflection at z faces, at z=0 and z=NZ*dx.
            if(i%NZ==0)dest[7*i+5]=tp[7*i+6];
            if(i%NZ==NZ-1){dest[7*i+6]=tp[7*i+5];continue;}
        }else{
            if(thermal_neighbor(i,k,-1)==i)dest[7*i+j]=tp[7*i+j+1];
            if(r==i){dest[7*i+j+1]=tp[7*i+j];continue;}
        }
        double low,anti;
        thermal_face(i,r,k,tp,t,phi,u,kinetic,low,anti);
        double fac=anti>=0.?fmin(ratio[2*i+1],ratio[2*r]):fmin(ratio[2*i],ratio[2*r+1]);
        double flux=low+fac*anti, forward=tp[7*i+j],back=tp[7*r+j+1];
        // A positive but sub-ulp receiving link can disappear in f-b.
        if(flux>=forward)flux=nextafter(forward,0.);
        if(flux<=-back)flux=-nextafter(back,0.);
        dest[7*i+j+1]=forward-flux;
        dest[7*r+j]=back+flux;
    }
}
