// Radius-weighted incompressible MRT on the meridian. All populations are
// stored relative to the constant rest carrier. Sum f = 3*r*p, sum c*f = r*u-F/2.
__device__ __constant__ int cr[9]={0,1,-1,0,0,1,-1,-1,1};
__device__ __constant__ int cz[9]={0,0,0,1,-1,1,1,-1,-1};
__device__ __constant__ int reverse9[9]={0,2,1,4,3,7,8,5,6};
__device__ __constant__ int reflect9[9]={0,2,1,3,4,6,5,8,7};
__device__ inline double w9(int j){return j==0?4./9.:(j<5?1./9.:1./36.);}
__device__ inline double radius(int i){return i/NZ+.5;}
__device__ inline double area(int i,int k,int side){return k==0?1.+.5*side/radius(i):1.;}
// Recover a meridional streamfunction from the MRT axial velocity. Its
// discrete curl supplies a single incompressible flux to both scalar solvers.
__device__ double adv_face[NN][2];
__device__ inline double face_speed(int i,int k){return k==1?0.:adv_face[i][k/2];}
extern "C" __global__ void volume_faces(const double *u,double *diagnostic){
    int z=blockIdx.x*blockDim.x+threadIdx.x;
    if(z>=NZ)return;
    double radial_discharge=0.;
    for(int j=0;j<NX;j++){
        int i=j*NZ+z;
        double top=z+1<NZ?.5*(u[3*i+2]+u[3*(i+1)+2]):0.;
        double bottom=z?.5*(u[3*i+2]+u[3*(i-1)+2]):0.;
        double previous=radial_discharge;
        radial_discharge-=radius(i)*(top-bottom);
        double radial=radial_discharge/(j+1.);
        adv_face[i][0]=radial;adv_face[i][1]=top;
        double raw=j+1<NX?.5*(u[3*i]+u[3*(i+NZ)]):u[3*i];
        diagnostic[2*i]=radial-raw;
        diagnostic[2*i+1]=(radial*(j+1.)-previous)/radius(i)+(top-bottom);
    }
}
__device__ inline void meridian_flow(int k,const double *f,double *fp,double buoy,double gamma,double *u){
    double r=radius(k), p=0.,jr=0.,jz=0.;
    for(int j=0;j<9;j++){p+=f[j];jr+=cr[j]*f[j];jz+=cz[j]*f[j];}
    p/=3.*r;
    double ur=(jr+.5*p)/(r*(1.+.5*gamma)+NU/r);
    double uz=(jz+.5*r*buoy)/(r*(1.+.5*gamma));
    u[0]=ur;u[1]=0.;u[2]=uz;
    double fr=p-2.*NU*ur/r-r*gamma*ur, fz=r*(buoy-gamma*uz);
    double eq[9],source[9],rr=0.,rz=0.,zz=0.;
    // Second moments cancel derivatives of r inside the viscous stress.
    double srr=2.*ur/3.+2.*ur*(-r*gamma*ur);
    double srz=uz/3.+ur*fz-uz*r*gamma*ur, szz=2.*uz*fz;
    for(int j=0;j<9;j++){
        double x=cr[j],z=cz[j],eu=x*ur+z*uz;
        eq[j]=w9(j)*r*(3.*p+3.*eu+4.5*eu*eu-1.5*(ur*ur+uz*uz));
        source[j]=w9(j)*(3.*(x*fr+z*fz)+4.5*((x*x-1./3.)*srr+2.*x*z*srz+(z*z-1./3.)*szz));
        double d=f[j]-eq[j]+.5*source[j];
        rr+=x*x*d;rz+=x*z*d;zz+=z*z*d;
    }
    for(int j=0;j<9;j++){
        double x=cr[j],z=cz[j];
        double shear=4.5*w9(j)*((x*x-z*z)*.5*(rr-zz)+2.*x*z*rz);
        fp[j]=eq[j]+.5*source[j]+(1.-1./(.5+3.*NU))*shear;
    }
    fp[9]=(1.-1./(.5+3.*NU))*.5*(rr-zz)/r;
    fp[10]=(1.-1./(.5+3.*NU))*rz/r;
}
// Apply the baseline's double negative Laplacian to the physical (unweighted)
// deviatoric stress. Four meridional neighbours give spectral radius eight.
__device__ double lap_stress(const double *v,int stride,int field,int i,bool odd){
    int ir=i/NZ,z=i%NZ;
    double s=v[stride*i+field];
    double l=ir?v[stride*(i-NZ)+field]:(odd?-s:s);
    double r=ir+1<NX?v[stride*(i+NZ)+field]:s;
    double b=z?v[stride*(i-1)+field]:s;
    double t=z+1<NZ?v[stride*(i+1)+field]:s;
    return (4.*s-l-r-b-t)/8.;
}
extern "C" __global__ void shear_lap(const double *fp,double *lap){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=NN)return;
    for(int j=0;j<2;j++)lap[2*i+j]=lap_stress(fp,19,9+j,i,j==1);
}
extern "C" __global__ void shear_correct(double *fp,const double *lap){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=NN)return;
    double a=lap_stress(lap,2,0,i,false),b=lap_stress(lap,2,1,i,true);
    for(int j=0;j<9;j++){
        double x=cr[j],z=cz[j];
        fp[19*i+j]-=4.5*w9(j)*radius(i)*((x*x-z*z)*a+2.*x*z*b);
    }
}
extern "C" __global__ void radial_boundary(const double *vel,const double *t,const double *m,
        const double *q,const double *tp,const double *hp,double *f,double *td,double *hd,double *salt_net,int *err){
    int z=blockIdx.x*blockDim.x+threadIdx.x;
    if(z>=NZ)return;
    int i=(NX-1)*NZ+z, donor=i-NZ;
    double ur=vel[3*i],uz=vel[3*i+2],rp=0.,a=radius(i)/radius(donor);
    for(int j=0;j<9;j++)rp+=f[19*donor+j]/3.;
    double pb=ur<0.?-.5*(ur*ur+uz*uz):0.;
    if(z>0 && z<NZ-1){
        for(int j=0;j<9;j++)f[19*i+j]=a*f[19*donor+j]+3.*w9(j)*(radius(i)*pb-a*rp);
    }
    double out=fmax(face_speed(i,0),0.)*area(i,0,1);
    td[7*i+2]=tp[7*i+1]-out*(t[i]-1.);
    if(!(td[7*i+2]>0.))atomicCAS(err,0,371);
#if AXI_SALTED
    hd[7*i+2]=fmax(0.,hp[7*i+1]-out*(m[i]-q[i]));
    salt_net[z]+=radius(i)*(hd[7*i+2]-hp[7*i+1]);
    if(!isfinite(hd[7*i+2]))atomicCAS(err,0,371);
#endif
}
