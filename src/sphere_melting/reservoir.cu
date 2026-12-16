// Each face owns its axial T/H link. A pressure node on two open faces
// has one writer and uses a diagonally interior donor.
__device__ int open_face(int axis,int dir,int coord,int n,int mirror_min) {
    if(coord==0 && dir>0 && !mirror_min) return 2*axis;
    if(coord==n-1 && dir<0) return 2*axis+1;
    return 6;
}

// Static exterior liquid has zero excess total head. At an open edge use
// the net flux across both equal-area faces to choose a single pressure.
// shift_x/y point inwards, so a positive dot product denotes net inflow.
__device__ double bath_pressure(int shift_x,int shift_y,const double *u,double uu) {
    return shift_x*u[0]+shift_y*u[1]>0. ? -.5*uu : 0.;
}

// Extrapolate poststream donor populations, then alter only their equilibrium
// pressure. The boundary half-step acceleration is the local post-collision
// first moment minus u^n.
#define PRESSURE_POP(bank,cell,dir) (bank)[(cell)*19+(dir)]
__device__ void reservoir_pressure(int site,int donor,int count,const double *fp,
        const double *vel,int shift_x,int shift_y,double *fdst) {
    double moving=0., u[3]={-vel[0],-vel[1],-vel[2]};
    for(int i=1;i<19;i++){
        double incoming=PRESSURE_POP(fdst,donor,i);
        moving+=incoming;
        for(int axis=0;axis<3;axis++)
            u[axis]+=e[i][axis]*(incoming+PRESSURE_POP(fp,site,i));
    }
    const double uu=u[0]*u[0]+u[1]*u[1]+u[2]*u[2];
    const double dp=bath_pressure(shift_x,shift_y,u,uu)-.5*(moving-.5*uu);
    PRESSURE_POP(fdst,site,0)=PRESSURE_POP(fdst,donor,0)-2.*dp;
    for(int i=1;i<19;i++)
        PRESSURE_POP(fdst,site,i)=PRESSURE_POP(fdst,donor,i)+(i<=6?1./6.:1./12.)*dp;
}

// At an edge several faces may demand heat from one cell. Exactly one face
// thread updates that cell's T populations. All other boundary cells are
// independent, including true boundary cells in x-slab halos.
__device__ void thermal_reservoir(int face,const int *faces,int count,bool owned,int wall_link,
    const double *vel,double anomaly,const double *post,double *dest,
    double *redistributed,int *err) {
    if(face!=faces[0]) return;
    int depleted=0;
    bool empty[7]={false,false,false,false,false,false,false};
    double next[7];
    for(int j=0;j<7;j++) next[j]=dest[j];
    for(int n=0;n<count;n++) {
        int f=faces[n], axis=f/2, plus=f%2;
        int outgoing=1+2*axis+(plus?0:1), incoming=opp[outgoing];
        double un=(plus?1.:-1.)*vel[axis];
        double flux=un>0.?un*anomaly:0.;
        next[incoming]=post[outgoing]-flux;
        if(!(post[outgoing]>0.) || !isfinite(post[outgoing]) || !isfinite(next[incoming])) {
            atomicCAS(err,0,371);
            return;
        }
        if(next[incoming]<=0.) { empty[incoming]=true; depleted++; }
    }
    if(!depleted) {
        for(int n=0;n<count;n++){
            int f=faces[n], incoming=1+2*(f/2)+(f%2);
            dest[incoming]=next[incoming];
        }
        return;
    }
    double positive=0.,debt=0.;
    int largest=0;
    for(int j=0;j<7;j++){
        if(j==wall_link)continue;  // retain the exact reflected normal link at a rim
        if(!isfinite(next[j]) || (!empty[j] && !(next[j]>0.))) {
            atomicCAS(err,0,371);
            return;
        }
        if(empty[j]) debt-=next[j];
        else positive+=next[j];
        if(next[j]>next[largest]) largest=j;
    }
    double target=positive-debt;
    // Protect the repaired links with a small fraction of this cell's *own*
    // remaining inventory; full external heat flux is paid in the same step.
    double floor=target*0x1p-40;
    if(!(floor>0.) || !isfinite(target)) { atomicCAS(err,0,371); return; }
    if(owned) for(int n=0;n<count;n++){
        int f=faces[n], incoming=1+2*(f/2)+(f%2);
        if(empty[incoming]) atomicAdd(redistributed+f,floor-next[incoming]);
    }
    double scale=(target-depleted*floor)/positive, paid=0.;
    for(int j=0;j<7;j++) if(j!=largest) {
        if(j==wall_link)continue;
        next[j]=empty[j]?floor:next[j]*scale;
        paid+=next[j];
    }
    next[largest]=target-paid;
    for(int j=0;j<7;j++) {
        if(!(next[j]>0.) || !isfinite(next[j])) { atomicCAS(err,0,371); return; }
    }
    for(int j=0;j<7;j++) dest[j]=next[j];
}

extern "C" __global__ void reservoir(int nx,int ny,int nz,int origin,int global_nx,
    int core_begin,int core_end,int mx,int my,int salted,double delta,double salt_ref,
    const double *fp,const double *tp,const double *hp,const double *u,const double *t,
    const double *m,double *fdst,double *tdst,double *hdst,double *ledger,
    double *limited_export,double *heat_redistributed,int *err) {
    int face=blockIdx.y,axis=face/2,side=face%2,sign=side?1:-1;
    if((face==0 && (mx || origin!=0)) || (face==1 && origin+nx!=global_nx) || (face==2 && my)) return;
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    int cells=(axis==0?ny*nz:(axis==1?nx*nz:nx*ny));
    double vol=0.,heat=0.,salt=0.,limited=0.;
    if(k<cells) {
        int x=axis==0?(side?nx-1:0):(axis==1?k/nz:k/ny);
        int y=axis==0?k/nz:(axis==1?(side?ny-1:0):k%ny);
        int z=axis==2?(side?nz-1:0):k%nz;
        int site=(x*ny+y)*nz+z, gx=origin+x;
        const double *vel=u+3*site;
        double uu=vel[0]*vel[0]+vel[1]*vel[1]+vel[2]*vel[2];
        // Physical bottom/top intersections retain their halfway wall/mirror
        // link treatment. Other lateral cut nodes use the pressure outlet.
        bool extrapolate=LATERAL_RESERVOIR && z>0 && z<nz-1;
        int shift_x=(gx==0 && !mx)-(gx==global_nx-1);
        int shift_y=(y==0 && !my)-(y==ny-1);
        if(extrapolate){
            if(axis==0 || shift_x==0)
                reservoir_pressure(site,site+shift_x*ny*nz+shift_y*nz,nx*ny*nz,fp,vel,shift_x,shift_y,fdst);
        }
        #pragma unroll
        for(int i=1;i<19;i++) if(!extrapolate && e[i][axis]==-sign) {
            // Diagonals crossing either solid plate belong to that plate.
#if LATERAL_RESERVOIR
            if((z==0 && e[i][2]>0) || (z==nz-1 && e[i][2]<0)) continue;
#endif
            if(axis>0 && open_face(0,e[i][0],gx,global_nx,mx)<face) continue;
            if(axis>1 && open_face(1,e[i][1],y,ny,my)<face) continue;
            double eu=e[i][0]*vel[0]+e[i][1]*vel[1]+e[i][2]*vel[2];
            double weight=i<=6?1./18.:1./36.;
            double pb=LATERAL_RESERVOIR?bath_pressure(shift_x,shift_y,vel,uu):0.;
            fdst[19*site+i]=-fp[19*site+opp[i]]+2.*weight*(4.5*eu*eu-1.5*uu+3.*pb);
        }
        int outward=1+2*axis+(side?0:1), incoming=opp[outward];
        double un=sign*vel[axis];  // >0 leaves the retained bath
        vol=-un;
        // The heat lattice transports (T-T_ambient)u. Inflow from the warm
        // bath has zero thermal anomaly; outflow carries the old local anomaly.
        double jp_t=un>0.?un*(t[site]-1.):0.;
        double reflected=tp[7*site+outward];
        double received=reflected-jp_t;
        heat=received-reflected;
        int faces[6], count=0;
        if(gx==0 && !mx) faces[count++]=0;
        if(gx==global_nx-1) faces[count++]=1;
        if(y==0 && !my) faces[count++]=2;
        if(y==ny-1) faces[count++]=3;
#if !LATERAL_RESERVOIR
        if(z==0) faces[count++]=4;
        if(z==nz-1) faces[count++]=5;
#endif
        int wall_link=LATERAL_RESERVOIR?(z==0?5:(z==nz-1?6:-1)):-1;
        thermal_reservoir(face,faces,count,x>=core_begin && x<core_end,wall_link,vel,t[site]-1.,
            tp+7*site,tdst+7*site,heat_redistributed,err);
        if(salted) {
            // The incoming activity is unity in pure liquid q=1+delta.
            double jp_h=un*((un>=0.?m[site]:1.+delta)-salt_ref);
            reflected=hp[7*site+outward];
            // Same finite donor bound as each conservative internal H link.
            // A reservoir can supply incoming salt without a finite donor cap.
            double actual=jp_h>reflected?reflected:jp_h;
            limited=jp_h-actual;
            received=reflected-actual;
            if(reflected<0. || !isfinite(reflected) || !isfinite(jp_h) || !isfinite(received)) atomicCAS(err,0,372);
            hdst[7*site+incoming]=received;
            salt=received-reflected;
        }
        if(x<core_begin || x>=core_end) vol=heat=salt=limited=0.;
    }
    // One atomic operation per warp/column and face (skipped for exact zero).
    for(int offset=16;offset;offset/=2) {
        vol+=__shfl_down_sync(0xffffffff,vol,offset);
        heat+=__shfl_down_sync(0xffffffff,heat,offset);
        salt+=__shfl_down_sync(0xffffffff,salt,offset);
        limited+=__shfl_down_sync(0xffffffff,limited,offset);
    }
    if((threadIdx.x&31)==0) {
        if(vol!=0.) atomicAdd(ledger+3*face,vol);
        if(heat!=0.) atomicAdd(ledger+3*face+1,heat);
        if(salt!=0.) atomicAdd(ledger+3*face+2,salt);
        if(limited!=0.) atomicAdd(limited_export+face,limited);
    }
}
