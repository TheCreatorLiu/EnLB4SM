// F pull on cell-centred mirror planes and impermeable physical tank faces.
// mirror_dir[mask][i] reverses only components normal to the crossed mirrors.
extern "C" __global__ void tank_stream_fg(const double *fp,const double *gp,
        const double *phi,double *f,double *g,double *newphi,double *grad) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=NN) return;
    int x=k/(NY*NZ), y=(k/NZ)%NY, z=k%NZ;
    for(int i=0;i<19;i++) {
        int a=x-e[i][0], b=y-e[i][1], d=z-e[i][2];
        bool wall=a>=NX || b>=NY || d<0 || d>=NZ || (a<0 && !MX) || (b<0 && !MY);
        if(wall) f[19*k+i]=fp[19*k+opp[i]];
        else {
            int mask=(a<0) + 2*(b<0) + 4*(d>=NZ);
            int j=cell(max(a,0),max(b,0),min(d,NZ-1));
            f[19*k+i]=fp[19*j+mirror_dir[mask][i]];
        }
        if(i<7) {
            bool crossing=wall || a<0 || b<0 || d>=NZ;
            g[7*k+i]=crossing ? gp[7*k+opp[i]] : gp[7*cell(a,b,d)+i];
        }
    }
    newphi[k]=sum7(g+7*k)-2.;
    for(int axis=0;axis<3;axis++)
        grad[3*k+axis]=(g[7*k+2*axis+2]-g[7*k+2*axis+1])/(.25*(.5+4.*DG));
}

extern "C" __global__ void tank_stream_t(const double *post,double *dest) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=NN) return;
    int x=k/(NY*NZ), y=(k/NZ)%NY, z=k%NZ;
    for(int i=0;i<7;i++) {
        int a=x-e[i][0], b=y-e[i][1], d=z-e[i][2];
        bool crossing=a<0 || a>=NX || b<0 || b>=NY || d<0 || d>=NZ;
        dest[7*k+i]=crossing ? post[7*k+opp[i]] : post[7*cell(a,b,d)+i];
    }
}
