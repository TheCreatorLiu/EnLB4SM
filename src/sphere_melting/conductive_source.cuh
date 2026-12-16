// Supplied by the limited temperature-face transport kernel.
__device__ inline int thermal_neighbor(int i,int axis,int sign);

// Complete div(D grad T) to div(K grad T)/C using the same annular faces,
// harmonic averages, T^n and phi^(n+1) as the low-order conductive flux.
__device__ inline double capacity_face_source(int i,const double *temp,const double *phi,
                                              double capacity,double conductivity){
    const double d=conductivity/capacity;
    double source=0.;
    for(int axis=0;axis<=2;axis+=2){
        for(int side=-1;side<=1;side+=2){
            const int j=thermal_neighbor(i,axis,side);
            if(j==i)continue;  // No conductive exchange at an exterior face.
            const double fs=.5*(1.+phi[j]);
            const double cj=1.+(CPS-1.)*fs;
            const double kj=KL+(KS-KL)*fs;
            const double dj=kj/cj;
            const double kface=2.*conductivity*kj/(conductivity+kj);
            const double dface=2.*d*dj/(d+dj);
            source+=area(i,axis,side)*(kface/capacity-dface)*(temp[j]-temp[i]);
        }
    }
    return source;
}
