"""H candidate: advect m - q*a_infinity, a_infinity = 1."""
import numpy as np
from kernels import Step, change
from repair_boundary.reservoir import Reservoir


def capacity_flux_source(code):
    # Apply after generating the balanced constant-reference H. Both sides of
    # every face, the predictor, donors, and reconstruction use their own q.
    for i in ('left','right','i','r'):
        term='m['+i+']-SALT_REF'
        expected=2 if i in ('i','r') else 1
        if code.count(term)!=expected:
            raise ValueError('Capacity H interface changed: '+term)
        code=code.replace(term,'m['+i+']-q['+i+']')
    code=change(code,'1.-SALT_REF/m[i]','1.-q[i]/m[i]')
    code=change(code,'double slope(const double *m,int i,int k)',
                'double slope(const double *m,const double *q,int i,int k)')
    code=change(code,'double l=m[i]-m[nb(i,k,-1)],r=m[nb(i,k,1)]-m[i];',
                'int il=nb(i,k,-1),ir=nb(i,k,1); double a=m[i]-q[i];'
                'double l=a-(m[il]-q[il]),r=(m[ir]-q[ir])-a;')
    return change(code,'slope(m,i,k):-slope(m,r,k)','slope(m,q,i,k):-slope(m,q,r,k)')


class CapacityReservoir(Reservoir):
    def __init__(self,c,cp):
        class Build:
            zeros=staticmethod(cp.zeros)
            float64=cp.float64
            def RawKernel(self,source,name,options):
                source=change(source,'const double *m,double *fdst','const double *m,const double *phi,double *fdst')
                source=change(source,'double jp_h=un*((un>=0.?m[site]:1.+delta)-salt_ref);',
                    'double jp_h=un*(un>=0.?m[site]-(.5*(1.-phi[site])+delta):0.);')
                return cp.RawKernel(source,name,options=options)
        super().__init__(c,Build())

    def __call__(self,step,dest):
        dims=tuple(np.int32(n) for n in self.shape)
        self.kernel(self.grid,(128,),(*dims,*self.slab,self.mx,self.my,self.has_salt,self.delta,self.salt_ref,
            step.fp,step.tp,step.hp,step.u,step.t,step.mass,step.new,
            dest['f'],dest['t'],dest['h'],self.ledger,self.limited_export,self.heat_redistributed,step.err))


class CapacityStep(Step):
    def __init__(self,c,cp):
        super().__init__({**c,'salt_advection':'capacity-anomaly'},cp)
