"""Pressure and upwind scalar flux at artificial truncation faces of the water bath."""
from pathlib import Path

import numpy as np

from flow3d import DIRECTIONS, OPPOSITE


def uses_reservoir(config):
    return config.get('boundary') in ('reservoir','lateral-reservoir')


def _int_array(data):
    if isinstance(data,(tuple,list)):
        return '{'+','.join(_int_array(item) for item in data)+'}'
    return str(data)


class Reservoir:
    """Post-streaming replacement on open cut faces, leaving the vertical mirrors alone.

    ledger[face,column] accumulates actual signed inward volume, transported thermal
    anomaly, and transported H in lattice units. Rows are x-/x+/y-/y+/z-/z+.
    With an H transport reference, physical advective salt exchange also includes
    that reference times the signed volume exchange. limited_export records the
    outward H flux withheld by finite link availability, by face.
    volume uses the boundary node's old-time velocity (the scalar advection velocity).
    heat_redistributed records the full outgoing heat demand that another T
    direction at the same node paid when a single reflected link was exhausted.
    ledger[:,1] accounts for the net heat exchange including that payment.
    """
    def __init__(self,config,cp):
        self.shape=tuple(config['shape'])
        nx,ny,nz=self.shape
        self.has_salt=np.int32(bool(config['c0']))
        self.delta=np.float64(config['delta'])
        self.salt_ref=np.float64(config.get('salt_transport_reference',0.))
        self.mx,self.my=(np.int32(m) for m in config['mirrors'][:2])
        self.ledger=cp.zeros((6,3),dtype=cp.float64)
        self.limited_export=cp.zeros(6,dtype=cp.float64)
        self.heat_redistributed=cp.zeros(6,dtype=cp.float64)
        self.set_slab(config.get('origin_x',0),config.get('global_nx',nx),
                      config.get('core_x_begin',0),config.get('core_x_end',nx))
        lateral=config.get('boundary')=='lateral-reservoir'
        surfaces=(ny*nz,nx*nz) if lateral else (ny*nz,nx*nz,nx*ny)
        self.grid=((max(surfaces)+127)//128,4 if lateral else 6)
        constants=f'#define LATERAL_RESERVOIR {int(lateral)}\n'
        constants+='__constant__ int e[19][3]='+_int_array(DIRECTIONS)+';\n'
        constants+='__constant__ int opp[19]='+_int_array(OPPOSITE)+';\n'
        source=Path(__file__).with_name('reservoir.cu').read_text(encoding='utf8')
        self.kernel=cp.RawKernel(constants+source,'reservoir',options=('--std=c++17','--fmad=false'))

    def set_slab(self,origin_x,global_nx,core_x_begin,core_x_end):
        nx=self.shape[0]
        if not (0<=origin_x<=global_nx-nx and 0<=core_x_begin<core_x_end<=nx):
            raise ValueError('Reservoir requires physical x window and nonempty owned interval')
        self.slab=tuple(np.int32(v) for v in (origin_x,global_nx,core_x_begin,core_x_end))

    def __call__(self,step,dest):
        dims=tuple(np.int32(n) for n in self.shape)
        self.kernel(self.grid,(128,),(
            *dims,*self.slab,self.mx,self.my,self.has_salt,self.delta,self.salt_ref,
            step.fp,step.tp,getattr(step,'hp',step.tp),step.u,step.t,
            getattr(step,'mass',step.t),dest['f'],dest['t'],dest.get('h',dest['t']),
            self.ledger,self.limited_export,self.heat_redistributed,step.err))
