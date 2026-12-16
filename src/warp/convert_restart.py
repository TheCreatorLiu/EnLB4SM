"""Explicit CPU conversion. Never infer that an unmarked population is p.

Old background/residual checkpoints can be converted to Stage A; Stage B
switching is a separate declared numerical change, not a storage conversion.
"""
from pathlib import Path
import argparse, hashlib, json
import numpy as np

def convert(source, target):
    source=Path(source); target=Path(target)
    if target.exists():raise FileExistsError(target)
    with np.load(source,allow_pickle=False) as z:
        data={k:z[k].copy() for k in z.files}
    if 'thermal_storage_schema' in data:
        raise ValueError('Already marked checkpoint; use a schema-specific restore')
    if not all(k in data for k in ['thermal_background','thermal_pop','thermal_dst']):
        raise ValueError('Unrecognized residual/background schema')
    weights=np.array([4/9]+[1/9]*4+[1/36]*4,dtype=np.float64)
    b=data.pop('thermal_background')
    if b.dtype!=np.float64:raise ValueError('Expected FP64 background')
    for k in ['thermal_pop','thermal_dst']:
        if data[k].dtype!=np.float64:raise ValueError('Expected FP64 population')
        data[k]+=weights*(1+b[:,:,None])
    recovered=data['thermal_pop'].sum(2)-1
    error=float(abs(recovered-data['thermal_temp']).max()) if 'thermal_temp' in data else None
    if error is not None and error>5e-12:raise ValueError('Recovered T mismatch')
    data['thermal_storage_schema']=np.array('direct-p-v2')
    data['thermal_scheme']=np.array('A')
    data['thermal_sigma']=np.array(1.,dtype=np.float64)
    # These new counters are diagnostics, not physical fields. Old checkpoints
    # do not contain them; explicitly start their observation interval here.
    shape=data['thermal_pop'].shape[:2]
    data['thermal_diagnostics']=np.zeros((*shape,12),dtype=np.float64)
    extrema=np.zeros((*shape,7),dtype=np.float64);extrema[:,:,:4]=1.e30
    data['thermal_extrema']=extrema
    np.savez_compressed(target,**data)
    receipt={'input_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
             'output_sha256':hashlib.sha256(target.read_bytes()).hexdigest(),
             'schema':'direct-p-v2','scheme':'A','sigma':1.,'T_Linf':error,
             'physical_state_reset':False,'old_input_modified':False,
             'new_diagnostic_counters_initialized':True,
             'diagnostic_interval_start_step':int(data.get('step',0))}
    target.with_suffix('.json').write_text(json.dumps(receipt,indent=2))
    return receipt

def restore_arrays(thermal, data):
    if str(data['thermal_storage_schema'])!='direct-p-v2':raise ValueError('Unsupported schema')
    if str(data['thermal_scheme'])!=thermal.scheme:raise ValueError('Explicit scheme match required')
    if float(data['thermal_sigma'])!=1.:raise ValueError('Gauge mismatch')
    import warp as wp
    arrays=[('thermal_'+name,array) for name,array in vars(thermal).items()
            if isinstance(array,wp.array)]
    for key,array in arrays:
        if key not in data:raise ValueError('Missing restart array '+key)
        if data[key].dtype!=np.float64 or data[key].shape!=tuple(array.shape):
            raise ValueError('Restart shape/precision mismatch '+key)
    for key,array in arrays:array.assign(data[key])

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('target');a=p.parse_args()
    print(json.dumps(convert(a.source,a.target)))
