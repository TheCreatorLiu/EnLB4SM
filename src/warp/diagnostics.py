"""CPU summaries of existing probe returns; no extra numerical advancement."""
import numpy as np

def thermal_diagnostics(thermal, velocity=None, dx=1., dt=1.):
    d=thermal.diagnostics.numpy(); e=thermal.extrema.numpy()
    names=['peq_min','p_before_min','p_after_collision_min','gamma_minus_inverse_beta',
           'flux_ghost_inner','ghost_inner','ADE_C','cross_gamma','ADE_gamma',
           'alpha','inverse_beta','temperature_before_collision']
    result={'stage':thermal.scheme, 'restart_schema':'direct-p-v2',
        'background_gpu_arrays':0, 'MUSCL_launches':thermal.muscl_launches,
        'equilibrium': 'w*(T+sigma), J=0, Pi=0' if thermal.scheme=='A' else 'M=T+sigma, J=T*u, Pi=T*u*u',
        'last_collision':{n:{'min':float(d[:,:,i].min()),'max':float(d[:,:,i].max()),
                    'rms':float(np.sqrt(np.mean(d[:,:,i]**2)))} for i,n in enumerate(names)},
        'whole_run':{'peq_min':float(e[:,:,0].min()),'p_before_min':float(e[:,:,1].min()),
            'p_after_collision_min':float(e[:,:,2].min()),'alpha_min':float(e[:,:,3].min()),
            'abs_gamma_minus_inverse_beta_max':float(e[:,:,4].max()),
            'limiter_cell_steps':float(e[:,:,5].sum()),'total_cell_steps':float(e[:,:,6].sum())}}
    steps=result['whole_run']['total_cell_steps']
    result['whole_run']['limiter_fraction']=result['whole_run']['limiter_cell_steps']/steps if steps else 0.
    if velocity is not None:
        u=np.asarray(velocity,dtype=np.float64)
        # Flow cases: x-periodic, reflected/impermeable y exterior. Report
        # centred cell divergence and the exact face averaging used by old MUSCL.
        gx=(np.roll(u[:,:,0],-1,0)-np.roll(u[:,:,0],1,0))*.5
        up=np.concatenate((u[:,1:,1],-u[:,-1:,1]),axis=1)
        um=np.concatenate((-u[:,:1,1],u[:,:-1,1]),axis=1)
        div=(gx+(up-um)*.5)/dt
        result['div_u_physical']={'min':float(div.min()),'max':float(div.max()),
                                 'rms':float(np.sqrt(np.mean(div*div))), 'units':'inverse benchmark time'}
        result['T_div_u_RMS']=float(np.sqrt(np.mean((thermal.temp.numpy()*div)**2)))
    return result
