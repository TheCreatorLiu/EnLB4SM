"""Run closed adiabatic tank trajectories with the archived salinity-dependent material table."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import sys
import tarfile

import numpy as np

HERE = Path(__file__).resolve().parent
ARCHIVE_SHA256 = "3240d018e71593b98649d76b1bddc101ca13a138c0bdea5a2fb3178c0992d142"


def prepare(archive):
    return HERE / "solver" / "src" / "waasdorp_axisymmetric"


def smoke(ax, cfg, cp):
    from wall_temperature import initial_theta
    nr, _, nz = cfg["shape"]
    s = ax.initial(cfg, cp)
    phi = cp.sum(s["g"], axis=-1)-2.
    theta = cp.sum(s["t"], axis=-1)-1.
    r0, z0 = np.ix_(np.arange(nr)+.5, np.arange(nz)+.5-nz/2)
    expected = initial_theta(r0, z0, cfg, np, cfg["wall_profile"])
    assert np.allclose(theta.get()[:,0,:],expected,rtol=0,atol=1e-14)
    ice = phi.get()[:,0,:] >= 0.
    temperature_C = theta.get()[:,0,:]*cfg["T_scale"]+cfg["T_offset"]
    assert np.allclose(temperature_C[ice], -16., rtol=0, atol=1e-12)
    assert np.allclose(temperature_C[~ice], 20., rtol=0, atol=1e-12)
    assert np.max(np.abs(np.r_[temperature_C[-1,:],temperature_C[:,0],temperature_C[:,-1]]-20.))<1e-12
    assert ("h" in s) == bool(cfg["c0"])
    salt_max = 0.
    if cfg["c0"]:
        salt = cfg["c0"]*cp.sum(s["h"],axis=-1)/((1.-phi)/2+cfg["delta"])
        salt_max = float(salt.max())
        assert np.isclose(salt_max,cfg["c0"],rtol=0,atol=1.e-12)
    # Vary T at all boundaries to test the native reflection on every exterior link.
    trial=.45+.12*cp.asarray((r0/nr)**2+(z0/nz)**2)[:,None,:]
    s["t"] = ax.thermal_init(trial,cp.zeros(phi.shape+(3,)),cp,1.)
    step = ax.Meridian(cfg,cp)
    b = {k:cp.empty_like(a) for k,a in s.items()}
    step(s,b)
    cp.cuda.Device().synchronize()
    assert int(step.err.get()[0]) == 0
    tp=step.tp.get()[:,0,:]; td=b["t"].get()[:,0,:]
    face=step.face_check.get()[-1,0,:,0]+step.u.get()[-1,0,:,0]
    assert np.max(np.abs(face))<1e-14
    assert np.max(np.abs(step.face_check.get()[...,1]))<1e-12
    for inc,outgoing in ((2,1),(6,8),(7,5)):
        assert cp.array_equal(b["f"][-1,...,inc],step.fp[-1,...,outgoing])
    if cfg["c0"]:
        assert cp.array_equal(b["h"][-1,...,2],step.hp[-1,...,1])
    assert not bool(cp.any(step.salt_net))
    checks = {
        "bottom": (td[:,0,5]-tp[:,0,6],0.),
        "top": (td[:,-1,6]-tp[:,-1,5],0.),
        "outer": (td[-1,:,2]-tp[-1,:,1],0.),
        "axis": (td[0,:,1]-tp[0,:,2],np.zeros(nz))}
    errors = {n:float(np.max(np.abs(a-b))) for n,(a,b) in checks.items()}
    assert max(errors.values())<1e-13
    metadata=dict(boundary_flux_max_abs_errors=errors,initial_T_range_C=[float(36*expected.min()-16),
                  float(36*expected.max()-16)],initial_phi_min=float(phi.min()),initial_salt_max=salt_max)
    metadata.update(ice_cell_range_C=[temperature_C[ice].min(),temperature_C[ice].max()],
                    liquid_cell_range_C=[temperature_C[~ice].min(),temperature_C[~ice].max()],
                    prescribed_normal_heat_flux_W_m2=0.,max_wall_normal_speed_lu=float(np.abs(face).max()),
                    outer_salt_flux=0.,outer_flow_halfway_bounce_verified=True)
    (HERE/f"wall_preflight_{100*cfg['c0']:g}.json").write_text(json.dumps(metadata,indent=2))
    print(json.dumps(metadata),flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=("smoke","run"))
    parser.add_argument("--profile",default="liquid20",choices=("liquid20",))
    parser.add_argument("--archive",type=Path,default=HERE.parent/"legacy_eps2_other_wt"/"deploy.tgz")
    parser.add_argument("--end-s",type=float,default=600.)
    parser.add_argument("--dt-ms",type=float,choices=(1.,),default=1.)
    parser.add_argument("--wt",type=float,choices=(0.,3.4,7.,10.),required=True)
    parser.add_argument("--resume",type=Path)
    parser.add_argument("--out",type=Path,default=HERE/"run")
    a=parser.parse_args()
    sys.path.insert(0,str(prepare(a.archive)))
    import cupy as cp
    import meridian as ax
    from wall_temperature import thermal_boundaries
    baseline_specialize=ax.specialize
    ax.specialize=lambda *args,**kwargs:thermal_boundaries(baseline_specialize(*args,**kwargs))
    baseline_settings=ax.settings
    def settings(*args,**kwargs):
        kwargs["conductive_source"]="faces"
        cfg=baseline_settings(*args,**kwargs)
        assert cfg["conductive_source"]=="faces"
        assert (cfg["dx_m"],cfg["dt_s"],cfg["eps"],cfg["shape"])==(.001,.001,2.,[150,1,500])
        assert abs(cfg["c0"]*100.-a.wt)<1e-12
        cfg.update(wall_profile=a.profile,temperature_boundary="zero normal heat flux at r=R and z=0,H; axis symmetric",
                   initial_liquid_C=20.,radial_condition="closed, stationary, impermeable to salt and fluid")
        return cfg
    ax.settings=settings
    if a.mode=="smoke":
        smoke(ax,settings(a.wt,cells=120,dt_s=a.dt_ms*.001,phase_width_mm=2.),cp)
    else:
        import run
        sys.argv=[run.__file__,"--out",str(a.out),"--wt",str(a.wt),"--phase-width-mm","2",
                  "--dt-ms",str(a.dt_ms),"--end-s",str(a.end_s),
                  "--checkpoint-every",str(round(100000/a.dt_ms))]
        if a.resume:
            sys.argv.extend(["--resume",str(a.resume)])
        run.main()


if __name__=="__main__":
    main()
