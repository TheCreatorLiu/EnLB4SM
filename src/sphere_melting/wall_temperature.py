"""Thermal-only adaptations to the archived 7 wt% axisymmetric solver."""


def initial_theta(r, z, c, xp, mode):
    """Initial cell-centre temperatures on either side of the geometric ice surface."""
    if mode != "liquid20":
        raise ValueError(mode)
    ice = r*r + z*z <= (.5*c["cells"])**2
    temperature_C = xp.where(ice, c["ice_C"], c["initial_liquid_C"])
    return (temperature_C-c["T_offset"])/c["T_scale"]


def thermal_boundaries(code):
    """Use the native adiabatic reflecting links at all walls and retain closed flow and salt transport."""
    def replace(old, new):
        nonlocal code
        if code.count(old) != 1:
            raise ValueError("Frozen source mismatch: " + old[:90])
        code = code.replace(old, new)

    replace("#define HEAT_OPEN_AXES 1", "#define HEAT_OPEN_AXES 0")
    # A stationary radial tank wall uses the half-link bounce already performed
    # by tank_stream_fg and saltfaces. The pressure/open-salt overwrite is removed.
    if "#define AXI_SALTED 1" in code:
        replace("#define SALT_OPEN_AXES 1", "#define SALT_OPEN_AXES 0")
    else:
        assert "#define AXI_SALTED 0" in code and "#define SALT_OPEN_AXES" not in code
    start=code.index('extern "C" __global__ void radial_boundary(')
    body=code.index("{",start)+1
    end=code.index("\n}",body)
    assert "donor=i-NZ" in code[body:end] and "salt_net[z]+=" in code[body:end]
    code=code[:body]+"""
    // The wall links for F, T and H have been completed by their respective kernels.
    """+code[end:]
    # Require zero integrated vertical discharge at every horizontal face. Then
    # its radial integral supplies a divergence-free field with zero side flux.
    replace("double radial_discharge=0.;","""
    double mean_top=0.,mean_bottom=0.;
    for(int j=0;j<NX;j++){
        int i=j*NZ+z;
        if(z+1<NZ)mean_top+=radius(i)*.5*(u[3*i+2]+u[3*(i+1)+2]);
        if(z)mean_bottom+=radius(i)*.5*(u[3*i+2]+u[3*(i-1)+2]);
    }
    mean_top/=.5*NX*NX; mean_bottom/=.5*NX*NX;
    double radial_discharge=0.;""")
    replace("double previous=radial_discharge;", "top-=mean_top; bottom-=mean_bottom; double previous=radial_discharge;")
    replace("double radial=radial_discharge/(j+1.);","double radial=(j+1==NX)?0.:radial_discharge/(j+1.);")
    return code
