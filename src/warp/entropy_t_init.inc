@wp.kernel
def thermal_initialize(temp: wp.array2d(dtype=wp.float64), pop: wp.array3d(dtype=wp.float64), phi: wp.array2d(dtype=wp.float64), tau: wp.array2d(dtype=wp.float64)):
    i, j = wp.tid()
    pp = phi[i, j]
    cp = wp.float64(0.5) * ((wp.float64(1.0) + pp) * _fp64_m_CPS + (wp.float64(1.0) - pp) * _fp64_m_CPL)
    thermal = wp.float64(0.5) * ((wp.float64(1.0) + pp) * _fp64_m_kS + (wp.float64(1.0) - pp) * _fp64_m_kL) / cp
    tau[i, j] = wp.float64(0.5) + wp.float64(3.0) * thermal
    for q in range(9):
        pop[i, j, q] = _fp64_m_w[q] * (temp[i, j] + _fp64_T_ENTROPY_SHIFT)
for _precision_name, _precision_value in list(globals().items()):
    if not _precision_name.startswith('_fp64_'):
        globals()['_fp64_' + _precision_name] = wp.constant(wp.float64(_precision_value)) if isinstance(_precision_value, float) else _precision_value
for _precision_module in ['m', 'math']:
    if _precision_module in globals():
        for _precision_name, _precision_value in list(vars(globals()[_precision_module]).items()):
            globals()['_fp64_' + _precision_module + '_' + _precision_name] = wp.constant(wp.float64(_precision_value)) if isinstance(_precision_value, float) else _precision_value
