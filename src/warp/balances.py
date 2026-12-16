"""FP64 observations at the end of an accepted step. No solver writes."""
import warp as wp


@wp.kernel
def conserved_fields(h: wp.array3d(dtype=wp.float64),
                     temperature: wp.array2d(dtype=wp.float64),
                     initial_temperature: wp.array2d(dtype=wp.float64),
                     ledger: wp.array3d(dtype=wp.float64),
                     salt: wp.array2d(dtype=wp.float64),
                     thermal_defect: wp.array2d(dtype=wp.float64)):
    i, j = wp.tid()
    carrier = wp.float64(0.0)
    for k in range(9):
        carrier += h[i, j, k]
    salt[i, j] = carrier
    defect = temperature[i, j] - initial_temperature[i, j]
    for k in range(4):
        defect -= ledger[i, j, k]
    thermal_defect[i, j] = defect


@wp.kernel
def store_balance(salt: wp.array(dtype=wp.float64), thermal: wp.array(dtype=wp.float64),
                  history: wp.array2d(dtype=wp.float64), step: int, cells: int):
    history[step, 0] = salt[0]
    history[step, 1] = thermal[0] / wp.float64(cells)
