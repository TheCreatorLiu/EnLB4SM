"""Pressure D3Q19 MRT with a quadrature-orthogonal deviatoric-stress basis."""
from functools import lru_cache

import numpy as np

from flow3d import _C, _M, _M_INV, _WEIGHTS, _relaxation


@lru_cache(maxsize=16)
def pressure_relaxation(nu):
    """Return the row-vector collision matrix used by the Guo force split.

    Only the right projection of the five traceless shear moments changes.
    The trace, odd moments, all 19 relaxation eigenvalues and the physical
    shear viscosity have their original values.
    """
    original = _relaxation(nu).T
    shear_rate = 1. / (.5 + 3.*nu)
    speed_squared = np.sum(_C**2, axis=1)
    traceless = _C[:, :, None]*_C[:, None, :] - speed_squared[:, None, None]*np.eye(3)/3.
    # <Q_ab,Q_cd>_w isotropically reproduces deviatoric stresses; cs²=1/3.
    gram = np.einsum("iab,jab->ij", traceless, traceless)
    shear = _WEIGHTS[:, None]*gram/(2.*(1./3.)**2)
    raw_shear = _M_INV[:, 5:10] @ _M[5:10]
    result = original + (shear_rate - 1.)*(shear - raw_shear)
    return np.ascontiguousarray(result.T)
