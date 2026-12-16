"""Localized kinetic-source consistency candidate; physical Jat is untouched.
For an un-limited current mode: j[n+1]=(1-1/tau) j[n]+K_AT.
Thus K_AT=J_AT/tau targets steady physical J_AT. No tau floor or D change.
Only eligible after AT_MOMENT_AUDIT plus the boundary-link gate.
"""
import warp as wp
@wp.kernel
def scale_at_request(physical:wp.array3d(dtype=wp.float64),tau:wp.array2d(dtype=wp.float64),
                     request:wp.array3d(dtype=wp.float64)):
    i,j=wp.tid()
    request[0,i,j]=physical[0,i,j]/tau[i,j]
    request[1,i,j]=physical[1,i,j]/tau[i,j]
