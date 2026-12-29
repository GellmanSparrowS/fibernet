# SPDX-License-Identifier: MIT
"""Shared reference axes and resource bounds for geometrically exact frames."""
import numpy as np
from scipy.spatial.transform import Rotation

# Pilot resource bounds; these do not certify convergence or sparse fill-in.
_MAX_FRAME_EDGES = 160
_MAX_NATIVE_SEGMENTS = 1024

def frame(v):
    x=v/np.linalg.norm(v)
    choices=[]
    for e in np.eye(3)[[1,2,0]]:
        y=e-x*(e@x)
        if np.linalg.norm(y)<1e-8:continue
        y/=np.linalg.norm(y)
        R=np.column_stack([x,y,np.cross(x,y)])
        choices.append((abs(R[0,2]),R))
    worst,R=min(choices,key=lambda y:y[0])
    angles=Rotation.from_matrix(R).as_euler('XYZ')
    if abs(angles[1])>1.3: raise ValueError("near parameterization singularity")
    return R,angles
