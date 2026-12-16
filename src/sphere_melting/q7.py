"""D3Q7 axial scalar lattice from scalard3q7.cpp (lattice dx=dt=1)."""
import numpy as np

E = np.array([[0,0,0], [1,0,0], [-1,0,0], [0,1,0], [0,-1,0], [0,0,1], [0,0,-1]])
W = np.array([.25] + [.125]*6)
CS2 = .25
