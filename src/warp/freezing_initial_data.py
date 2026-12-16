"""Initial data only. No analytical time-dependent reference is claimed."""
import numpy as np
class Reference:
 def __init__(self,case):
  self.c=case;self.coeff={"Ci":case["initial_normalized_liquid_concentration"]}
 def front(self,t):
  return None
 def profiles(self,x,t,y=None,initial=False):
  x=np.asarray(x)
  if initial:
   T=np.full_like(x,self.c["initial_temperature"])
   cl=np.full_like(x,.03*self.c["initial_normalized_liquid_concentration"])
   return T,np.where(x<self.c["initial_interface"],cl,0.),cl
  nan=np.full_like(x,np.nan)
  return nan,nan,nan
