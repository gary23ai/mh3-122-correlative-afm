"""Initialize survey channels without full-field AFM alignment. Use original labels after acquisition."""
from selfreg import Env,LOADERS,cheap_map,tiles,gaussian_filter,edge,RADIUS_UM
import numpy as np
def open_env(name):
 e=Env.__new__(Env);e.name=name
 N=e.N=LOADERS[name]()
 e.T0=N.extra.get('vendor',N.nominal)
 e.tl=tiles(N.afm.shape)
 M,e.key=cheap_map(N)
 e.Mf=gaussian_filter(M,max(e.T0['a']/2,.5))
 e.fixed=edge(N.se,2.0) if name=='wire' else edge(N.se,max(.08/N.sem_px_um,1.0))
 e.sig_afm=1.0 if name=='wire' else max(.08/N.afm_px_um,1.0)
 e.R=int(round(RADIUS_UM[name]/N.sem_px_um));e.P=e.R+200
 e.fpad=np.pad(e.fixed,e.P,mode='constant',constant_values=float(np.median(e.fixed)))
 return e
