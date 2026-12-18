"""Prospective AFM tile selection. Full 10x10 availability, explicit cost,
post-episode scorer. The field, values and scores never enter the policy object.
Run from the same location as selfreg.py with MH122_DATA set.
"""
import numpy as np
import argparse, json, time
from pathlib import Path
from scipy.stats import rankdata
from selfreg import Env, SCALES, robust_z, _argmax_T, _shift_um, spread, detrend_tile

class Agent:
    def __init__(self, coords, arm):
        self.coords=coords
        self.arm=arm
        self.paid=[]
        self.values=[]
    def buy(self, survey):
        # Rank prior in [0,1]. Missing survey values go last.
        x=(rankdata(survey)-1)/(len(survey)-1)
        x[~np.isfinite(survey)]=-1.
        mu=x.copy()
        u=np.zeros_like(x)
        if len(self.paid)>=3 and self.arm!='survey':
            # GP residual conditioned on the order of observed relief, recomputed
            # in current coordinates. The covariance couples adjacent tiles and
            # sites with similar survey relief. No frame identifier or hit flag.
            ix=np.array(self.paid)
            v=np.asarray(self.values)
            good=np.isfinite(v)
            ix=ix[good]
            if len(ix)>=3:
                y=(rankdata(v[good])-.5)/len(ix)
                if self.arm=='shuffle':
                    y=np.random.default_rng(1700+len(self.paid)).permutation(y)
                residual=y-(rankdata(x[ix])-.5)/len(ix)
                dist=((self.coords[:,None,:]-self.coords[ix][None,:,:])**2).sum(-1)
                K=.7*np.exp(-dist/4.5)+.3*np.exp(-((x[:,None]-x[ix])/.20)**2/2)
                gain=np.linalg.solve(K[ix]+.4*np.eye(len(ix)),K.T).T
                mu+=.30*(gain@residual)
                u=.30*np.sqrt(np.maximum(0,1-(gain*K).sum(1)))
        score=mu+(.25*u if self.arm=='ucb' else 0.)
        score[self.paid]=-np.inf
        j=int(np.argmax(score))
        self.paid.append(j)
        return j,dict(prior=float(x[j]),estimate=float(mu[j]),sd=float(u[j]),utility=float(score[j]))
    def observe(self,v):
        self.values.append(v)

def run(env,arm,n,offset,restricted):
    original=env.el.copy()
    targets={int(original[j]) for j in env.top5}
    if not restricted:env.el=np.arange(len(env.tl))
    start=env.T0
    dx,dy=offset if isinstance(offset,tuple) else (offset,-offset)
    T=env.T0=dict(start,tx=start['tx']+dx*env.R,ty=start['ty']+dy*env.R)
    coords=np.array([env.tl[i][:2] for i in env.el])
    a=Agent(coords,arm)
    maps=[None]*len(SCALES)
    weights=[0.]*len(SCALES)
    trace=[]
    for t in range(n):
        j,row=a.buy(env.scores(T))
        idx=int(env.el[j])
        y=spread(detrend_tile(env.N.afm[env.tl[idx][2]]))
        a.observe(y)
        ms,w=env.tile_maps(j)
        for k,m in enumerate(ms):
            if m is None:continue
            maps[k]=m*w if maps[k] is None else maps[k]+m*w
            weights[k]+=w
        cand,b=_argmax_T(env,maps,weights)
        z=robust_z(b['mm']) if b is not None else None
        ok=t>0 and z is not None and z>=6
        if ok and (_shift_um(env.N,cand,T)>.05 or abs(cand['a']-T['a'])>1e-6):
            T=cand
        trace.append(dict(step=t+1,idx=idx,measured=float(y) if np.isfinite(y) else None,
                          z=float(z) if z is not None else None,update=bool(ok),**row))
    env.el=original
    env.T0=start
    # Scoring is retrospective, including queries outside the reference footprint.
    hits=np.cumsum([r['idx'] in targets for r in trace])
    b3=int(np.argmax(hits>=3)+1) if hits[-1]>=3 else None
    return dict(arm=arm,offset=offset,support='eligible' if restricted else 'all',
                b3=b3,hits={str(k):int(hits[k-1]) for k in (5,10,15,20) if k<=n},trace=trace)
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--fields',nargs='+',default=['brass','polymer','polymer_broad','wire'])
    p.add_argument('--offsets',type=float,nargs='+',default=[0.,-.15,.15])
    p.add_argument('--arms',nargs='+',default=['survey','mean','ucb','shuffle'])
    p.add_argument('--axial',action='store_true')
    args=p.parse_args()
    if args.axial:
        args.offsets=[(.15,0.),(-.15,0.),(0.,.15),(0.,-.15)]
    args.out.mkdir(exist_ok=True,parents=True)
    for name in args.fields:
        env=Env(name)
        results=[]
        for off in args.offsets:
            for arm in args.arms:
                t=time.time()
                v=run(env,arm,20,off,False)
                print(name,off,arm,v['b3'],v['hits'],round(time.time()-t,1),flush=True)
                results.append(v)
                (args.out/(name+'.json')).write_text(json.dumps(results,indent=2,allow_nan=False))
if __name__=='__main__':main()
