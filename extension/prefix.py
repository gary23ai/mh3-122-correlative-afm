"""Conditional next-action check on a common measured prefix.

This is a diagnostic of ranking, not a permutation test of complete episodes.
The later input follows the factual GP trajectory regardless of which action
the counterfactual comparator would have taken.
"""
import numpy as np
from pathlib import Path
import sys,json
from policy import Agent
from selfreg import Env, SCALES, robust_z, _argmax_T, _shift_um, spread, detrend_tile
def replay(name,ep):
    env=Env(name)
    target={int(env.el[j]) for j in env.top5}
    env.el=np.arange(len(env.tl))
    allxy=np.array([env.tl[i][:2] for i in env.el])
    a=Agent(allxy,'mean')
    T=env.T0.copy()
    maps=[None]*len(SCALES);weights=[0.]*len(maps)
    rng=np.random.default_rng(12217)
    result=[]
    for step in range(10):
        x=env.scores(T)
        options=[]
        if step>=3:
            for j in range(201):
                tmp=Agent(allxy,'mean' if j else 'survey')
                tmp.paid=a.paid.copy()
                tmp.values=rng.permutation(a.values).tolist() if j else a.values.copy()
                ix,_=tmp.buy(x)
                options.append(ix)
        ix,s=a.buy(x)
        assert ix==ep['trace'][step]['idx']
        yy=spread(detrend_tile(env.N.afm[env.tl[ix][2]]))
        a.observe(yy)
        ms,w=env.tile_maps(ix)
        for k,m in enumerate(ms):
            if m is None:continue
            maps[k]=m*w if maps[k] is None else maps[k]+m*w
            weights[k]+=w
        cand,b=_argmax_T(env,maps,weights)
        if step>0 and b is not None and robust_z(b['mm'])>=6 and (_shift_um(env.N,cand,T)>.05 or abs(cand['a']-T['a'])>1e-6):
            T=cand
        if options:
            result.append(dict(step=step+1,actual=ix,survey=options[0],shuffled=options[1:]))
    def score(r):return int(r in target)
    totals=[sum(score(d['shuffled'][j]) for d in result) for j in range(200)]
    return dict(log=result,targets=sorted(target),GP=sum(score(d['actual']) for d in result),
        survey=sum(score(d['survey']) for d in result),permuted_average=float(np.mean(totals)),
        permuted_range=np.quantile(totals,[.025,.975]).tolist())
if __name__=='__main__':
    ref,out=map(Path,sys.argv[1:3]);out.mkdir(exist_ok=True,parents=True)
    summary={}
    for p in sorted(ref.glob('*.json')):
        episode=next(t for t in json.loads(p.read_bytes()) if t['arm']=='mean' and t['offset']==0.)
        r=replay(p.stem,episode)
        (out/p.name).write_text(json.dumps(r,indent=2))
        summary[p.stem]={k:v for k,v in r.items() if k!='log'}
        print(p.name,summary[p.stem],flush=True)
    (out/'metrics.json').write_text(json.dumps(summary,indent=2))
