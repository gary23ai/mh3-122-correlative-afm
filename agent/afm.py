"""Feedback selection of individual AFM tiles, using the original registration and GP."""
import sys, time, json, itertools,traceback
import numpy as np
from multiprocessing import get_context
from functools import lru_cache
from scipy.stats import rankdata
from selfreg import Env,SCALES,_argmax_T,robust_z,_shift_um,spread,detrend_tile
from policy import Agent
def candidates(xy,survey,paid,values):
 x=(rankdata(survey)-1)/(len(survey)-1)
 x[~np.isfinite(survey)]=-1.
 u=np.zeros_like(x);mu=x.copy()
 ix=np.asarray(paid,int)
 if len(ix)>=3:
  v=np.array(values);assert np.isfinite(v).all()
  y=(rankdata(v)-.5)/len(ix)
  r=y-(rankdata(x[ix])-.5)/len(ix)
  dist=((xy[:,None,:]-xy[ix][None,:,:])**2).sum(-1)
  K=.7*np.exp(-dist/4.5)+.3*np.exp(-((x[:,None]-x[ix])/.20)**2/2)
  gain=np.linalg.solve(K[ix]+.4*np.eye(len(ix)),K.T).T
  mu+=.30*(gain@r)
  u=.30*np.sqrt(np.maximum(0,1-(gain*K).sum(1)))
  d=np.sqrt(dist);mind=d.min(axis=1)
  nv=v[d.argmin(axis=1)]/max(v.max(),1.e-12)
  ne=(np.exp(-dist/3)*(v/v.max())).max(axis=1)
 else:mind=nv=ne=np.zeros_like(x)
 def pick(q):
  q=q.copy();q[ix]=-np.inf;return int(np.argmax(q))
 choices={}
 for letter,val in [('G',mu),('P',x),('U',mu+.25*u),('N',mu+.17*ne),('V',x+.12*mind.clip(0,4)/4)]:
  j=pick(val)
  if all(c[0]!=j for c in choices.values()):
   choices[letter]=[j]+[round(float(m[j]),3) for m in (x,mu,u,mind,nv)]
 # Check agreement on every prefix including alternative trajectories.
 g=Agent(xy,'mean');g.paid=list(paid);g.values=list(values)
 assert g.buy(survey)[0]==choices['G'][0]
 return choices
def field(req,key,name,off,pipe):
 try:
  if req.get('blind'):
   from blind import open_env
   env=open_env(name)
  else:
   env=Env(name);targets={int(env.el[j]) for j in env.top5}
  env.el=np.arange(len(env.tl))
  pos=env.T0
  env.T0=dict(pos,tx=pos['tx']+off[0]*env.R,ty=pos['ty']+off[1]*env.R)
  xy=np.array([t[:2] for t in env.tl])
  print('ready',name,off,env.R,flush=True,file=sys.stderr)
  @lru_cache(maxsize=max(4,min(65,int(1.1e9/(len(SCALES)*4*(env.R*2+1)**2)))))
  def maps(i):return env.tile_maps(i)
  @lru_cache(maxsize=220)
  def survey(a,y,x):return env.scores(dict(a=a,ty=y,tx=x))
  def state():return dict(paid=[],values=[],trace=[],T=env.T0,maps=[None]*len(SCALES),weights=[0.]*len(SCALES),z=None)
  groups=[(state(),req['arms'])]
  for t in range(1,21):
   plans={};batch={}
   for g,(st,arms) in enumerate(groups):
    tr=st['T'];paid=st['paid'];v=st['values']
    opts=candidates(xy,survey(tr['a'],tr['ty'],tr['tx']),paid,v)
    plans[g]=opts
    if t in req['steps'] and len(opts)>1:
     for arm in arms:
      if arm in ('codex','claude','joint'):
       batch[arm]=dict(history=[[i,round(h,5)] for i,h in zip(paid,v)],z=round(st['z'],2) if st['z'] is not None else None,actions=opts)
   if req.get('context'):
    for st,arms in groups:
     v=st['values']
     for arm in arms:
      if arm in batch:
       batch[arm].update(sinceBest=len(v)-int(np.argmax(v))-1,lastPolicies=[r['decision'] for r in st['trace'][-4:]],zTrend=[round(r['z'],1) if r['z'] is not None else None for r in st['trace'][-4:]])
   action={}
   if t in req['steps']:
    pipe.send(('batch',batch));action=pipe.recv()
   nxt=[]
   for g,(st,arms) in enumerate(groups):
    opts=plans[g];picks={}
    for arm in arms:
     choice=action.get(arm,'G')
     if arm=='survey' or arm=='alternating' and t%2==0:choice='P' if 'P' in opts else 'G'
     if arm=='rule' and t in req['steps'] and len(st['values'])>=6:
      v=st['values']
      if max(v[-3:])<=max(v[:-3]):choice=next((c for c in 'VPG' if c in opts))
     picks.setdefault(choice,[]).append(arm)
    for letter,members in picks.items():
     idx=opts[letter][0];assert idx not in st['paid']
     y=float(spread(detrend_tile(env.N.afm[env.tl[idx][2]])))
     md,w=maps(idx)
     mt=list(st['maps']);weights=list(st['weights'])
     for i,m in enumerate(md):
      if m is not None:
       mt[i]=m*w if mt[i] is None else mt[i]+m*w
       weights[i]+=w
     T=st['T'];cand,b=_argmax_T(env,mt,weights)
     z=robust_z(b['mm']) if b is not None else None
     if t>1 and z is not None and z>=6 and (_shift_um(env.N,cand,T)>.05 or abs(cand['a']-T['a'])>1e-6):T=cand
     row=dict(step=t,idx=idx,decision=letter,options=opts,measured=y,z=z,queried=[a for a in members if a in action])
     nxt.append((dict(paid=st['paid']+[idx],values=st['values']+[y],maps=mt,weights=weights,z=z,T=T,trace=st['trace']+[row]),members))
   groups=nxt
  if req.get('blind'):
   from pathlib import Path
   targets=set(json.loads(Path('/agent/score_only.json').read_bytes())[name])
  results=[]
  for st,arms in groups:
   hits=np.cumsum([i in targets for i in st['paid']]).tolist()
   for arm in arms:
    results.append(dict(id=key,field=name,offset=off,arm=arm,b3=hits.index(3)+1 if 3 in hits else None,hits=hits,targets=sorted(targets),trace=[dict({k:v for k,v in r.items() if k!='queried'},llm=arm in r['queried']) for r in st['trace']]))
  pipe.send(('results',results))
 except Exception:
  pipe.send(('error',traceback.format_exc()))
def run(req,exchange):
 ctx=get_context('fork')
 pipes=[];workers=[]
 for i,(f,off) in enumerate(req['cases']):
  a,b=ctx.Pipe();p=ctx.Process(target=field,args=(req,str(i),f,off,b))
  p.start();pipes.append(a);workers.append(p);b.close()
 def pull(p,expected):
  label,data=p.recv()
  if label!=expected:raise ValueError(data)
  return data
 for t in req['steps']:
  batch={}
  for i,p in enumerate(pipes):
   for arm,value in pull(p,'batch').items():batch.setdefault(arm,{})[str(i)]=value
  out=exchange(t,batch) if batch else {}
  for i,p in enumerate(pipes):p.send({a:x[str(i)] for a,x in out.items() if str(i) in x})
 result=[v for p in pipes for v in pull(p,'results')]
 for p in workers:p.join()
 return result
