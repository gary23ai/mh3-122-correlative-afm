"""Offline cross-check. No model calls. Python 3.11+ standard library only."""
import sys,hashlib,json,math,random,statistics
from pathlib import Path
from collections import defaultdict,Counter
home=Path(__file__).resolve().parent
base=home/'records'
def read(p):return json.loads(p.read_bytes())
def digest(s):return hashlib.sha256(s.encode()).hexdigest()
def metric(row):return row.get('images',row.get('b3') or 21)
def audit(name):
 d=base/'runs'/name;req=read(d/'request.json')
 afm=req['task']=='afm'
 records=read(d/'results.json')
 allrows={(r['arm'],r['id']):r for r in records}
 assert len(allrows)==len(records)
 byid=defaultdict(list)
 for r in records:byid[r['id']].append(r)
 chosen={};counts=Counter();secs=0
 for p in (base/'logs'/name).rglob('*.json'):
  msg=read(p);prompt=msg['request'];answer=msg['answer']
  assert msg['request_sha256']==digest(prompt) and msg['answer_sha256']==digest(answer)
  decisions=json.loads(answer[answer.index('{'):answer.rindex('}')+1])['choices']
  step=int(prompt.split('\nCurrent step ')[1].split('.')[0])
  batch=json.loads(prompt.split('. Cases:\n')[1].split('\nReturn only')[0])
  who=msg['provider'];counts[who]+=1;secs+=msg['seconds']
  arm='joint' if 'joint' in req['arms'] else who
  if arm=='joint':assert req['turns'][str(step)]==who
  sent=read(d/f'step{step}.json')['batch'][arm]
  dispatch=read(d/f'actions{step}.json')[arm]
  if set(batch)!=set(decisions) or any(v not in batch[k]['actions'] for k,v in decisions.items()):continue
  for key,v in batch.items():
   assert v==sent[key] and decisions[key]==dispatch[key]
   assert not set(v).intersection(['targets','hits','truth','scenario','start','field','end','k','b3'])
   row=allrows[arm,key]['trace'][step-1]
   assert row['decision']==decisions[key] and row['llm'] and row['options']==v['actions']
   if afm:
    assert v['history']==[[h['idx'],round(h['measured'],5)] for h in allrows[arm,key]['trace'][:step-1]]
   else:
    assert row['observed']['q']==v['q']
   chosen[arm,key,step]=who
 for key,rows in byid.items():
  assert set(r['arm'] for r in rows)==set(req['arms'])
  assert all(all(r[t]==rows[0][t] for t in (['field','offset','targets'] if afm else ['seed','scenario','start'])) for r in rows)
  for r in rows:
   h=r['trace']
   if afm:
    assert len(h)==len(set(o['idx'] for o in h))==20
    hits=[sum(o['idx'] in r['targets'] for o in h[:i]) for i in range(1,21)]
    assert hits==r['hits'] and (hits.index(3)+1 if 3 in hits else None)==r['b3']
   else:
    assert len(h)==r['images']<=8 and (r['end']!='aligned' or r['final']<=.15)
   for i,o in enumerate(h,1):
    if 'decision' not in o:continue
    assert o['llm']==((r['arm'],key,i) in chosen)
    a=o['options'][o['decision']]
    if afm:assert a[0]==o['idx']
    else:assert math.hypot(*o['action'])<=3.0000001 and max(abs(x-y) for x,y in zip(o['action'],a))<.000501
 joint='joint' if 'joint' in req['arms'] else 'claude'
 comp={}
 for a in req['arms']:
  if a==joint:continue
  vals=defaultdict(list)
  for key in byid:
   ref=allrows[a,key];ll=allrows[joint,key]
   vals[ref['field' if afm else 'k']].append(metric(ll)-metric(ref))
  rng=random.Random(27128)
  x=[sum(b)/len(b) for b in vals.values()]
  boot=sorted(statistics.mean(rng.choices(x,k=len(x))) for _ in range(10000))
  flat=sum(vals.values(),[])
  comp[a]=dict(delta=sum(flat),wins=sum(v<0 for v in flat),losses=sum(v>0 for v in flat),ties=flat.count(0),cluster_means=x,interval=[boot[249],boot[9749]])
 return dict(episodes=len(allrows),calls=dict(counts),choices=len(chosen),seconds=round(secs,2),comparison_arm=joint,comparisons=comp)
if __name__=='__main__':
 for name in sys.argv[1:] or ['afm-dev', 'afm-v2', 'afm-test']:
  a=audit(name)
  print(name,a['calls'],a['choices'],a['seconds'],a['comparisons'].get('matrixGP',a['comparisons'].get('matrix')))

