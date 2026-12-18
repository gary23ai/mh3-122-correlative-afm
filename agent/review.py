from clients import *
from collections import Counter,defaultdict
def results(task,name):
 r=read(W/'runs'/name/'results.json')
 arms=sorted({z['arm'] for z in r})
 assert len({(z['arm'],z['id']) for z in r})==len(r)
 data={}
 for a in arms:
  v=[z for z in r if z['arm']==a]
  things=[h for z in v for h in z['trace'] if h.get('llm')]
  s=dict(n=len(v),calls_for_actions=len(things),actions=dict(Counter(h['decision'] for h in things)),changed=sum(h['decision']!=('M' if task=='tem' else 'G') for h in things))
  if task=='tem':
   s.update(success=sum(z['end']=='aligned' for z in v),false=sum(z['end']=='false stop' for z in v),frames=sum(z['images'] for z in v),by_condition={k:sum(z['images'] for z in v if z['scenario']==k) for k in sorted(set(z['scenario'] for z in v))})
  else:
   s.update(success=sum(z['b3']!=None for z in v),by10=sum((z['b3'] or 21)<=10 for z in v),cost21=sum(z['b3'] or 21 for z in v),hits10=sum(z['hits'][9] for z in v),hits20=sum(z['hits'][-1] for z in v),by_case=[(z['field'],z['offset'],z['b3']) for z in v])
  data[a]=s
 save(W/'runs'/name/'metrics.json',data)
 return data

if __name__=='__main__':
 name=sys.argv[1];print(results(name.split('-')[0],name))
