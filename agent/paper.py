import json
from pathlib import Path
data=json.loads((Path(__file__).parent/'records/runs/afm-test/results.json').read_bytes())
print('policy,by10,by20,cost,hits')
for arm,ref in [('survey',[5,7,77,33]),('matrixGP',[6,8,75,34]),('rule',[6,7,75,33]),('joint',[6,7,75,33])]:
 rows=[x for x in data if x['arm']==arm]
 assert len(rows)==8
 scores=[]
 for row in rows:
  hits=[sum(t['idx'] in row['targets'] for t in row['trace'][:i]) for i in range(1,21)]
  assert hits==row['hits']
  scores.append(hits.index(3)+1 if 3 in hits else 21)
 vals=[sum(x<=10 for x in scores),sum(x<=20 for x in scores),sum(scores),sum(x['hits'][-1] for x in rows)]
 assert vals==ref
 print(arm,*vals,sep=',')
actions=[t for x in rows for t in x['trace'] if t['llm']]
assert (len(actions),sum(t['decision']!='G' for t in actions))==(46,15)

