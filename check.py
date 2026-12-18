"""Recalculate paper endpoints. Run with no arguments for the compact evidence or pass results."""
from pathlib import Path
from statistics import mean,median
from collections import defaultdict,Counter
import json,csv,sys,math
def read(p):
 with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def write(p,rows):
 with p.open('w',encoding='utf8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def get(p):return json.loads(p.read_bytes())
def t122(o):
 channels=get(o/'channels.json');base=get(o/'selfreg.json');split=get(o/'selfreg_split.json');rows=read(o/'tile_evidence.csv')
 assert len(rows)==371
 for name,q in base.items():
  t=[r for r in rows if r['field']==name];hits=sorted(int(r['acquired_at']) for r in t if r['acquired_at'] and int(r['top_five']))
  assert len(t)==q['M'] and hits[2]==q['selfreg_gated']['b3']
  assert math.isclose(mean(r['reference']==r['interpretation'] for r in t),channels[name]['agreement'])
  print(name,'random / fixed / split / z',q['random_expected'],q['no_registration'],split[name]['selfreg_gated']['b3'],hits[2],channels[name])
if __name__=='__main__':
 t122(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent/'reference')
