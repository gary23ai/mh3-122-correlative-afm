"""Post-hoc channel audit. These quantities never enter the acquisition loop."""
import csv,json,sys,gc
from pathlib import Path
import numpy as np
from scipy.stats import rankdata,spearmanr
from features import stack_on_afm,tile_table
from fsio import LOADERS
from register import register_afm,register_eds
def ranks(x):return (rankdata(x)-1)/(len(x)-1)
def classify(r,c):
 if min(r,c)>=.6:return 'mixed'
 if r>=.75 and c<.6:return 'relief'
 if c>=.75 and r<.6:return 'material'
 return 'unresolved'
def audit(name,run):
 n=LOADERS[name]()
 t,_=register_afm(n);te,_=register_eds(n)
 s,x=stack_on_afm(n,t,te)
 rows=[r for r in tile_table(s,x) if r['support']>.9 and r['afm_valid']>.9]
 def vals(key):
  v=np.array([r[key] for r in rows]);assert np.isfinite(v).all(),key
  return v
 b=name!='wire'
 rough=vals('baseline_hfft_spread' if b else 'se_edge_mean')
 contrast=vals('bsd_sum_mean' if b else 'se_mean')
 ref=vals('truth_soft_frac' if 'polymer' in name else 'truth_eds_Cu')
 target=vals('truth_relief')
 lab=[classify(r,c) for r,c in zip(ranks(rough),ranks(abs(contrast-np.median(contrast))))]
 truth=[classify(r,c) for r,c in zip(ranks(target),ranks(abs(ref-np.median(ref))))]
 order=run['selfreg_gated']['order']
 assert len(rows)==run['M'] and len(set(order))==len(order)
 h=sorted(range(len(rows)),key=lambda i:-target[i])[:5]
 assert [j+1 for j,i in enumerate(order) if i in h][2]==run['selfreg_gated']['b3']
 desc=[]
 for i,r in enumerate(rows):
  desc.append(dict(field=name,row=r['r'],col=r['c'],acquired_at=order.index(i)+1 if i in order else '',top_five=int(i in h),channel='BSD' if b else 'SE',survey_relief_rank=ranks(rough)[i],contrast_rank=ranks(abs(contrast-np.median(contrast)))[i],interpretation=lab[i],reference=truth[i],AFM_spread=target[i]))
 if b:
  z=s['bsd_hfft'];a=x['afm'];mask=np.isfinite(z)&np.isfinite(a)
  corr=float(np.corrcoef(z[mask],a[mask])[0,1])
 else:corr=None
 result=dict(n=len(rows),height_r=corr,relief_spearman=float(spearmanr(rough,target).statistic),agreement=float(np.mean(np.array(lab)==truth)))
 print(name,result,flush=True)
 return desc,result
if __name__=='__main__':
 out=Path(sys.argv[1]);src=json.loads((out/'selfreg.json').read_text())
 all_rows=[];summary={}
 for name,run in src.items():
  rows,summary[name]=audit(name,run);all_rows+=rows;gc.collect()
 with (out/'tile_evidence.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=all_rows[0]);w.writeheader();w.writerows(all_rows)
 (out/'channels.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
